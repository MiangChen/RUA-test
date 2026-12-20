"""Unit tests verifying GeneralSystem0 hardware constraints and backend invariants."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np

SYS0_DIR = Path(__file__).resolve().parents[1]
if str(SYS0_DIR) not in sys.path:
    sys.path.insert(0, str(SYS0_DIR))

from backend import (  # noqa: E402
    FeedbackFrame,
    HAND_CHANNEL_RANGE_DEG,
    HAND_CHANNEL_SPEED_DEG_S,
    MuJoCoBackend,
    RobotBackend,
    limit_hand_command,
)
from scene import configure, model_xml, shorten  # noqa: E402
from system0 import GeneralSystem0  # noqa: E402
from validation import Recorder  # noqa: E402


class DummyBackend(RobotBackend):
    """Deterministic fake backend for testing controller logic without MuJoCo."""

    def __init__(self, initial_hand=None, control_period_s=0.010, feedback_period_s=1.0 / 90.0):
        self.control_period_s = control_period_s
        self.feedback_period_s = feedback_period_s
        self._hand = (
            np.array([0.605, 0.115, 0.425, 0.425, 0.89, 0.94], dtype=float)
            if initial_hand is None
            else np.asarray(initial_hand, dtype=float).copy()
        )
        self._pose = np.eye(4)
        self._forces = np.zeros((5, 8), dtype=float)
        self._seq = 0
        self._t = 0.0
        self._next_fb = feedback_period_s
        self.arm_commands: list[np.ndarray] = []
        self.hand_commands: list[np.ndarray] = []
        self.force_schedule = None
        self._fb = FeedbackFrame(
            self._seq, self._t, self._forces.copy(), self._pose.copy(), self._hand.copy()
        )

    @property
    def feedback(self) -> FeedbackFrame:
        return self._fb

    @property
    def hand_position(self) -> np.ndarray:
        return self._hand.copy()

    def send_arm_pose(self, target_pose: np.ndarray, stiffness: np.ndarray) -> None:
        self._pose = np.asarray(target_pose, dtype=float).copy()
        self.arm_commands.append(self._pose.copy())

    def send_hand_position(self, target: np.ndarray, stiffness: np.ndarray) -> None:
        self._hand = limit_hand_command(self._hand, target, self.control_period_s)
        self.hand_commands.append(self._hand.copy())

    def step(self) -> None:
        self._t += self.control_period_s
        if self._t + 1e-12 >= self._next_fb:
            self._seq += 1
            self._next_fb += self.feedback_period_s
            if self.force_schedule is not None:
                self._forces = np.round(np.maximum(self.force_schedule(self._seq), 0.0) / 0.01) * 0.01
            self._fb = FeedbackFrame(
                self._seq, self._t, self._forces.copy(), self._pose.copy(), self._hand.copy()
            )


class TestSystem0Constraints(unittest.TestCase):
    def test_feedback_frame_exposes_only_compliant_fields(self):
        field_names = {f.name for f in fields(FeedbackFrame)}
        self.assertEqual(
            field_names,
            {"sequence", "timestamp_s", "finger_normal_forces", "tcp_pose", "hand_position"},
        )
        # Ensure no wrist wrench, slip flag, or object ground-truth fields exist.
        forbidden = {"wrist_force", "zforce", "wrench", "slip", "tangential_forces", "bolt_pose", "omega"}
        self.assertTrue(field_names.isdisjoint(forbidden))

    def test_trapezoidal_speed_limit_enforced_per_channel(self):
        prev = np.zeros(6)
        req = np.ones(6)
        period = 0.010
        limited = limit_hand_command(prev, req, period)
        expected_max = HAND_CHANNEL_SPEED_DEG_S * period / HAND_CHANNEL_RANGE_DEG
        np.testing.assert_allclose(limited, expected_max, rtol=1e-12, atol=1e-12)

        # Decreasing direction is symmetrically clamped.
        limited_down = limit_hand_command(np.ones(6), np.zeros(6), period)
        np.testing.assert_allclose(1.0 - limited_down, expected_max, rtol=1e-12, atol=1e-12)

    def test_async_sequence_deduplication_prevents_double_integration(self):
        backend = DummyBackend()
        ctrl = GeneralSystem0(backend)
        ctrl.force_engaged[:] = True
        ctrl.max_force[:] = 4.0
        # Inject one new feedback frame with 1.0 N on each active finger.
        forces = np.zeros((5, 8))
        forces[:3, 0] = 1.0
        backend._seq = 1
        backend._t = 0.0111
        backend._fb = FeedbackFrame(1, 0.0111, forces, np.eye(4), backend.hand_position)

        self.assertTrue(ctrl._consume_feedback())
        after_first = ctrl.hand_command.copy()
        # Calling again with identical sequence must be a strict no-op.
        self.assertFalse(ctrl._consume_feedback())
        np.testing.assert_array_equal(ctrl.hand_command, after_first)

    def test_auxiliary_channels_not_zeroed_by_three_digit_set_hand(self):
        backend = DummyBackend(initial_hand=[0.605, 0.115, 0.425, 0.425, 0.89, 0.94])
        ctrl = GeneralSystem0(backend)
        ctrl.set_hand(
            {"thumb": 0.25, "index": 0.55, "middle": 0.55},
            {"thumb": 3.0, "index": 3.0, "middle": 2.0},
            {"thumb": 1000.0, "index": 1000.0, "middle": 1000.0},
            hold_s=0.05,
        )
        np.testing.assert_allclose(ctrl.hand_command[0], 0.605, atol=1e-6)
        np.testing.assert_allclose(ctrl.hand_command[4], 0.89, atol=1e-6)
        np.testing.assert_allclose(ctrl.hand_command[5], 0.94, atol=1e-6)

    def test_stop_on_finger_force_freezes_hold_pose(self):
        backend = DummyBackend()
        ctrl = GeneralSystem0(backend)

        def schedule(seq: int) -> np.ndarray:
            arr = np.zeros((5, 8))
            if seq >= 5:
                arr[0, 0] = 0.60  # Contact spike >= 0.40 N threshold
            return arr

        backend.force_schedule = schedule
        target = np.eye(4)
        target[2, 3] = -0.20
        stopped = ctrl.move_tcp(target, speed=0.10, hold_s=0.10, stop_on_finger_force=0.40)
        self.assertTrue(stopped)
        # Held pose during hold_s must NOT jump down to the deep target z = -0.20.
        final_z = backend.arm_commands[-1][2, 3]
        self.assertGreater(final_z, -0.10)

    def test_invalid_inputs_rejected(self):
        backend = DummyBackend()
        ctrl = GeneralSystem0(backend)
        with self.assertRaises(ValueError):
            ctrl.move_tcp(np.eye(3))
        with self.assertRaises(ValueError):
            ctrl.move_tcp(np.eye(4), hold_s=-0.1)
        with self.assertRaises(ValueError):
            ctrl.move_tcp(np.eye(4), stop_on_finger_force=0.0)
        with self.assertRaises(ValueError):
            ctrl.set_hand(
                {"thumb": 1.2, "index": 0.5, "middle": 0.5},
                {"thumb": 2.0, "index": 2.0, "middle": 2.0},
                {"thumb": 1000.0, "index": 1000.0, "middle": 1000.0},
            )
        with self.assertRaises(ValueError):
            ctrl.set_hand(
                {"thumb": 0.5, "index": 0.5, "middle": 0.5, "bad_ch": 0.1},
                {"thumb": 2.0, "index": 2.0, "middle": 2.0},
                {"thumb": 1000.0, "index": 1000.0, "middle": 1000.0},
            )

    def test_mujoco_backend_8pt_quantization_and_table_collision(self):
        from run_task import build_annotation, build_grasp_frame

        xml = shorten(model_xml({}, visual=False), 60)
        m = mj.MjModel.from_xml_string(xml)
        self.assertEqual(int(m.geom_conaffinity[m.geom("table").id]), 6)
        T = build_grasp_frame(build_annotation(mm=60))
        T[2, 3] += 0.10
        open_vec = np.array([0.605, 0.115, 0.425, 0.425, 0.89, 0.94])
        d = configure(m, T, open_vec)
        log = Recorder(m, d, 60)
        log.stage = 1
        backend = MuJoCoBackend(m, d, log, initial_hand_position=open_vec)
        # Step 120 ms (12 control ticks at 100 Hz) and verify ~90 Hz async tactile frames.
        seqs = []
        for _ in range(12):
            backend.step()
            fb = backend.feedback
            self.assertEqual(fb.finger_normal_forces.shape, (5, 8))
            # Check strict 0.01 N quantization.
            scaled = fb.finger_normal_forces * 100.0
            np.testing.assert_allclose(scaled, np.round(scaled), atol=1e-9)
            seqs.append(fb.sequence)
        # In 120 ms at 90 Hz (period 11.111 ms), expect 10 tactile updates across 12 control ticks.
        self.assertEqual(seqs[-1], 10)
        self.assertLess(len(set(seqs)), len(seqs))  # Must repeat sequence between 90Hz frames!


if __name__ == "__main__":
    unittest.main()
