"""Generic System 0 control primitives decoupled from simulation backends."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from backend import (
    CHANNEL_NAMES,
    DIGIT_NAMES,
    HAND_CHANNEL_RANGE_DEG,
    HAND_CHANNEL_SPEED_DEG_S,
    RobotBackend,
)


def _curve(s: float) -> tuple[float, float, float]:
    return (
        s**3 * (10 + s * (-15 + 6 * s)),
        30 * s * s * (1 - s) ** 2,
        60 * s * (1 - s) * (1 - 2 * s),
    )


class GeneralSystem0:
    """Backend-independent controller exposing only two task-neutral primitives.

    Strict hardware compliance:
    - Uses only 100 Hz command updates and asynchronous ~90 Hz feedback frames.
    - Deduplicates feedback by monotonic sequence number (never double-integrates
      stale frames).
    - Uses only per-finger 8-point normal force scalars (no tangential force,
      no slip flags, no wrist wrench, no free-object ground truth).
    """

    names = DIGIT_NAMES[:3]
    channel_names = CHANNEL_NAMES

    def __init__(self, backend: RobotBackend):
        self.backend = backend
        self.hand_command = backend.hand_position.copy()
        self.target_channels = self.hand_command.copy()
        self._ramp_channels = self.hand_command.copy()
        self._grasp_floor = self.hand_command[1:4].copy()
        self.aperture = self.hand_command[1:4].copy()
        self.max_force = np.full(3, 2.0, dtype=float)
        self.hand_stiffness = np.full(3, 900.0, dtype=float)
        self.finger_force = np.zeros(3, dtype=float)
        self.force_engaged = np.zeros(3, dtype=bool)
        self._closing = np.zeros(3, dtype=bool)
        self._last_feedback_sequence = backend.feedback.sequence
        self._last_feedback_time = backend.feedback.timestamp_s
        self._hold_arm_pose = backend.feedback.tcp_pose.copy()
        self._hold_arm_stiffness = np.full(3, 1200.0, dtype=float)
        self.stop = False

    @property
    def feedback(self):
        return self.backend.feedback

    def _consume_feedback(self) -> bool:
        """Process at most one new asynchronous feedback frame. Returns True if new."""
        frame = self.backend.feedback
        if frame.sequence <= self._last_feedback_sequence:
            return False
        elapsed = max(frame.timestamp_s - self._last_feedback_time, 0.0)
        self._last_feedback_sequence = frame.sequence
        self._last_feedback_time = frame.timestamp_s

        # Sum the 8 normal-force taxels per finger (thumb=0, index=1, middle=2).
        digit_forces = np.sum(frame.finger_normal_forces[:3], axis=1)
        self.finger_force = digit_forces

        # Physical-unit rate gain: normalized travel per (Newton * second).
        # Scaled softly by commanded stiffness relative to nominal 1000 N/m.
        stiffness_scale = np.clip(self.hand_stiffness / 1000.0, 0.3, 2.0)
        base_rate_per_n_s = np.array([0.040, 0.030, 0.030]) * stiffness_scale
        aim_force = self.max_force * 0.82

        for idx in range(3):
            ch = idx + 1
            goal = self.target_channels[ch]
            if not self.force_engaged[idx]:
                # Engage force regulation only when explicitly closing into contact.
                if self._closing[idx] and digit_forces[idx] >= 0.05:
                    self.force_engaged[idx] = True
            if self.force_engaged[idx]:
                err = aim_force[idx] - digit_forces[idx]
                delta = np.clip(
                    err * base_rate_per_n_s[idx] * elapsed,
                    -0.004,
                    0.004,
                )
                # Never back off past the open floor from which this grasp started.
                lo = float(self._grasp_floor[idx])
                hi = float(max(self.target_channels[ch], self.hand_command[ch]))
                self.hand_command[ch] = float(
                    np.clip(self.hand_command[ch] + delta, lo, min(hi, 1.0))
                )
            else:
                self.hand_command[ch] = float(self._ramp_channels[ch])

        # Preserve non-force-regulated channels (thumb_rot=0, ring=4, little=5) explicitly.
        self.hand_command[0] = float(self._ramp_channels[0])
        self.hand_command[4] = float(self._ramp_channels[4])
        self.hand_command[5] = float(self._ramp_channels[5])
        return True

    def _cycle(self, pose=None, stiffness=None) -> None:
        self._consume_feedback()
        if pose is not None:
            self._hold_arm_pose = pose
            self._hold_arm_stiffness = stiffness
        self.backend.send_arm_pose(self._hold_arm_pose, self._hold_arm_stiffness)
        self.backend.send_hand_position(self.hand_command, self.hand_stiffness)
        if hasattr(self.backend, "_active_max_force"):
            self.backend._active_max_force = self.max_force.copy()
        self.backend.step()

    def move_tcp(
        self,
        target_pose,
        stiffness=(400, 400, 400),
        speed=0.15,
        *,
        hold_s=0.20,
        stop_on_finger_force=None,
    ) -> bool:
        """Track a 4x4 TCP pose with optional compliant finger-tactile stop."""
        if not np.isfinite(hold_s) or hold_s < 0:
            raise ValueError("Expected a nonnegative hold duration in seconds")
        pose = np.asarray(target_pose, dtype=float)
        stiffness_arr = np.asarray(stiffness, dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected a finite 4x4 pose")
        if (
            stiffness_arr.shape != (3,)
            or not np.isfinite(stiffness_arr).all()
            or np.min(stiffness_arr) <= 0
        ):
            raise ValueError("Expected three positive stiffness values")
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("Expected a positive finite speed")
        if stop_on_finger_force is not None:
            if not np.isfinite(stop_on_finger_force) or stop_on_finger_force <= 0:
                raise ValueError("Expected a positive finger-force stop threshold")
            self._consume_feedback()
            baseline = self.finger_force.copy()
        else:
            baseline = None

        start_pose = self._hold_arm_pose.copy()
        position_delta = pose[:3, 3] - start_pose[:3, 3]
        rotation_delta = Rotation.from_matrix(
            pose[:3, :3] @ start_pose[:3, :3].T
        ).as_rotvec()
        duration = max(
            0.30,
            1.875 * np.linalg.norm(position_delta) / speed,
            1.875 * np.linalg.norm(rotation_delta) / 1.5,
        )
        steps = max(1, int(np.ceil(duration / self.backend.control_period_s)))
        self.stop = False
        final_pose = pose.copy()

        for index in range(1, steps + 1):
            s, _, _ = _curve(index / steps)
            intermediate = np.eye(4)
            intermediate[:3, 3] = start_pose[:3, 3] + s * position_delta
            intermediate[:3, :3] = (
                Rotation.from_rotvec(s * rotation_delta).as_matrix()
                @ start_pose[:3, :3]
            )
            self._cycle(intermediate, stiffness_arr)
            if baseline is not None:
                self._consume_feedback()
                # Trigger on tactile contact change (increase or unloading at touchdown).
                if np.max(np.abs(self.finger_force - baseline)) >= stop_on_finger_force:
                    self.stop = True
                    final_pose = self.backend.feedback.tcp_pose.copy()
                    break

        for _ in range(round(hold_s / self.backend.control_period_s)):
            self._cycle(final_pose, stiffness_arr)
        return self.stop

    def set_hand(
        self,
        aperture: dict,
        max_force: dict,
        stiffness: dict,
        *,
        hold_s=0.12,
    ) -> None:
        """Command normalized full-travel [0,1] channels and per-digit force caps.

        `aperture` requires thumb, index, middle and optionally accepts
        thumb_rot, ring, little (unspecified auxiliary channels remain unchanged).
        """
        if not np.isfinite(hold_s) or hold_s < 0:
            raise ValueError("Expected a nonnegative hold duration in seconds")
        if not isinstance(aperture, dict) or not isinstance(max_force, dict) or not isinstance(stiffness, dict):
            raise ValueError("Expected dict arguments for aperture, max_force and stiffness")
        unknown = set(aperture) - set(self.channel_names)
        if unknown:
            raise ValueError(f"Unknown hand channel(s): {sorted(unknown)}")
        try:
            next_aperture = np.array([aperture[name] for name in self.names], dtype=float)
            next_force = np.array([max_force[name] for name in self.names], dtype=float)
            next_stiffness = np.array([stiffness[name] for name in self.names], dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Expected thumb, index and middle parameters") from exc

        next_channels = self.target_channels.copy()
        for ch_idx, ch_name in enumerate(self.channel_names):
            if ch_name in aperture:
                next_channels[ch_idx] = float(aperture[ch_name])

        if (
            not np.isfinite(next_channels).all()
            or np.any((next_channels < 0.0) | (next_channels > 1.0))
            or not np.isfinite(next_force).all()
            or np.any(next_force <= 0.0)
            or not np.isfinite(next_stiffness).all()
            or np.any(next_stiffness <= 0.0)
        ):
            raise ValueError("Expected aperture in [0,1] and positive force and stiffness")

        start_channels = self.hand_command.copy()
        start_force = self.max_force.copy()
        start_stiff = self.hand_stiffness.copy()

        # Disengage force hold on any digit explicitly commanded to open;
        # record the open floor whenever starting a new closing grasp.
        for idx in range(3):
            ch = idx + 1
            if next_channels[ch] < start_channels[ch] - 0.01:
                self.force_engaged[idx] = False
                self._closing[idx] = False
                self._grasp_floor[idx] = float(next_channels[ch])
            elif next_channels[ch] > start_channels[ch] + 0.01:
                self._closing[idx] = True
                if not self.force_engaged[idx]:
                    self._grasp_floor[idx] = float(start_channels[ch])

        self.target_channels = next_channels
        self.aperture = next_aperture

        required_s = float(
            np.max(
                np.abs(next_channels - start_channels)
                / (HAND_CHANNEL_SPEED_DEG_S / HAND_CHANNEL_RANGE_DEG)
            )
        )
        # Smooth quintic ramp so closing contacts engage gently without force spikes.
        ramp_duration_s = max(0.45, required_s * 1.8)
        ramp_steps = max(1, round(ramp_duration_s / self.backend.control_period_s))
        for step_idx in range(1, ramp_steps + 1):
            s = _curve(step_idx / ramp_steps)[0]
            self._ramp_channels = start_channels + (next_channels - start_channels) * s
            self.max_force = start_force + (next_force - start_force) * s
            self.hand_stiffness = start_stiff + (next_stiffness - start_stiff) * s
            for idx in range(3):
                if not self.force_engaged[idx]:
                    self.hand_command[idx + 1] = float(self._ramp_channels[idx + 1])
            self.hand_command[0] = float(self._ramp_channels[0])
            self.hand_command[4] = float(self._ramp_channels[4])
            self.hand_command[5] = float(self._ramp_channels[5])
            self._cycle()

        self._ramp_channels = next_channels.copy()
        self.max_force = next_force
        self.hand_stiffness = next_stiffness
        for _ in range(round(hold_s / self.backend.control_period_s)):
            self._cycle()


__all__ = ["GeneralSystem0"]
