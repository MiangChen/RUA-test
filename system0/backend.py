"""Backend interfaces and the MuJoCo adapter for System 0."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sharpa_bolt.ryh5 import ry_h5_6ch_to_15j

HAND_CHANNEL_SPEED_DEG_S = np.array([251.0, 101.0, 157.0, 157.0, 157.0, 157.0])
HAND_CHANNEL_RANGE_DEG = np.array([135.0, 45.0, 90.0, 90.0, 90.0, 90.0])
ARM_POSITION_KP = 3000.0
DIGIT_NAMES = ("thumb", "index", "middle", "ring", "little")
CHANNEL_NAMES = ("thumb_rot", "thumb", "index", "middle", "ring", "little")
FINGER_GEOM_PREFIXES = ("m", "s", "z", "w", "x")


@dataclass(frozen=True)
class FeedbackFrame:
    """Only实机-compliant feedback exposed to GeneralSystem0 (no wrist wrench, no object truth)."""

    sequence: int
    timestamp_s: float
    finger_normal_forces: np.ndarray  # shape (5, 8), quantized to 0.01 N, normal only
    tcp_pose: np.ndarray  # shape (4, 4), from arm FK
    hand_position: np.ndarray  # shape (6,), normalized [0, 1]


class RobotBackend(ABC):
    control_period_s: float = 0.010  # 100 Hz command scheduling
    feedback_period_s: float = 1.0 / 90.0  # ~90 Hz asynchronous hand/tactile feedback

    @property
    @abstractmethod
    def feedback(self) -> FeedbackFrame:
        raise NotImplementedError

    @property
    @abstractmethod
    def hand_position(self) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def send_arm_pose(self, target_pose: np.ndarray, stiffness: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def send_hand_position(self, target: np.ndarray, stiffness: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def step(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None


def limit_hand_command(previous: np.ndarray, requested: np.ndarray, period_s: float) -> np.ndarray:
    """Limit normalized six-channel motion by the official trapezoidal-screw speed caps."""
    previous = np.asarray(previous, dtype=float)
    requested = np.asarray(requested, dtype=float)
    if previous.shape != (6,) or requested.shape != (6,):
        raise ValueError("Expected six-channel hand positions")
    if not np.isfinite(previous).all() or not np.isfinite(requested).all():
        raise ValueError("Expected finite hand positions")
    if period_s <= 0 or not np.isfinite(period_s):
        raise ValueError("Expected a positive finite period")
    maximum_delta = HAND_CHANNEL_SPEED_DEG_S * period_s / HAND_CHANNEL_RANGE_DEG
    return np.clip(requested, previous - maximum_delta, previous + maximum_delta)


class MuJoCoBackend(RobotBackend):
    """100 Hz command / ~90 Hz 8-point normal tactile MuJoCo adapter.

    MuJoCo integrates at 2 ms (500 Hz). Commands update only at 10 ms (100 Hz)
    boundaries; 5x8 tactile normal forces (0.01 N resolution, no tangential or
    slip signals) update asynchronously on a ~90 Hz clock with a monotonic
    sequence number. No wrist 6-axis force is exposed.
    """

    def __init__(self, model, data, observer=None, initial_hand_position=None):
        self.model = model
        self.data = data
        self._observer = observer
        self._site = model.site("pinch_tcp").id
        self._arm_target = data.qpos[:7].copy()
        self._park = data.qpos[22:44].copy()
        self._hand_position = (
            np.zeros(6, dtype=float)
            if initial_hand_position is None
            else np.asarray(initial_hand_position, dtype=float).copy()
        )
        if self._hand_position.shape != (6,) or not np.isfinite(self._hand_position).all():
            raise ValueError("Expected six finite initial hand positions")
        self._hand_target = self._hand_position.copy()
        self._arm_stiffness = np.full(3, 1200.0)
        self._hand_stiffness = np.full(3, 900.0)
        self._active_max_force = np.full(3, 2.0)
        self._clock_s = float(data.time)
        self._next_feedback_s = self.feedback_period_s
        self._sequence = 0
        self._forces = np.zeros((5, 8), dtype=float)
        self._finger_geoms = self._find_finger_geoms()
        self._sensor_points = self._build_sensor_points()
        self._feedback = FeedbackFrame(
            self._sequence,
            self._clock_s,
            self._forces.copy(),
            self._pose(),
            self._hand_position.copy(),
        )
        # Initialize all actuators to current pose so left arm never drops.
        self.data.ctrl[:7] = self._arm_target
        self.data.ctrl[7:22] = ry_h5_6ch_to_15j(self._hand_target)
        self.data.ctrl[22:44] = self._park

    @property
    def feedback(self) -> FeedbackFrame:
        return self._feedback

    @property
    def finger_normal_forces(self) -> np.ndarray:
        return self._forces.copy()

    @property
    def hand_position(self) -> np.ndarray:
        return self._hand_position.copy()

    @property
    def tcp_pose(self) -> np.ndarray:
        return self._pose()

    def _pose(self) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, 3] = self.data.site_xpos[self._site]
        pose[:3, :3] = self.data.site_xmat[self._site].reshape(3, 3)
        return pose

    def _find_finger_geoms(self) -> tuple[tuple[int, ...], ...]:
        """Use the two distal pad/tip geoms (*link?3, *link?4) per finger for 8-point tactile."""
        result = []
        for idx, prefix in enumerate(FINGER_GEOM_PREFIXES, start=1):
            geoms = tuple(
                self.model.geom(f"right_{prefix}link{idx}{seg}").id
                for seg in (3, 4)
            )
            result.append(geoms)
        return tuple(result)

    def _build_sensor_points(self) -> tuple[tuple[tuple[int, np.ndarray], ...], ...]:
        """Place 8 local taxel anchor points per finger (4 per distal geom)."""
        points = []
        for geoms in self._finger_geoms:
            finger_points = []
            for geom_id in geoms:
                body_id = self.model.geom_bodyid[geom_id]
                geom_pos = self.model.geom_pos[geom_id].copy()
                geom_rotation = Rotation.from_quat(
                    self.model.geom_quat[geom_id], scalar_first=True
                ).as_matrix()
                axis_a = geom_rotation[:, 1]
                axis_b = geom_rotation[:, 2]
                extent = max(float(self.model.geom_size[geom_id][0]), 0.002)
                for sa in (-1.0, 1.0):
                    for sb in (-0.5, 0.5):
                        finger_points.append(
                            (body_id, geom_pos + axis_a * (sa * extent) + axis_b * (sb * extent))
                        )
            points.append(tuple(finger_points))
        return tuple(points)

    def _world_sensor_points(self) -> np.ndarray:
        result = np.zeros((5, 8, 3), dtype=float)
        for finger, points in enumerate(self._sensor_points):
            for index, (body_id, local_point) in enumerate(points):
                result[finger, index] = (
                    self.data.xpos[body_id]
                    + self.data.xmat[body_id].reshape(3, 3) @ local_point
                )
        return result

    def _update_feedback(self) -> None:
        forces = np.zeros((5, 8), dtype=float)
        sensor_points = self._world_sensor_points()
        wrench = np.zeros(6, dtype=float)
        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            finger = None
            for geom in contact.geom:
                for finger_index, geoms in enumerate(self._finger_geoms):
                    if geom in geoms:
                        finger = finger_index
                        break
                if finger is not None:
                    break
            if finger is None:
                continue
            mj.mj_contactForce(self.model, self.data, contact_index, wrench)
            normal_force = max(float(wrench[0]), 0.0)
            if normal_force <= 0.0:
                continue
            nearest = int(
                np.argmin(np.linalg.norm(sensor_points[finger] - contact.pos, axis=1))
            )
            forces[finger, nearest] += normal_force
        # Quantize each taxel to 0.01 N per RY-H5 8-point tactile protocol (mode 0).
        self._forces = np.round(np.maximum(forces, 0.0) / 0.01) * 0.01
        self._sequence += 1
        self._feedback = FeedbackFrame(
            self._sequence,
            self._clock_s,
            self._forces.copy(),
            self._pose(),
            self._hand_position.copy(),
        )

    def _update_arm_target(self, target_pose: np.ndarray, stiffness: np.ndarray) -> None:
        current = self._pose()
        position_error = target_pose[:3, 3] - current[:3, 3]
        rotation_error = Rotation.from_matrix(
            target_pose[:3, :3] @ current[:3, :3].T
        ).as_rotvec()
        jacobian = np.zeros((6, self.model.nv), dtype=float)
        mj.mj_jacSite(
            self.model,
            self.data,
            jacobian[:3],
            jacobian[3:],
            self._site,
        )
        arm_jacobian = jacobian[:, :7]
        # Scale Cartesian compliance per axis while keeping accurate steady-state tracking.
        pos_alpha = np.clip(stiffness / 1200.0, 0.25, 0.95)
        rot_alpha = np.full(3, 0.70)
        step_twist = np.r_[
            np.clip(position_error * pos_alpha, -0.015, 0.015),
            np.clip(rotation_error * rot_alpha, -0.06, 0.06),
        ]
        gram = arm_jacobian @ arm_jacobian.T + np.eye(6) * 1e-5
        dq = arm_jacobian.T @ np.linalg.solve(gram, step_twist)
        candidate = (
            self.data.qpos[:7]
            + dq
            + self.data.qfrc_bias[:7] / ARM_POSITION_KP
        )
        self._arm_target = np.clip(
            candidate, self.model.jnt_range[:7, 0], self.model.jnt_range[:7, 1]
        )
        self._arm_stiffness = np.asarray(stiffness, dtype=float)

    def send_arm_pose(self, target_pose: np.ndarray, stiffness: np.ndarray) -> None:
        target_pose = np.asarray(target_pose, dtype=float)
        stiffness = np.asarray(stiffness, dtype=float)
        if target_pose.shape != (4, 4) or not np.isfinite(target_pose).all():
            raise ValueError("Expected a finite 4x4 target pose")
        if stiffness.shape != (3,) or not np.isfinite(stiffness).all() or np.any(stiffness <= 0):
            raise ValueError("Expected three positive stiffness values")
        self._update_arm_target(target_pose, stiffness)

    def send_hand_position(self, target: np.ndarray, stiffness: np.ndarray) -> None:
        target = np.asarray(target, dtype=float)
        stiffness = np.asarray(stiffness, dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all() or np.any((target < 0) | (target > 1)):
            raise ValueError("Expected six hand positions in [0,1]")
        if stiffness.shape != (3,) or not np.isfinite(stiffness).all() or np.any(stiffness <= 0):
            raise ValueError("Expected three positive hand stiffness values")
        self._hand_target = limit_hand_command(
            self._hand_position, target, self.control_period_s
        )
        self._hand_position = self._hand_target.copy()
        self._hand_stiffness = stiffness.copy()

    def step(self) -> None:
        self.data.ctrl[:7] = self._arm_target
        self.data.ctrl[7:22] = ry_h5_6ch_to_15j(self._hand_target)
        self.data.ctrl[22:44] = self._park
        substeps = round(self.control_period_s / self.model.opt.timestep)
        for _ in range(substeps):
            mj.mj_step(self.model, self.data)
            self._clock_s = float(self.data.time)
            if self._clock_s + 1e-12 >= self._next_feedback_s:
                self._update_feedback()
                self._next_feedback_s += self.feedback_period_s
            if self._observer is not None:
                self._observer(self)


__all__ = [
    "CHANNEL_NAMES",
    "DIGIT_NAMES",
    "FeedbackFrame",
    "HAND_CHANNEL_RANGE_DEG",
    "HAND_CHANNEL_SPEED_DEG_S",
    "MuJoCoBackend",
    "RobotBackend",
    "limit_hand_command",
]
