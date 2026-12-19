"""Asset paths, dimensions, and physics material choices for the task."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from .ryh5 import JOINTS, ry_h5_6ch_to_15j


REPO_ROOT = Path(__file__).resolve().parents[1]
BOLT_URDF = REPO_ROOT / "sharpa_bolt/assets/standup_bolt.urdf"


@dataclass(frozen=True)
class ArmSpec:
    urdf: Path
    wrist: str
    joints: tuple[str, ...]
    ready: tuple[float, ...]
    base: tuple[float, float, float]
    yaw: float = 0.
    hold: tuple[tuple[str, float], ...] = ()

    def indices(self, robot):
        arm = [robot.joint_names.index(name) for name in self.joints]
        hold = [robot.joint_names.index(name) for name, _ in self.hold]
        hand = [robot.joint_names.index('right_' + name) for name in JOINTS]
        if sorted(arm + hand + hold) != list(range(robot.num_joints)):
            raise ValueError(robot.joint_names)
        return arm, hand, hold


ARMS = {
    'g1_ryh5': ArmSpec(BOLT_URDF.parent / 'g1_ryh5/g1_ryh5.urdf', 'arm_r_end_link',
                       tuple(f'idx6{index}_arm_r_joint{index}' for index in range(1, 8)),
                       (-.88565, 1.0972, .48642, 2.17486, -.22164, 1.64524, -.66144), (.215, .82, -.91), -math.pi/2,
                       tuple((f'idx2{index}_arm_l_joint{index}', angle) for index, angle in
                             enumerate((1.149013, -.799891, -.499873, -1.399769, .748989, -1.148472, .179962), 1)) +
                       tuple(zip(('left_' + name for name in JOINTS), ry_h5_6ch_to_15j([0.]*6).tolist()))),
}


@dataclass(frozen=True)
class BoltSpec:
    """Task-logic bolt dimensions in metres."""

    total_height: float = 0.075
    shaft_diameter: float = 0.016
    shaft_height: float = 0.061
    head_across_flats: float = 0.026
    head_height: float = 0.014
    mass_kg: float = 0.08
    static_friction: float = 1.5
    dynamic_friction: float = 1.3
    restitution: float = 0.0

    @property
    def shaft_radius(self) -> float:
        return self.shaft_diameter / 2.0

    @property
    def head_radius(self) -> float:
        # Circumradius for a regular hexagon from its across-flats size.
        return self.head_across_flats / (3.0**0.5)


BOLT_SPEC = BoltSpec()


def flat_bolt_pose(x, y, table_top_z, yaw=0.):
    """Start just above a head flat and the far end of the narrower shaft."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler('xyz', [0, math.pi / 2 + .082, yaw]) * Rotation.from_euler('z', math.pi / 6)
    return (x, y, table_top_z + .0147, *rotation.as_quat(scalar_first=True))
