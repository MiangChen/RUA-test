"""Task runner for G1 + RY-H5 stand-up using only GeneralSystem0 primitives.

All task geometry (grasp frame, approach, lift height, destination) lives here,
computed strictly from pre-annotated 3D keypoints (P_head, P_grasp, P_tip, P_place).
GeneralSystem0 stays completely task-neutral and hardware-compliant:
- 100 Hz command scheduling / ~90 Hz asynchronous 5x8 normal tactile feedback
- Trapezoidal-screw 6-channel speed limits
- Full hand-table collision enabled (conaffinity=6)
- Zero wrist force sensor usage; zero free-object ground truth in control
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from backend import MuJoCoBackend
from scene import configure, model_xml, shorten
from system0 import GeneralSystem0
from validation import Recorder

# Nominal pinch approach orientation relative to a horizontal object axis along +X.
_HAND_NOMINAL_ROT = (
    Rotation.from_euler("ZYX", [-0.11, 0.0, -0.14])
    * Rotation.from_euler("y", 0.3)
    * Rotation.from_matrix([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    * Rotation.from_euler("y", 0.28)
)
_SITE_FIXED_ROT = Rotation.from_quat([0.5, 0.5, 0.5, 0.5], scalar_first=True)
_TCP_NOMINAL_ROT = (_HAND_NOMINAL_ROT * _SITE_FIXED_ROT).as_matrix()

# Default repository case: bolt head base at (-43 mm, 0), axis along +X (yaw=0).
DEFAULT_BOLT_XY = (-0.043, 0.0)
DEFAULT_BOLT_YAW = 0.0
DEFAULT_DEST = (-0.12, 0.05)
OUT = Path(__file__).resolve().parent / "runs" / "two_primitives"

# Full-travel [0, 1] 6-channel hand presets (thumb_rot, thumb, index, middle, ring, little).
HAND_OPEN = {
    "thumb_rot": 0.605,
    "thumb": 0.115,
    "index": 0.425,
    "middle": 0.425,
    "ring": 0.89,
    "little": 0.94,
}
# Generous closing target in full [0, 1] travel; force-clamping halts on object contact.
HAND_CLOSE = {
    "thumb_rot": 0.605,
    "thumb": 0.32,
    "index": 0.62,
    "middle": 0.62,
    "ring": 0.89,
    "little": 0.94,
}
HAND_RELEASE_MIDDLE = {
    "thumb_rot": 0.605,
    "thumb": 0.32,
    "index": 0.62,
    "middle": 0.25,
    "ring": 0.89,
    "little": 0.94,
}


def build_annotation(
    bolt_xy=DEFAULT_BOLT_XY,
    bolt_yaw=DEFAULT_BOLT_YAW,
    mm=60,
    grasp_offset_from_head_m=0.043,
    noise_xyz=(0.0, 0.0, 0.0),
    dest_xy=DEFAULT_DEST,
):
    """Compute pre-annotated 3D keypoints (with optional simulated VLM noise)."""
    axis = np.array([np.cos(bolt_yaw), np.sin(bolt_yaw), 0.0])
    p_head = np.array([bolt_xy[0], bolt_xy[1], 0.014])
    p_tip = p_head + axis * (mm * 0.001)
    p_grasp = p_head + axis * grasp_offset_from_head_m
    p_grasp[2] = 0.0102
    noise = np.asarray(noise_xyz, dtype=float)
    p_grasp_noisy = p_grasp + noise
    p_grasp_noisy[2] = max(p_grasp_noisy[2], 0.0085)
    p_place = np.array([dest_xy[0], dest_xy[1], 0.0])
    return {
        "P_head": p_head,
        "P_grasp": p_grasp_noisy,
        "P_tip": p_tip,
        "P_place": p_place,
    }


def build_grasp_frame(points: dict) -> np.ndarray:
    """Build SE(3) task grasp frame strictly from (P_head, P_grasp, P_tip)."""
    axis = points["P_tip"][:2] - points["P_head"][:2]
    yaw = float(np.arctan2(axis[1], axis[0]))
    rot = Rotation.from_euler("z", yaw).as_matrix() @ _TCP_NOMINAL_ROT
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = points["P_grasp"]
    return T


def run(
    mm=60,
    *,
    bolt_xy=DEFAULT_BOLT_XY,
    bolt_yaw=DEFAULT_BOLT_YAW,
    noise_xyz=(0.0, 0.0, 0.0),
    dest_xy=DEFAULT_DEST,
    save_dir: Path | None = OUT,
    stem: str | None = None,
    quiet: bool = False,
):
    points = build_annotation(
        bolt_xy=bolt_xy,
        bolt_yaw=bolt_yaw,
        mm=mm,
        noise_xyz=noise_xyz,
        dest_xy=dest_xy,
    )
    T_grasp = build_grasp_frame(points)
    T_place = T_grasp.copy()
    T_place[:2, 3] = dest_xy
    T_place[2, 3] = 0.0

    xml = shorten(
        model_xml(points, visual=False, bolt_xy=bolt_xy, bolt_yaw=bolt_yaw), mm
    )
    m = mj.MjModel.from_xml_string(xml)

    # Start ready 10 cm above the annotated grasp frame.
    T_start = T_grasp.copy()
    T_start[2, 3] += 0.10
    open_vec = np.array(
        [
            HAND_OPEN["thumb_rot"],
            HAND_OPEN["thumb"],
            HAND_OPEN["index"],
            HAND_OPEN["middle"],
            HAND_OPEN["ring"],
            HAND_OPEN["little"],
        ],
        dtype=float,
    )
    d = configure(m, T_start, open_vec)
    log = Recorder(m, d, mm)
    backend = MuJoCoBackend(m, d, log, initial_hand_position=open_vec)
    s = GeneralSystem0(backend)

    def pose_at(base_T, z, dx=0.0, dy=0.0):
        a = base_T.copy()
        a[0, 3] += dx
        a[1, 3] += dy
        a[2, 3] = z
        return a

    def hand(ap_dict, forces, stiffs, **options):
        s.set_hand(
            ap_dict,
            dict(zip(s.names, forces)),
            dict(zip(s.names, stiffs)),
            **options,
        )

    k_stiff = (2200.0, 2200.0, 2200.0)
    log.stage = 1
    hand(HAND_OPEN, [2.0, 2.0, 2.0], [1200.0, 1200.0, 1200.0], hold_s=0.08)
    s.move_tcp(pose_at(T_grasp, T_grasp[2, 3] + 0.05), k_stiff, speed=0.18, hold_s=0.10)

    log.stage = 2
    # Compliant descent to annotated grasp height; finger tactile protects against hard collision.
    s.move_tcp(
        T_grasp,
        (2200.0, 2200.0, 600.0),
        speed=0.08,
        hold_s=0.08,
        stop_on_finger_force=1.20,
    )

    log.stage = 3
    # Three-finger pinch with per-digit 8-point normal force caps.
    hand(HAND_CLOSE, [5.5, 4.2, 2.6], [1200.0, 1200.0, 1200.0], hold_s=0.16)

    log.stage = 4
    # Lift well above table to give full clearance for gravity pivot.
    s.move_tcp(pose_at(T_grasp, 0.165), k_stiff, speed=0.18, hold_s=0.12)

    log.stage = 5
    # Release middle finger; lower thumb/index normal force cap to create gravity pivot.
    hand(HAND_RELEASE_MIDDLE, [1.15, 1.15, 2.0], [800.0, 800.0, 1200.0], hold_s=1.50)

    log.stage = 6
    # Gently firm up thumb & index to keep upright pose, then transit above destination.
    hand(HAND_RELEASE_MIDDLE, [2.4, 2.4, 2.0], [1000.0, 1000.0, 1200.0], hold_s=0.10)
    s.move_tcp(pose_at(T_place, 0.165), k_stiff, speed=0.12, hold_s=0.15)

    log.stage = 7
    # Descend to pre-landing clearance (~15 mm above table), then slow compliant touchdown.
    s.move_tcp(pose_at(T_place, 0.068), (2000.0, 2000.0, 800.0), speed=0.08, hold_s=0.12)
    log.stop = s.move_tcp(
        pose_at(T_place, 0.046),
        (2000.0, 2000.0, 350.0),
        speed=0.02,
        hold_s=0.15,
        stop_on_finger_force=0.45,
    )

    log.stage = 8
    hand(HAND_OPEN, [2.0, 2.0, 2.0], [1200.0, 1200.0, 1200.0], hold_s=0.12)
    observation_s = 1.5
    s.move_tcp(pose_at(T_place, 0.18), k_stiff, speed=0.16, hold_s=0.20 + observation_s)

    if save_dir is not None:
        result = log.save(save_dir, dest_xy, observation_s, stem=stem, quiet=quiet)
    else:
        result = log.score(dest_xy, observation_s)
    return log, result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--length-mm", type=int, default=60)
    ap.add_argument(
        "--compare", action="store_true", help="Also run the original 75 mm case"
    )
    ap.add_argument(
        "--video",
        action="store_true",
        help="Render to runs/two_primitives/ with FFmpeg",
    )
    args = ap.parse_args()
    log_main, _ = run(args.length_mm)
    log_orig = run(75)[0] if args.compare else None
    if args.video:
        from render import movie

        movie(log_main, log_orig, OUT)
