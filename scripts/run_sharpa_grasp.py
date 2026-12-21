from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/videos"
TRACE = OUT / "grasp_policy_trace.jsonl"
BASE = np.array([-0.56, 0.0, 0.852], dtype=float)
CONTROL_HZ = 20.0
DT = 1.0 / CONTROL_HZ
ACTION_DT = 0.4
ARM_JOINTS = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
)
HAND_JOINTS = (
    "right_index_MCP_FE",
    "right_index_MCP_AA",
    "right_index_PIP",
    "right_index_DIP",
    "right_middle_MCP_FE",
    "right_middle_MCP_AA",
    "right_middle_PIP",
    "right_middle_DIP",
    "right_ring_MCP_FE",
    "right_ring_MCP_AA",
    "right_ring_PIP",
    "right_ring_DIP",
    "right_pinky_CMC",
    "right_pinky_MCP_FE",
    "right_pinky_MCP_AA",
    "right_pinky_PIP",
    "right_pinky_DIP",
    "right_thumb_CMC_FE",
    "right_thumb_CMC_AA",
    "right_thumb_MCP_FE",
    "right_thumb_MCP_AA",
    "right_thumb_IP",
)

_PINCH_KNOTS = (
    (0.00, (1.524, -0.329, -0.076, -0.033, 0.700, 0.425, 0.366, 0.226)),
    (0.32, (1.522, -0.224, -0.048, -0.012, 0.700, 0.532, 0.451, 0.271)),
    (0.64, (1.522, -0.115, -0.028, 0.005, 0.682, 0.667, 0.507, 0.292)),
    (1.00, (1.521, 0.017, -0.003, 0.025, 0.661, 0.836, 0.550, 0.300)),
)
_POWER_KNOTS = (
    (0.00, (1.681, -0.229, -0.504, 0.057, 0.685, 0.375, 0.315, 0.195)),
    (0.32, (1.687, -0.110, -0.462, 0.079, 0.699, 0.493, 0.421, 0.253)),
    (0.64, (1.691, 0.004, -0.414, 0.093, 0.700, 0.642, 0.496, 0.287)),
    (1.00, (1.696, 0.139, -0.351, 0.105, 0.700, 0.830, 0.550, 0.300)),
)


def _sharpa_synergy_positions(joint_names, style, closure, **_kwargs):
    if style == "open":
        return [0.0] * 22
    if style in {"pinch_pregrasp", "pregrasp", "power"}:
        c = float(closure)
    elif style == "pinch":
        c = float(closure)
    else:
        raise ValueError(style)
    knots = _POWER_KNOTS if style in {"pregrasp", "power"} else _PINCH_KNOTS
    for (c0, q0), (c1, q1) in zip(knots, knots[1:]):
        if c0 <= c <= c1:
            t = (c - c0) / (c1 - c0)
            q = [a + t * (b - a) for a, b in zip(q0, q1)]
            break
    else:
        q = list(knots[-1][1])
    thumb = q[:5]
    finger = q[5:]
    values = []
    for finger_name in ("index", "middle"):
        values.extend((finger[0], 0.0, finger[1], finger[2]))
    if style in {"pregrasp", "power"}:
        values.extend((finger[0], 0.0, finger[1], finger[2]))
        values.extend((0.15 * c, finger[0], 0.0, finger[1], finger[2]))
    else:
        values.extend((1.35, 0.0, 1.45, 1.0))
        values.extend((0.20, 1.35, 0.0, 1.45, 1.0))
    values.extend(thumb)
    return values


def _hand_quat(approach_dir, jaw_dir):
    a = np.asarray(approach_dir, dtype=float)
    a /= np.linalg.norm(a)
    j = np.asarray(jaw_dir, dtype=float)
    j -= np.dot(j, a) * a
    j /= np.linalg.norm(j)
    tilt = math.radians(55.0)
    u_jaw = np.array([-math.cos(tilt), 0.0, math.sin(tilt)])
    u_app = np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    r_local = np.column_stack((u_app, u_jaw, np.cross(u_app, u_jaw)))

    def build(jaw):
        side = np.cross(a, jaw)
        side /= np.linalg.norm(side)
        cmc = np.column_stack((a, jaw, side)) @ r_local.T
        return cmc, cmc[:, 1]

    cmc, thumb = build(j)
    if thumb[0] < -0.55 or thumb[2] < -0.55:
        alt_cmc, alt_thumb = build(-j)
        if not (alt_thumb[0] < -0.55 or alt_thumb[2] < -0.55):
            cmc = alt_cmc
    return Rotation.from_matrix(cmc).as_quat(scalar_first=True)


def _interp_pose(start_xyz, target_xyz, quat, count):
    start = np.asarray(start_xyz, dtype=float)
    target = np.asarray(target_xyz, dtype=float)
    for alpha in np.linspace(0.0, 1.0, count, endpoint=False):
        yield (start * (1.0 - alpha) + target * alpha).tolist() + list(map(float, quat))


def _robot_state(request):
    robots = request.get("robots") or {}
    if robots:
        state = next(iter(robots.values())).get("state", {})
    else:
        state = request.get("robot_state", {})
    return state


def _target_object(now):
    object_id = os.environ.get("RUABENCH_GRASP_OBJECT", "part0")
    static_targets = {
        "part0": np.array([-0.2689, -0.2425, 0.819934], dtype=float),
        "part1": np.array([-0.2689, -0.7425, 0.819934], dtype=float),
        "part2": np.array([-0.2689, -1.2425, 0.819934], dtype=float),
        "cup0": np.array([0.03, -0.12, 0.847], dtype=float),
        "food0": np.array([-0.1256, 0.2248, 0.9435], dtype=float),
    }
    if object_id == "cup0":
        theta = 0.066 * max(0.0, now - 1.0)
        return np.array([0.03 + 0.12 * math.sin(theta), -0.12 * math.cos(theta), 0.899], dtype=float)
    if object_id not in static_targets:
        raise ValueError(f"unsupported RUABENCH_GRASP_OBJECT={object_id}")
    return static_targets[object_id].copy()


class GraspPolicy:
    def __init__(self):
        self.phase = None
        self.phase_started = None
        self.done = False
        self.trace = TRACE.open("w", encoding="utf-8")
        self.q = _hand_quat([0, 0, -1], [0, 1, 0])

    def __del__(self):
        try:
            self.trace.close()
        except Exception:
            pass

    def _record(self, request, phase, target, hand, force=None):
        state = _robot_state(request)
        tactile = state.get("tactile") or {}
        self.trace.write(
            json.dumps(
                {
                    "request_id": request.get("request_id"),
                    "sim_time_s": request.get("sim_time_s"),
                    "phase": phase,
                    "target_world": target,
                    "hand_positions_rad": hand,
                    "tactile": tactile,
                    "hand_position": state.get("hand_position"),
                    "hand_quaternion": state.get("hand_quaternion"),
                    "joint_pos": state.get("joint_pos"),
                    "force_limit_n": force,
                }
            )
            + "\n"
        )
        self.trace.flush()

    def __call__(self, request):
        if self.done:
            return {"finish": True}
        state = _robot_state(request)
        robot_id = next(iter((request.get("robots") or {"fr3_sharpa": {}})))
        now = float(request.get("sim_time_s", 0.0))
        object_id = os.environ.get("RUABENCH_GRASP_OBJECT", "part0")
        obj = _target_object(now)
        if len(state.get("hand_position", ())) != 3:
            raise RuntimeError("RUABench observation did not expose hand_position")
        current = np.asarray(state["hand_position"], dtype=float)
        new_offset = np.array([0.019, -0.050, -0.147], dtype=float)
        contact_tool = obj - new_offset
        approach_tool = contact_tool + np.array([0.0, 0.0, 0.20], dtype=float)

        schedule = (
            (0.00, "open", "hand"),
            (1.20, "open_settle", "hold"),
            (1.60, "pregrasp", "hand"),
            (2.80, "pregrasp_settle", "hold"),
            (3.20, "approach", "ee"),
            (5.20, "descend", "ee"),
            (7.60, "contact_close", "hand"),
            (8.80, "contact_settle", "ee"),
            (10.80, "prelift_settle", "hold"),
            (11.60, "lift", "ee"),
            (14.00, "hold", "ee"),
            (18.00, "finish", "hold"),
        )
        phase_index = max(i for i, (start, _, _) in enumerate(schedule) if now >= start)
        label, kind = schedule[phase_index][1:]
        entered_phase = self.phase != phase_index
        if entered_phase:
            self.phase = phase_index
            self.phase_started = now
            self.phase_target = None
        if label == "open":
            hand = _sharpa_synergy_positions(HAND_JOINTS, "open", 0.0, use_fr3_pad_knots=True)
            target, force, steps = current, None, 1
        elif label == "pregrasp":
            hand = _sharpa_synergy_positions(HAND_JOINTS, "pinch_pregrasp", 0.32, use_fr3_pad_knots=True)
            target, force, steps = current, None, 1
        elif label in {"open_settle", "pregrasp_settle", "prelift_settle"}:
            hand = None
            target, force, steps = current, None, 1
        elif label == "approach":
            hand = None
            target, force, steps = approach_tool, None, 1
        elif label == "descend":
            hand = None
            target, force, steps = contact_tool, None, 1
        elif label == "contact_close":
            hand = _sharpa_synergy_positions(HAND_JOINTS, "power", 0.98, use_fr3_pad_knots=True)
            target, force, steps = current, 8.0, 1
        elif label == "contact_settle":
            hand = None
            target, force, steps = contact_tool, None, 1
        elif label == "lift":
            hand = None
            target, force, steps = contact_tool + np.array([0.0, 0.0, 0.20]), None, 1
        elif label == "hold":
            hand = None
            target, force, steps = contact_tool + np.array([0.0, 0.0, 0.20]), None, 1
        else:
            target, hand, force, steps = current, None, None, 8
            self.done = True

        if kind == "ee" and label != "contact_settle":
            if entered_phase or self.phase_target is None:
                self.phase_target = np.asarray(target, dtype=float).copy()
            target = self.phase_target

        self._record(request, label, target.tolist(), hand, force)
        rows = []
        if kind == "hand" and entered_phase:
            rows.append(
                {
                    "robot_id": robot_id,
                    "kind": "hand_abs",
                    "values": hand,
                    "joint_names": list(HAND_JOINTS),
                    "duration_s": ACTION_DT,
                    **({"max_contact_force_n": force} if force is not None else {}),
                }
            )
        elif kind == "ee":
            rows.append(
                {
                    "robot_id": robot_id,
                    "kind": "ee_abs",
                    "values": (target - BASE).tolist() + list(map(float, self.q)),
                    "duration_s": ACTION_DT,
                }
            )
        else:
            joint_pos = np.asarray(state.get("joint_pos", ()), dtype=float)
            if joint_pos.size < len(ARM_JOINTS):
                raise RuntimeError("RUABench observation did not expose arm joint positions")
            rows.append(
                {
                    "robot_id": robot_id,
                    "kind": "joint_abs",
                    "values": joint_pos[: len(ARM_JOINTS)].tolist(),
                    "joint_names": list(ARM_JOINTS),
                    "duration_s": ACTION_DT,
                }
            )
        return {"actions": rows}


_POLICY = None


def factory(_env_id=0):
    global _POLICY
    if _POLICY is None:
        OUT.mkdir(parents=True, exist_ok=True)
        _POLICY = GraspPolicy()
    return _POLICY
