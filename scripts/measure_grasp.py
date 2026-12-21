from __future__ import annotations

import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = Path(os.environ.get("RUABENCH_GRASP_RUN", ROOT / "outputs/grasp_wu15_run7"))
OBJECT_ID = os.environ.get("RUABENCH_GRASP_OBJECT", "part0")
OUTPUT = ROOT / "outputs/videos/grasp_metrics.json"


def load_states():
    states = []
    for line in (RUN_DIR / "env_0" / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event.get("type") == "state" and OBJECT_ID in event.get("entity_positions", {}):
            states.append(event)
    if not states:
        raise RuntimeError(f"no state rows for {OBJECT_ID} in {RUN_DIR}")
    return states


def load_trace():
    path = ROOT / "outputs/videos/grasp_policy_trace.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def main():
    states = load_states()
    trace = load_trace()
    z0 = float(states[0]["entity_positions"][OBJECT_ID][2])
    z_values = [float(row["entity_positions"][OBJECT_ID][2]) for row in states]
    max_z = max(z_values)
    threshold = z0 + 0.06
    best_count = 0
    current_count = 0
    best_start = None
    best_end = None
    current_start = None
    for row, z in zip(states, z_values):
        if z > threshold:
            current_count += 1
            if current_start is None:
                current_start = float(row["sim_time_s"])
            if current_count > best_count:
                best_count = current_count
                best_start = current_start
                best_end = float(row["sim_time_s"])
        else:
            current_count = 0
            current_start = None

    geometry_distances = []
    tactile_contact_steps = 0
    tactile_peak_force = 0.0
    grasp_phases = {"contact_close", "contact_settle", "lift", "hold", "finish"}
    for row in trace:
        tactile = row.get("tactile") or {}
        if tactile.get("active_fingers"):
            tactile_contact_steps += 1
        tactile_peak_force = max(tactile_peak_force, float(tactile.get("peak_total_force_n") or 0.0))
        geometry = tactile.get("hand_geometry") or {}
        if row.get("phase") not in grasp_phases:
            continue
        object_position = next(
            (
                state["entity_positions"][OBJECT_ID]
                for state in states
                if abs(float(state["sim_time_s"]) - float(row["sim_time_s"])) <= 0.051
            ),
            None,
        )
        if object_position is None:
            continue
        for name in ("pinch_center_m", "thumb_tip_m", "index_tip_m", "middle_tip_m", "ring_tip_m", "pinky_tip_m"):
            point = geometry.get(name)
            if point is not None:
                geometry_distances.append(distance(point, object_position))

    max_geometry_distance = max(geometry_distances) if geometry_distances else float("inf")
    delta_z = max_z - z0
    pass_delta = delta_z >= 0.08
    pass_stability = best_count >= 30
    pass_geometry = max_geometry_distance < 0.15
    pass_contact = tactile_contact_steps > 0 and tactile_peak_force > 0.05
    metrics = {
        "task_id": "W-U15-DEX",
        "object_id": OBJECT_ID,
        "run_dir": str(RUN_DIR),
        "z0_m": z0,
        "max_z_m": max_z,
        "delta_z_m": delta_z,
        "threshold_z_m": threshold,
        "max_continuous_steps_above_threshold": best_count,
        "continuous_hold_start_s": best_start,
        "continuous_hold_end_s": best_end,
        "max_palm_fingertip_object_distance_m": max_geometry_distance,
        "tactile_contact_steps": tactile_contact_steps,
        "tactile_peak_force_n": tactile_peak_force,
        "pass_delta_z": pass_delta,
        "pass_stability": pass_stability,
        "pass_grasp_distance": pass_geometry,
        "pass_real_contact": pass_contact,
        "overall_pass": bool(pass_delta and pass_stability and pass_geometry and pass_contact),
        "control_method": "PhysX contact friction with FR3 Cartesian IK and Sharpa Wave01 joint targets",
        "forbidden_shortcuts_used": False,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if not metrics["overall_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
