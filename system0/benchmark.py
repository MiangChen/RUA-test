"""Randomized pose and annotation-noise sensitivity benchmark for GeneralSystem0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

SYS0_DIR = Path(__file__).resolve().parent
if str(SYS0_DIR) not in sys.path:
    sys.path.insert(0, str(SYS0_DIR))

from run_task import DEFAULT_BOLT_XY, OUT, run  # noqa: E402


def run_suite(
    length_mm: int,
    noise_xy_mm: float,
    noise_z_mm: float,
    episodes: int = 12,
    seed: int = 42,
    out_dir: Path = OUT,
    tag: str = "",
):
    rng = np.random.default_rng(seed)
    records = []
    for ep in range(episodes):
        dx = float(rng.uniform(-0.030, 0.030))
        dy = float(rng.uniform(-0.030, 0.030))
        dyaw_deg = float(rng.uniform(-30.0, 30.0))
        nx = float(rng.uniform(-noise_xy_mm, noise_xy_mm)) * 0.001 if noise_xy_mm > 0 else 0.0
        ny = float(rng.uniform(-noise_xy_mm, noise_xy_mm)) * 0.001 if noise_xy_mm > 0 else 0.0
        nz = float(rng.uniform(-noise_z_mm, noise_z_mm)) * 0.001 if noise_z_mm > 0 else 0.0
        bolt_xy = (DEFAULT_BOLT_XY[0] + dx, DEFAULT_BOLT_XY[1] + dy)
        bolt_yaw = float(np.deg2rad(dyaw_deg))

        _, res = run(
            mm=length_mm,
            bolt_xy=bolt_xy,
            bolt_yaw=bolt_yaw,
            noise_xyz=(nx, ny, nz),
            save_dir=None,
            quiet=True,
        )
        checks = res["checks"]
        passed = bool(checks["lift"] and checks["pivot"] and checks["stand"])
        rec = dict(
            episode=ep,
            dx_mm=round(dx * 1000, 2),
            dy_mm=round(dy * 1000, 2),
            dyaw_deg=round(dyaw_deg, 2),
            noise_mm=[round(nx * 1000, 2), round(ny * 1000, 2), round(nz * 1000, 2)],
            passed=passed,
            checks=checks,
            lift_clearance_mm=round(res["lift_clearance_mm"], 2),
            pivot_deg=round(res["pivot_deg"], 2),
            pivot_tail_peak_rad_s=round(res["pivot_tail_peak_rad_s"], 4),
            final_deg=round(res["final_deg"], 4),
            xy_error_mm=round(res["xy_error_mm"], 2),
            landing_stop=res["landing_stop"],
        )
        records.append(rec)

    summary = dict(
        tag=tag or f"{length_mm}mm_noise{noise_xy_mm:.1f}mm",
        length_mm=length_mm,
        episodes=episodes,
        seed=seed,
        pose_range=dict(dx_mm=[-30, 30], dy_mm=[-30, 30], dyaw_deg=[-30, 30]),
        annotation_noise_mm=dict(
            x=[-noise_xy_mm, noise_xy_mm],
            y=[-noise_xy_mm, noise_xy_mm],
            z=[-noise_z_mm, noise_z_mm],
        ),
        pass_all=sum(r["passed"] for r in records),
        pass_lift=sum(r["checks"]["lift"] for r in records),
        pass_pivot=sum(r["checks"]["pivot"] for r in records),
        pass_stand=sum(r["checks"]["stand"] for r in records),
        mean_pivot_deg=round(float(np.mean([r["pivot_deg"] for r in records if r["checks"]["lift"]])) if any(r["checks"]["lift"] for r in records) else 99.9, 2),
        mean_xy_error_mm=round(float(np.mean([r["xy_error_mm"] for r in records if r["passed"]])) if any(r["passed"] for r in records) else 99.9, 2),
        records=records,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"benchmark_{summary['tag']}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[{summary['tag']}] all={summary['pass_all']}/{episodes} | "
        f"lift={summary['pass_lift']}/{episodes} | "
        f"pivot={summary['pass_pivot']}/{episodes} | "
        f"stand={summary['pass_stand']}/{episodes} | "
        f"mean_xy(pass)={summary['mean_xy_error_mm']:.1f}mm",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    suites = [
        (60, 0.0, 0.0, "60mm_pose_only"),
        (60, 0.8, 0.5, "60mm_mask_snap_0p8mm"),
        (60, 3.0, 1.5, "60mm_raw_vlm_3mm"),
        (75, 0.0, 0.0, "75mm_pose_only"),
        (75, 3.0, 1.5, "75mm_raw_vlm_3mm"),
    ]
    for mm, nxy, nz, tag in suites:
        run_suite(mm, nxy, nz, episodes=args.episodes, seed=args.seed, tag=tag)
