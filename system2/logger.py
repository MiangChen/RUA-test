"""Automatic per-conversation & execution episode logger for System 2."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
import uuid

import numpy as np

from perception import CameraFrame, encode_camera_jpeg

DEFAULT_LOGS_DIR = Path(__file__).resolve().parent / "logs"


class EpisodeLogger:
    """Persists every System 2 conversation, 3-cam RGB-D snapshot, plan, and execution trace."""

    def __init__(self, logs_dir: Path | None = None):
        self.logs_dir = Path(logs_dir) if logs_dir is not None else DEFAULT_LOGS_DIR
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def start_run(
        self,
        *,
        user_prompt: str,
        provider_id: str,
        provider_name: str,
        model: str,
        permission_mode: str,
        scene_info: dict,
        frames: dict[str, CameraFrame],
        stitched_input_png: bytes,
    ) -> tuple[str, Path]:
        run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        run_dir = self.logs_dir / run_id
        raw_dir = run_dir / "raw_cams"
        raw_dir.mkdir(parents=True, exist_ok=True)

        (run_dir / "input_3cam_grid.png").write_bytes(stitched_input_png)
        depth_bundle = {}
        for cam_name, cf in frames.items():
            (raw_dir / f"{cam_name}.jpg").write_bytes(encode_camera_jpeg(cf.rgb, quality=92))
            depth_bundle[f"{cam_name}_depth"] = cf.depth
            depth_bundle[f"{cam_name}_pos"] = cf.cam_pos
            depth_bundle[f"{cam_name}_mat"] = cf.cam_mat
            depth_bundle[f"{cam_name}_fovy"] = np.array([cf.fovy_deg], dtype=float)
        np.savez_compressed(raw_dir / "rgbd_meta.npz", **depth_bundle)

        record = {
            "run_id": run_id,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "permission_mode": permission_mode,
            "scene": scene_info,
            "request": {
                "user_prompt": user_prompt,
                "provider_id": provider_id,
                "provider_name": provider_name,
                "model": model,
            },
            "vlm_response": None,
            "plan": None,
            "resolved_3d": None,
            "approval": {"decision": "pending", "timestamp": None},
            "execution": {"status": "not_started", "finished_at": None, "error": None},
        }
        self._write_json(run_dir / "conversation.json", record)
        return run_id, run_dir

    def record_plan(
        self,
        run_dir: Path,
        *,
        plan: dict,
        resolved_3d: dict,
        raw_vlm_text: str,
        elapsed_s: float,
        overlay_png: bytes,
        auto_approved: bool,
    ) -> None:
        (run_dir / "overlay_preview.png").write_bytes(overlay_png)
        rec = self._read_json(run_dir / "conversation.json")
        rec["vlm_response"] = {
            "elapsed_s": elapsed_s,
            "raw_text": raw_vlm_text,
        }
        rec["plan"] = plan
        rec["resolved_3d"] = resolved_3d
        if auto_approved:
            rec["approval"] = {
                "decision": "auto_approved",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        self._write_json(run_dir / "conversation.json", rec)

    def record_planner_error(self, run_dir: Path, error_msg: str) -> None:
        rec = self._read_json(run_dir / "conversation.json")
        rec["vlm_response"] = {"error": error_msg}
        rec["execution"] = {
            "status": "planner_error",
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "error": error_msg,
        }
        self._write_json(run_dir / "conversation.json", rec)

    def record_approval(self, run_dir: Path, decision: str) -> None:
        rec = self._read_json(run_dir / "conversation.json")
        rec["approval"] = {
            "decision": decision,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        if decision == "rejected":
            rec["execution"] = {
                "status": "rejected",
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "error": None,
            }
        self._write_json(run_dir / "conversation.json", rec)

    def record_execution(
        self,
        run_dir: Path,
        *,
        status: str,
        rows: list[dict] | None = None,
        metrics: dict | None = None,
        final_3cam_png: bytes | None = None,
        error_msg: str | None = None,
    ) -> None:
        if rows:
            with (run_dir / "execution_trace.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if metrics is not None:
            self._write_json(run_dir / "result.json", metrics)
        if final_3cam_png is not None:
            (run_dir / "final_3cam.png").write_bytes(final_3cam_png)

        rec = self._read_json(run_dir / "conversation.json")
        rec["execution"] = {
            "status": status,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "error": error_msg,
            "checks": metrics.get("checks") if isinstance(metrics, dict) else None,
            "final_deg": metrics.get("final_deg") if isinstance(metrics, dict) else None,
            "xy_error_mm": metrics.get("xy_error_mm") if isinstance(metrics, dict) else None,
        }
        self._write_json(run_dir / "conversation.json", rec)

    def list_runs(self, limit: int = 20) -> list[dict]:
        if not self.logs_dir.exists():
            return []
        entries = []
        for path in sorted(self.logs_dir.iterdir(), reverse=True):
            conv = path / "conversation.json"
            if not conv.is_file():
                continue
            try:
                rec = self._read_json(conv)
            except Exception:
                continue
            entries.append(
                {
                    "run_id": rec.get("run_id", path.name),
                    "dir": str(path),
                    "started_at": rec.get("started_at"),
                    "permission_mode": rec.get("permission_mode"),
                    "prompt": (rec.get("request") or {}).get("user_prompt", ""),
                    "provider": (rec.get("request") or {}).get("provider_name", ""),
                    "model": (rec.get("request") or {}).get("model", ""),
                    "approval": (rec.get("approval") or {}).get("decision"),
                    "status": (rec.get("execution") or {}).get("status"),
                    "checks": (rec.get("execution") or {}).get("checks"),
                }
            )
            if len(entries) >= limit:
                break
        return entries

    @staticmethod
    def _write_json(path: Path, obj: dict) -> None:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _read_json(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))
