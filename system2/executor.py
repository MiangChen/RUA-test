"""Live System 2 -> System 0 execution engine with permission gating and emergency stop."""

from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import uuid

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SYS0_DIR = ROOT / "system0"
for p in (str(ROOT), str(SYS0_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend import MuJoCoBackend  # noqa: E402
from logger import EpisodeLogger  # noqa: E402
from perception import CameraFrame, capture_three_cameras, render_stitched_3cam_png, resolve_plan_to_3d  # noqa: E402
from run_task import (  # noqa: E402
    DEFAULT_BOLT_XY,
    DEFAULT_BOLT_YAW,
    HAND_CLOSE,
    HAND_OPEN,
    HAND_RELEASE_MIDDLE,
    build_annotation,
    build_grasp_frame,
)
from scene import configure, model_xml, shorten  # noqa: E402
from system0 import GeneralSystem0  # noqa: E402
from validation import Recorder  # noqa: E402


class EmergencyStopError(Exception):
    """Raised inside a control step when the user triggers STOP."""


class InterruptibleBackend(MuJoCoBackend):
    """MuJoCoBackend wrapper supporting live UI frame taps and instant emergency stop."""

    def __init__(self, model, data, observer, initial_hand_position, stop_event: threading.Event, on_step=None):
        super().__init__(model, data, observer=observer, initial_hand_position=initial_hand_position)
        self._stop_event = stop_event
        self._on_step = on_step
        self._step_counter = 0

    def step(self) -> None:
        if self._stop_event.is_set():
            raise EmergencyStopError("Stopped by user")
        super().step()
        self._step_counter += 1
        if self._on_step is not None and self._step_counter % 8 == 0:
            self._on_step()


class RobotSession:
    """Thread-safe MuJoCo + GeneralSystem0 session driven by System 2 HTTP API."""

    def __init__(self, logs_dir: Path | None = None):
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._exec_thread: threading.Thread | None = None
        self.logger = EpisodeLogger(logs_dir=logs_dir)

        self.permission_mode: str = "request_review"  # "request_review" | "full_access"
        self.status: str = "idle"  # idle | planning | awaiting_review | executing | stopped | error
        self.stage_label: str = "Ready"
        self.last_error: str | None = None
        self.last_log_dir: str | None = None

        self.length_mm: int = 60
        self.bolt_xy: tuple[float, float] = DEFAULT_BOLT_XY
        self.bolt_yaw_deg: float = 0.0

        self.pending_plan: dict | None = None
        self.last_execution_result: dict | None = None
        self.history: list[dict] = []

        self._model: mj.MjModel | None = None
        self._data: mj.MjData | None = None
        self._frames: dict[str, CameraFrame] = {}
        self._latest_forces: np.ndarray = np.zeros((5, 8), dtype=float)
        self._latest_tcp: np.ndarray = np.eye(4)
        self._latest_seq: int = 0
        self._sim_time_s: float = 0.0

        self.reset_scene(length_mm=60, randomize=False)

    def set_permission_mode(self, mode: str) -> str:
        if mode not in ("request_review", "full_access"):
            raise ValueError("permission_mode must be 'request_review' or 'full_access'")
        with self._lock:
            self.permission_mode = mode
            return self.permission_mode

    def emergency_stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            if self.status == "executing":
                self.status = "stopped"
                self.stage_label = "Emergency STOP triggered"

    def reset_scene(self, length_mm: int = 60, randomize: bool = False) -> dict:
        self.emergency_stop()
        if self._exec_thread and self._exec_thread.is_alive():
            self._exec_thread.join(timeout=2.0)
        self._stop_event.clear()

        if length_mm not in (60, 75):
            raise ValueError("length_mm must be 60 or 75")
        if randomize:
            rng = np.random.default_rng()
            bolt_xy = (
                DEFAULT_BOLT_XY[0] + float(rng.uniform(-0.025, 0.025)),
                DEFAULT_BOLT_XY[1] + float(rng.uniform(-0.025, 0.025)),
            )
            yaw_deg = float(rng.uniform(-25.0, 25.0))
        else:
            bolt_xy = DEFAULT_BOLT_XY
            yaw_deg = 0.0

        pts = build_annotation(bolt_xy=bolt_xy, bolt_yaw=np.deg2rad(yaw_deg), mm=length_mm)
        T_grasp = build_grasp_frame(pts)
        T_start = T_grasp.copy()
        T_start[2, 3] += 0.11

        xml = shorten(
            model_xml({}, visual=True, bolt_xy=bolt_xy, bolt_yaw=np.deg2rad(yaw_deg)),
            length_mm,
        )
        m = mj.MjModel.from_xml_string(xml)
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
        mj.mj_forward(m, d)
        frames = capture_three_cameras(m, d)

        with self._lock:
            self.length_mm = length_mm
            self.bolt_xy = bolt_xy
            self.bolt_yaw_deg = round(yaw_deg, 2)
            self._model = m
            self._data = d
            self._frames = frames
            self._latest_forces = np.zeros((5, 8), dtype=float)
            site = m.site("pinch_tcp").id
            tcp = np.eye(4)
            tcp[:3, 3] = d.site_xpos[site]
            tcp[:3, :3] = d.site_xmat[site].reshape(3, 3)
            self._latest_tcp = tcp
            self._latest_seq = 0
            self._sim_time_s = 0.0
            self.pending_plan = None
            self.last_execution_result = None
            self.last_error = None
            self.status = "idle"
            self.stage_label = f"Scene ready ({length_mm} mm, yaw={self.bolt_yaw_deg:+.1f}°)"
            return self.state_dict()

    def get_frames(self) -> dict[str, CameraFrame]:
        with self._lock:
            return dict(self._frames)

    def render_stitched_png(self, show_grid: bool = True, include_pending: bool = True) -> bytes:
        with self._lock:
            frames = dict(self._frames)
            pending = self.pending_plan if include_pending else None
        plan = pending["plan"] if pending else None
        resolved = pending["resolved_3d"] if pending else None
        return render_stitched_3cam_png(frames, show_grid=show_grid, plan=plan, resolved=resolved)

    def begin_conversation_log(
        self,
        *,
        user_prompt: str,
        provider_id: str,
        provider_name: str,
        model: str,
    ) -> tuple[str, Path, bytes]:
        """Snapshot 3-cam RGB-D + stitched grid to disk immediately when a conversation starts."""
        with self._lock:
            frames = dict(self._frames)
            perm = self.permission_mode
            scene_info = {
                "length_mm": self.length_mm,
                "bolt_xy_mm": [round(self.bolt_xy[0] * 1000, 1), round(self.bolt_xy[1] * 1000, 1)],
                "bolt_yaw_deg": self.bolt_yaw_deg,
            }
        stitched_png = render_stitched_3cam_png(frames, show_grid=True)
        run_id, run_dir = self.logger.start_run(
            user_prompt=user_prompt,
            provider_id=provider_id,
            provider_name=provider_name,
            model=model,
            permission_mode=perm,
            scene_info=scene_info,
            frames=frames,
            stitched_input_png=stitched_png,
        )
        with self._lock:
            self.last_log_dir = str(run_dir)
        return run_id, run_dir, stitched_png

    def stage_plan(
        self,
        plan: dict,
        meta: dict,
        *,
        run_id: str | None = None,
        run_dir: Path | None = None,
        raw_vlm_text: str = "",
    ) -> dict:
        """Resolve 2D plan to 3D, persist overlay/JSON, and either pause for review or auto-execute."""
        with self._lock:
            if self.status == "executing":
                raise RuntimeError("Robot is currently executing a plan")
            frames = dict(self._frames)
            resolved = resolve_plan_to_3d(frames, plan)
            plan_id = run_id or uuid.uuid4().hex[:8]
            auto_started = self.permission_mode == "full_access"
            overlay_png = render_stitched_3cam_png(frames, show_grid=True, plan=plan, resolved=resolved)
            if run_dir is not None:
                self.logger.record_plan(
                    run_dir,
                    plan=plan,
                    resolved_3d=resolved,
                    raw_vlm_text=raw_vlm_text,
                    elapsed_s=float(meta.get("elapsed_s", 0.0)),
                    overlay_png=overlay_png,
                    auto_approved=auto_started,
                )
            entry = {
                "plan_id": plan_id,
                "run_dir": str(run_dir) if run_dir is not None else None,
                "created_at": time.strftime("%H:%M:%S"),
                "plan": plan,
                "resolved_3d": resolved,
                "meta": meta,
                "permission_mode": self.permission_mode,
                "approved": auto_started,
            }
            self.pending_plan = entry
            self.last_error = None
            if not auto_started:
                self.status = "awaiting_review"
                self.stage_label = f"Plan {plan_id} awaiting human approval"
        if auto_started:
            self.approve_and_execute(plan_id, already_logged_approval=True)
        return {
            "plan_entry": entry,
            "auto_started": auto_started,
            "state": self.state_dict(),
        }

    def reject_pending(self) -> dict:
        with self._lock:
            if self.pending_plan and self.pending_plan.get("run_dir"):
                self.logger.record_approval(Path(self.pending_plan["run_dir"]), "rejected")
            self.pending_plan = None
            if self.status == "awaiting_review":
                self.status = "idle"
                self.stage_label = "Plan rejected by operator"
            return self.state_dict()

    def approve_and_execute(
        self, plan_id: str | None = None, *, already_logged_approval: bool = False
    ) -> dict:
        with self._lock:
            if self.status == "executing":
                raise RuntimeError("Execution already in progress")
            if self.pending_plan is None:
                raise ValueError("No pending plan to execute")
            if plan_id and self.pending_plan["plan_id"] != plan_id:
                raise ValueError(f"Plan id mismatch: expected {self.pending_plan['plan_id']}")
            entry = self.pending_plan
            entry["approved"] = True
            if not already_logged_approval and entry.get("run_dir"):
                self.logger.record_approval(Path(entry["run_dir"]), "approved")
            self._stop_event.clear()
            self.status = "executing"
            self.last_error = None
            self.stage_label = "Executing Stage 1: Open & Pre-grasp"

        t = threading.Thread(target=self._run_worker, args=(entry,), daemon=True)
        self._exec_thread = t
        t.start()
        return self.state_dict()

    def _run_worker(self, entry: dict) -> None:
        plan = entry["plan"]
        resolved = entry["resolved_3d"]
        params = plan["params"]
        points = {
            "P_head": np.array(resolved["P_head"], dtype=float),
            "P_grasp": np.array(resolved["P_grasp"], dtype=float),
            "P_tip": np.array(resolved["P_tip"], dtype=float),
            "P_place": np.array(resolved["P_place"], dtype=float),
        }
        T_grasp = build_grasp_frame(points)
        T_place = T_grasp.copy()
        T_place[:2, 3] = points["P_place"][:2]
        T_place[2, 3] = 0.0

        with self._lock:
            m = self._model
            d = self._data
            mm = self.length_mm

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
        log = Recorder(m, d, mm)

        def refresh_ui():
            fb = backend.feedback
            frames = capture_three_cameras(m, d)
            with self._lock:
                self._frames = frames
                self._latest_forces = fb.finger_normal_forces.copy()
                self._latest_tcp = fb.tcp_pose.copy()
                self._latest_seq = fb.sequence
                self._sim_time_s = fb.timestamp_s

        backend = InterruptibleBackend(
            m, d, log, initial_hand_position=open_vec, stop_event=self._stop_event, on_step=refresh_ui
        )
        s = GeneralSystem0(backend)

        def pose_at(base_T, z):
            a = base_T.copy()
            a[2, 3] = z
            return a

        def hand(ap_dict, forces, stiffs, **options):
            s.set_hand(ap_dict, dict(zip(s.names, forces)), dict(zip(s.names, stiffs)), **options)

        def set_stage(idx: int, label: str):
            log.stage = idx
            with self._lock:
                self.stage_label = label

        k_stiff = (2200.0, 2200.0, 2200.0)
        grasp_forces = params["grasp_forces_N"]
        pivot_forces = params["pivot_forces_N"]
        lift_h = float(params["lift_height_m"])
        pivot_hold = float(params["pivot_hold_s"])

        try:
            set_stage(1, "Stage 1/8: Open hand & approach above P_grasp")
            hand(HAND_OPEN, [2.0, 2.0, 2.0], [1200.0, 1200.0, 1200.0], hold_s=0.06)
            s.move_tcp(pose_at(T_grasp, T_grasp[2, 3] + 0.05), k_stiff, speed=0.18, hold_s=0.08)

            set_stage(2, "Stage 2/8: Compliant tactile descent to P_grasp")
            s.move_tcp(
                T_grasp,
                (2200.0, 2200.0, 600.0),
                speed=0.08,
                hold_s=0.08,
                stop_on_finger_force=1.20,
            )

            set_stage(3, "Stage 3/8: Three-finger 8-pt force-clamped pinch")
            hand(HAND_CLOSE, grasp_forces, [1200.0, 1200.0, 1200.0], hold_s=0.16)

            set_stage(4, f"Stage 4/8: Lift to z={lift_h*1000:.0f} mm")
            s.move_tcp(pose_at(T_grasp, lift_h), k_stiff, speed=0.18, hold_s=0.12)

            if plan["action_mode"] == "stand_upright":
                set_stage(5, "Stage 5/8: Release middle finger -> gravity pivot")
                hand(HAND_RELEASE_MIDDLE, pivot_forces, [800.0, 800.0, 1200.0], hold_s=pivot_hold)

                set_stage(6, "Stage 6/8: Firm pinch & transit to P_place")
                hand(HAND_RELEASE_MIDDLE, [2.4, 2.4, 2.0], [1000.0, 1000.0, 1200.0], hold_s=0.10)
                s.move_tcp(pose_at(T_place, lift_h), k_stiff, speed=0.12, hold_s=0.15)

                set_stage(7, "Stage 7/8: Compliant descent & tactile touchdown")
                s.move_tcp(pose_at(T_place, 0.068), (2000.0, 2000.0, 800.0), speed=0.08, hold_s=0.12)
                log.stop = s.move_tcp(
                    pose_at(T_place, 0.046),
                    (2000.0, 2000.0, 350.0),
                    speed=0.02,
                    hold_s=0.15,
                    stop_on_finger_force=0.45,
                )
            else:
                set_stage(5, "Stage 5/8: Skip pivot (pick_and_place mode)")
                set_stage(6, "Stage 6/8: Transit to P_place")
                s.move_tcp(pose_at(T_place, lift_h), k_stiff, speed=0.12, hold_s=0.12)
                set_stage(7, "Stage 7/8: Descend to tabletop")
                log.stop = s.move_tcp(
                    pose_at(T_place, 0.025),
                    (2000.0, 2000.0, 450.0),
                    speed=0.05,
                    hold_s=0.12,
                    stop_on_finger_force=0.50,
                )

            set_stage(8, "Stage 8/8: Open fingers, retract & verify upright (1.5 s)")
            hand(HAND_OPEN, [2.0, 2.0, 2.0], [1200.0, 1200.0, 1200.0], hold_s=0.12)
            observation_s = 1.5
            s.move_tcp(pose_at(T_place, 0.18), k_stiff, speed=0.16, hold_s=0.20 + observation_s)

            refresh_ui()
            metrics = log.score(tuple(points["P_place"][:2]), observation_s)
            if entry.get("run_dir"):
                final_png = render_stitched_3cam_png(self.get_frames(), show_grid=False)
                self.logger.record_execution(
                    Path(entry["run_dir"]),
                    status="completed",
                    rows=log.rows,
                    metrics=metrics,
                    final_3cam_png=final_png,
                )
            with self._lock:
                self.last_execution_result = metrics
                self.status = "idle"
                ok = all(metrics["checks"].values())
                self.stage_label = (
                    f"Completed ({'PASS' if ok else 'PARTIAL'} | final={metrics['final_deg']:.2f}° | xy={metrics['xy_error_mm']:.1f} mm)"
                )
                self.history.append(
                    {
                        "plan_id": entry["plan_id"],
                        "run_dir": entry.get("run_dir"),
                        "time": entry["created_at"],
                        "provider": entry["meta"].get("provider_name", "manual"),
                        "prompt": entry["meta"].get("user_prompt", ""),
                        "checks": metrics["checks"],
                        "final_deg": round(metrics["final_deg"], 3),
                        "xy_error_mm": round(metrics["xy_error_mm"], 2),
                    }
                )
        except EmergencyStopError:
            refresh_ui()
            if entry.get("run_dir"):
                final_png = render_stitched_3cam_png(self.get_frames(), show_grid=False)
                self.logger.record_execution(
                    Path(entry["run_dir"]),
                    status="stopped",
                    rows=log.rows,
                    final_3cam_png=final_png,
                )
            with self._lock:
                self.status = "stopped"
                self.stage_label = "Stopped by operator"
        except Exception as exc:
            if entry.get("run_dir"):
                self.logger.record_execution(
                    Path(entry["run_dir"]),
                    status="error",
                    rows=log.rows if log.rows else None,
                    error_msg=str(exc),
                )
            with self._lock:
                self.status = "error"
                self.last_error = str(exc)
                self.stage_label = f"Execution error: {exc}"

    def state_dict(self) -> dict:
        with self._lock:
            finger_totals = [round(float(np.sum(self._latest_forces[i])), 2) for i in range(5)]
            return {
                "status": self.status,
                "permission_mode": self.permission_mode,
                "stage_label": self.stage_label,
                "last_error": self.last_error,
                "scene": {
                    "length_mm": self.length_mm,
                    "bolt_xy_mm": [round(self.bolt_xy[0] * 1000, 1), round(self.bolt_xy[1] * 1000, 1)],
                    "bolt_yaw_deg": self.bolt_yaw_deg,
                },
                "telemetry": {
                    "sequence": self._latest_seq,
                    "sim_time_s": round(self._sim_time_s, 3),
                    "tcp_xyz_mm": [round(float(v) * 1000, 1) for v in self._latest_tcp[:3, 3]],
                    "finger_totals_N": finger_totals,
                    "taxels_5x8": np.round(self._latest_forces, 2).tolist(),
                },
                "pending_plan": self.pending_plan,
                "last_execution_result": self.last_execution_result,
                "last_log_dir": self.last_log_dir,
                "logs_root": str(self.logger.logs_dir),
                "history": self.history[-10:],
            }
