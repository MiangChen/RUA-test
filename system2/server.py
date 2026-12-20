"""Stdlib HTTP control server for System 2 (CCS VLM planner + GeneralSystem0 executor)."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import traceback
from urllib.parse import parse_qs, urlparse

SYS2_DIR = Path(__file__).resolve().parent
if str(SYS2_DIR) not in sys.path:
    sys.path.insert(0, str(SYS2_DIR))

from ccs_config import CCSProvider, load_ccs_providers  # noqa: E402
from executor import RobotSession  # noqa: E402
from perception import encode_camera_jpeg  # noqa: E402
from planner import query_vlm_plan, validate_plan  # noqa: E402

WEB_DIR = SYS2_DIR / "web"


class System2App:
    """Shared application state holding the RobotSession and live CCS providers."""

    def __init__(self, ccs_db: Path | None = None, logs_dir: Path | None = None):
        self.ccs_db = ccs_db
        self.session = RobotSession(logs_dir=logs_dir)
        self.providers: dict[str, CCSProvider] = {}
        self.reload_providers()

    def reload_providers(self) -> list[dict]:
        items = load_ccs_providers(self.ccs_db)
        self.providers = {p.id: p for p in items}
        return [p.public_dict() for p in items]


def make_handler(app: System2App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep console clean
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: dict, status: int = 200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", status=status)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    html = (WEB_DIR / "index.html").read_bytes()
                    self._send_bytes(html, "text/html; charset=utf-8")
                    return
                if path == "/api/state":
                    self._send_json(app.session.state_dict())
                    return
                if path == "/api/providers":
                    provs = app.reload_providers()
                    self._send_json({"providers": provs})
                    return
                if path == "/api/logs":
                    self._send_json(
                        {
                            "logs_root": str(app.session.logger.logs_dir),
                            "runs": app.session.logger.list_runs(limit=30),
                        }
                    )
                    return
                if path.startswith("/api/camera/"):
                    cam = path.split("/api/camera/", 1)[1]
                    frames = app.session.get_frames()
                    if cam not in frames:
                        self._send_json({"error": f"Unknown camera: {cam}"}, status=404)
                        return
                    jpg = encode_camera_jpeg(frames[cam].rgb)
                    self._send_bytes(jpg, "image/jpeg")
                    return
                if path == "/api/stitched":
                    show_grid = qs.get("grid", ["1"])[0] != "0"
                    overlay = qs.get("overlay", ["1"])[0] != "0"
                    png = app.session.render_stitched_png(
                        show_grid=show_grid, include_pending=overlay
                    )
                    self._send_bytes(png, "image/png")
                    return
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/permission":
                    mode = app.session.set_permission_mode(str(body.get("mode", "")))
                    self._send_json({"permission_mode": mode, "state": app.session.state_dict()})
                    return
                if path == "/api/reset":
                    length_mm = int(body.get("length_mm", 60))
                    randomize = bool(body.get("randomize", False))
                    st = app.session.reset_scene(length_mm=length_mm, randomize=randomize)
                    self._send_json({"state": st})
                    return
                if path == "/api/stop":
                    app.session.emergency_stop()
                    self._send_json({"state": app.session.state_dict()})
                    return
                if path == "/api/approve":
                    plan_id = body.get("plan_id")
                    st = app.session.approve_and_execute(plan_id=plan_id)
                    self._send_json({"state": st})
                    return
                if path == "/api/reject":
                    st = app.session.reject_pending()
                    self._send_json({"state": st})
                    return
                if path == "/api/manual_plan":
                    plan = validate_plan(body.get("plan", body))
                    user_prompt = str(body.get("prompt", "Manual keypoint plan"))
                    run_id, run_dir, _ = app.session.begin_conversation_log(
                        user_prompt=user_prompt,
                        provider_id="manual",
                        provider_name="Manual Click",
                        model="human-operator",
                    )
                    res = app.session.stage_plan(
                        plan,
                        meta={
                            "provider_id": "manual",
                            "provider_name": "Manual Click",
                            "model": "human-operator",
                            "elapsed_s": 0.0,
                            "user_prompt": user_prompt,
                        },
                        run_id=run_id,
                        run_dir=run_dir,
                        raw_vlm_text=json.dumps(plan, ensure_ascii=False),
                    )
                    self._send_json(res)
                    return
                if path == "/api/chat":
                    prompt = str(body.get("prompt", "")).strip()
                    if not prompt:
                        self._send_json({"error": "Prompt cannot be empty"}, status=400)
                        return
                    app.reload_providers()
                    provider_id = str(body.get("provider_id", "")).strip()
                    model_override = body.get("model")
                    provider = app.providers.get(provider_id)
                    if provider is None:
                        if not app.providers:
                            self._send_json(
                                {"error": "No CCS providers found in ~/.cc-switch/cc-switch.db"},
                                status=400,
                            )
                            return
                        provider = next(iter(app.providers.values()))
                    chosen_model = str(model_override) if model_override else provider.model
                    app.session.status = "planning"
                    app.session.stage_label = f"Querying {provider.name} ({chosen_model})..."
                    run_id, run_dir, png_bytes = app.session.begin_conversation_log(
                        user_prompt=prompt,
                        provider_id=provider.id,
                        provider_name=provider.name,
                        model=chosen_model,
                    )
                    try:
                        vlm_res = query_vlm_plan(
                            provider,
                            prompt,
                            png_bytes,
                            model_override=chosen_model,
                        )
                    except Exception as exc:
                        app.session.logger.record_planner_error(run_dir, str(exc))
                        app.session.status = "error"
                        app.session.last_error = str(exc)
                        app.session.stage_label = f"Planner error: {exc}"
                        self._send_json({"error": str(exc), "state": app.session.state_dict()}, status=502)
                        return
                    staged = app.session.stage_plan(
                        vlm_res["plan"],
                        meta={
                            "provider_id": vlm_res["provider_id"],
                            "provider_name": vlm_res["provider_name"],
                            "model": vlm_res["model"],
                            "elapsed_s": vlm_res["elapsed_s"],
                            "user_prompt": prompt,
                        },
                        run_id=run_id,
                        run_dir=run_dir,
                        raw_vlm_text=vlm_res["raw_text"],
                    )
                    self._send_json(staged)
                    return
                self._send_json({"error": "Not found"}, status=404)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)

    return Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8780,
    ccs_db: Path | None = None,
    logs_dir: Path | None = None,
):
    app = System2App(ccs_db=ccs_db, logs_dir=logs_dir)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    return server, app


def main():
    ap = argparse.ArgumentParser(description="System 2 HTTP Console (CCS + GeneralSystem0)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8780)
    args = ap.parse_args()
    server, app = create_server(args.host, args.port)
    print(
        f"System 2 Console running at http://{args.host}:{args.port} "
        f"(CCS providers loaded: {len(app.providers)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
