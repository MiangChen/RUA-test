"""Integration & unit tests for System 2 (CCS loader, 3-cam perception, permission gating, HTTP API)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

SYS2_DIR = Path(__file__).resolve().parents[1]
if str(SYS2_DIR) not in sys.path:
    sys.path.insert(0, str(SYS2_DIR))

from ccs_config import load_ccs_providers  # noqa: E402
from planner import validate_plan  # noqa: E402
from server import create_server  # noqa: E402


class TestSystem2(unittest.TestCase):
    def test_ccs_providers_load_and_redact_secrets(self):
        provs = load_ccs_providers()
        self.assertGreater(len(provs), 0, "Expected at least one configured CCS provider")
        for p in provs:
            pub = p.public_dict()
            self.assertNotIn("api_key", pub)
            self.assertNotIn("headers", pub)
            # Ensure actual secret value never appears in serialized public dict
            serialized = json.dumps(pub)
            if p.api_key:
                self.assertNotIn(p.api_key, serialized)

    def test_validate_plan_checks_bounds(self):
        valid = validate_plan(
            {
                "arm": "right",
                "action_mode": "stand_upright",
                "keypoints": {
                    "object_head": {"cam": "right_wrist_cam", "xy": [500, 300]},
                    "grasp_point": {"cam": "right_wrist_cam", "xy": [420, 350]},
                    "object_tip": {"cam": "right_wrist_cam", "xy": [300, 420]},
                    "place_target": {"cam": "head_cam", "xy": [500, 500]},
                },
            }
        )
        self.assertEqual(valid["arm"], "right")
        with self.assertRaises(ValueError):
            validate_plan(
                {
                    "keypoints": {
                        "object_head": {"cam": "right_wrist_cam", "xy": [1200, 300]},
                        "grasp_point": {"cam": "right_wrist_cam", "xy": [420, 350]},
                        "object_tip": {"cam": "right_wrist_cam", "xy": [300, 420]},
                        "place_target": {"cam": "head_cam", "xy": [500, 500]},
                    }
                }
            )

    def test_http_server_permission_modes_and_cameras(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            logs_dir = Path(tmpdir) / "logs"
            server, app = create_server("127.0.0.1", 0, logs_dir=logs_dir)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. HTML index + providers + state
                with urllib.request.urlopen(f"{base}/") as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn(b"System 2 Console", r.read())
                with urllib.request.urlopen(f"{base}/api/providers") as r:
                    pdata = json.loads(r.read().decode())
                    self.assertGreater(len(pdata["providers"]), 0)
                with urllib.request.urlopen(f"{base}/api/state") as r:
                    st = json.loads(r.read().decode())
                    self.assertEqual(st["permission_mode"], "request_review")
                    self.assertEqual(st["status"], "idle")

                # 2. All 3 cameras & stitched grid return valid images
                for cam in ("head_cam", "left_wrist_cam", "right_wrist_cam"):
                    with urllib.request.urlopen(f"{base}/api/camera/{cam}") as r:
                        jpg = r.read()
                        self.assertTrue(jpg.startswith(b"\xff\xd8"))
                with urllib.request.urlopen(f"{base}/api/stitched?grid=1&overlay=1") as r:
                    png = r.read()
                    self.assertTrue(png.startswith(b"\x89PNG"))

                # 3. request_review mode pauses plan & persists full conversation artifacts
                sample_plan = {
                    "plan": {
                        "reasoning": "test review gate",
                        "arm": "right",
                        "action_mode": "stand_upright",
                        "keypoints": {
                            "object_head": {"cam": "right_wrist_cam", "xy": [500, 350]},
                            "grasp_point": {"cam": "right_wrist_cam", "xy": [450, 400]},
                            "object_tip": {"cam": "right_wrist_cam", "xy": [380, 450]},
                            "place_target": {"cam": "head_cam", "xy": [500, 500]},
                        },
                        "mask_snap": True,
                    }
                }
                req = urllib.request.Request(
                    f"{base}/api/manual_plan",
                    data=json.dumps(sample_plan).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req) as r:
                    res = json.loads(r.read().decode())
                    self.assertFalse(res["auto_started"])
                    self.assertEqual(res["state"]["status"], "awaiting_review")
                    run_dir = Path(res["plan_entry"]["run_dir"])
                    self.assertTrue((run_dir / "input_3cam_grid.png").is_file())
                    self.assertTrue((run_dir / "overlay_preview.png").is_file())
                    self.assertTrue((run_dir / "conversation.json").is_file())
                    self.assertTrue((run_dir / "raw_cams" / "rgbd_meta.npz").is_file())
                    self.assertTrue((run_dir / "raw_cams" / "right_wrist_cam.jpg").is_file())

                # Reject records rejection to disk and returns to idle
                req_rej = urllib.request.Request(
                    f"{base}/api/reject",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_rej) as r:
                    res = json.loads(r.read().decode())
                    self.assertEqual(res["state"]["status"], "idle")
                conv = json.loads((run_dir / "conversation.json").read_text())
                self.assertEqual(conv["approval"]["decision"], "rejected")

                # 4. Switch to full_access -> auto-commits execution immediately, then STOP cleanly halts & logs trace
                req_perm = urllib.request.Request(
                    f"{base}/api/permission",
                    data=json.dumps({"mode": "full_access"}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_perm) as r:
                    res = json.loads(r.read().decode())
                    self.assertEqual(res["permission_mode"], "full_access")

                req_auto = urllib.request.Request(
                    f"{base}/api/manual_plan",
                    data=json.dumps(sample_plan).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_auto) as r:
                    res = json.loads(r.read().decode())
                    self.assertTrue(res["auto_started"])
                    self.assertEqual(res["state"]["status"], "executing")
                    auto_dir = Path(res["plan_entry"]["run_dir"])

                time.sleep(0.20)
                req_stop = urllib.request.Request(
                    f"{base}/api/stop",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_stop) as r:
                    res = json.loads(r.read().decode())
                    self.assertIn(res["state"]["status"], ("stopped", "idle"))
                if app.session._exec_thread:
                    app.session._exec_thread.join(timeout=2.0)
                self.assertTrue((auto_dir / "execution_trace.csv").is_file())
                self.assertTrue((auto_dir / "final_3cam.png").is_file())

                with urllib.request.urlopen(f"{base}/api/logs") as r:
                    logs_data = json.loads(r.read().decode())
                    self.assertEqual(len(logs_data["runs"]), 2)
            finally:
                app.session.emergency_stop()
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
