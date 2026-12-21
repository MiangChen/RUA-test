from __future__ import annotations

import json
import types
from pathlib import Path

from ruabench.env.session import SimulationSession, configure_warp_cache
from ruabench.runner import arguments
from ruabench.runner import config as runtime_config
from ruabench.runner.cli import episode_parser


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/wu15_stage_export"
STAGE = ROOT / "outputs/videos/wu15_fr3_sharpa_stage.usda"


def parse_config():
    parser = episode_parser()
    argv = [
        "--task",
        "W-U15-DEX",
        "--camera",
        "--no-depth",
        "--steps",
        "1",
        "--output",
        str(OUTPUT),
        "--mode",
        "offline",
        "--seed",
        "0",
    ]
    config, check_only = arguments.parse_episode_args(
        argv,
        parser=parser,
        resolve_episode=runtime_config.resolve_episode,
    )
    if check_only:
        raise RuntimeError("stage export unexpectedly resolved as check-only")
    return config


def export_without_camera(self, settings, poses):
    self.sim.forward()
    STAGE.parent.mkdir(parents=True, exist_ok=True)
    self.sim.stage.GetRootLayer().Export(str(STAGE))
    self.renderer = None


def main():
    config = parse_config()
    configure_warp_cache()
    session = SimulationSession()
    try:
        environment = session.create_environment(config)
        environment._build_renderer = types.MethodType(export_without_camera, environment)
        environment.reset()
        payload = {"stage": str(STAGE), "task": "W-U15-DEX", "camera_runtime": False}
        print(json.dumps(payload, indent=2))
    finally:
        if hasattr(session, "environment_run"):
            session.environment_run.close()
        session.close()


if __name__ == "__main__":
    main()
