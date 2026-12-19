"""Headless Isaac Sim + Isaac Lab environment smoke test."""

import argparse
import os
import sys

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True

    app_launcher = AppLauncher(args)
    app = app_launcher.app

    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext

    simulation = SimulationContext(SimulationCfg(dt=1.0 / 60.0))
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/GroundPlane", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0)
    light_cfg.func("/World/Light", light_cfg)
    simulation.reset()

    for _ in range(args.steps):
        simulation.step(render=False)

    print(f"Isaac Sim + Isaac Lab smoke test OK after {args.steps} steps")
    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
