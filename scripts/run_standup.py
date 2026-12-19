"""Run the seven-stage G1 RY-H5 bolt stand-up task."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--open-loop', action='store_true')
    parser.add_argument('--trace-dir', type=Path)
    parser.add_argument('--arm', choices=('g1_ryh5',), default='g1_ryh5')
    parser.add_argument('--video-layout', choices=('dual', '3cam', '2x2'), default='dual')
    parser.add_argument('--audit-dir', type=Path, help='Save joint and link poses for offline mesh checks')
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--domain-rand", action="store_true", help="Randomize pose, friction, mass and controller observations")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--record-video", type=Path)
    parser.add_argument("--video-fps", type=int, default=30)
    parser.add_argument("--video-width", type=int, default=1920)
    parser.add_argument("--video-height", type=int, default=1080)
    parser.add_argument("--video-backend", choices=('egl', 'rtx'), default='egl')
    parser.add_argument("--duration", type=float, default=9.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.video_layout in ('3cam', '2x2') and args.video_backend != 'egl':
        parser.error(f'{args.video_layout} requires --video-backend egl')
    args.randomize |= args.domain_rand
    if args.num_episodes < 1 or args.duration <= 0:
        parser.error('Episode count and duration must be positive')
    args.headless = not args.gui
    if args.record_video:
        if not 1 <= args.video_fps <= 120 or args.record_video.suffix.lower() != '.mp4':
            parser.error('Recording requires an MP4 path and 1–120 fps')
        if any(size < 240 or size % 2 for size in (args.video_width, args.video_height)):
            parser.error('Video dimensions must be even and at least 240')
        args.enable_cameras = args.video_backend == 'rtx'
    app_launcher = AppLauncher(args)
    app = app_launcher.app

    import omni.kit.app
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext

    from sharpa_bolt.assets import BOLT_SPEC, flat_bolt_pose
    from sharpa_bolt.scene_cfg import G1BoltSceneCfg
    from sharpa_bolt.task import StandupTask, TaskStage

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    extension_manager = omni.kit.app.get_app().get_extension_manager()
    extension_manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf-2.4.31", True)
    simulation = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device="cuda:0"))
    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0)
    light_cfg.func("/World/Light", light_cfg)
    cfg = G1BoltSceneCfg()
    scene = InteractiveScene(cfg)
    video = None
    if args.record_video:
        from sharpa_bolt.video import Recorder
        video = Recorder(args.record_video, args.video_width, args.video_height, args.video_fps, args.video_backend, scene, args.video_layout)
    simulation.reset()
    robot = scene["robot"]
    bolt = scene["bolt"]
    contact_sensor = scene["bolt_contact"]
    indices = torch.tensor([0], dtype=torch.int32)
    surfaces = {}
    for name, asset in (("robot", robot), ("bolt", bolt), ("table", scene["table"])):
        view = asset.root_physx_view
        materials = view.get_material_properties().clone()
        if name != 'table':
            materials[..., :3] = materials.new_tensor([BOLT_SPEC.static_friction, BOLT_SPEC.dynamic_friction, BOLT_SPEC.restitution])
            if name == 'robot':
                materials[..., :3] = materials.new_tensor([1.15, .95, 0.])
            view.set_material_properties(materials, indices)
        surfaces[name] = (view, materials)
    body = bolt.root_physx_view
    masses = body.get_masses().clone()
    inertias = body.get_inertias().clone()
    table_top = scene['table'].data.root_pos_w[0, 2].item() + cfg.table.spawn.size[2] / 2
    task = StandupTask(robot, bolt, contact_sensor, table_top_z=table_top, arm=args.arm)
    task.open_loop = args.open_loop
    results = []
    dt = 1.0 / 120.0

    for episode in range(args.num_episodes):
        scene.reset()
        task.controller.reset()
        if task.controller.hold_joint_ids:
            robot.set_joint_effort_target(robot.root_physx_view.get_gravity_compensation_forces())
        offset_x = random.uniform(-.04, .04) if args.randomize else 0.
        offset_y = random.uniform(-.04, .04) if args.randomize else 0.
        yaw = math.radians(random.uniform(-30., 30.)) if args.randomize else 0.
        friction = {}
        if args.domain_rand:
            for name, (view, baseline) in surfaces.items():
                friction[name] = random.uniform(.75, 1.25)
                materials = baseline.clone()
                materials[..., :2] *= friction[name]
                view.set_material_properties(materials, indices)
            scale = random.uniform(.85, 1.15)
            body.set_masses(masses * scale, indices)
            body.set_inertias(inertias * scale, indices)
            task.noise = np.random.default_rng([args.seed, episode])
        pose = flat_bolt_pose(offset_x - .043 * math.cos(yaw), offset_y - .043 * math.sin(yaw), table_top, yaw)
        bolt_pose = bolt.data.root_state_w.new_tensor([pose])
        bolt.write_root_pose_to_sim(bolt_pose)
        bolt.write_root_velocity_to_sim(torch.zeros_like(bolt.data.root_vel_w))
        scene.write_data_to_sim()
        samples = []
        states = []

        def sample_robot():
            if args.audit_dir:
                states.append(torch.cat((robot.data.joint_pos[0], robot.data.body_state_w[0, :, :7].flatten())))

        for frame in range(60):
            simulation.step(render=args.gui)
            scene.update(dt)
            sample_robot()
            task.controller.observe(robot.data.joint_pos[:, task.controller.arm_joint_ids])
            if args.domain_rand and frame >= 36:
                samples.append(task.observed_bolt())
        task.reset(samples)
        max_steps = int(args.duration / dt)
        if video:
            video.prepare(simulation, task.center)
        for step in range(1, max_steps + 1):
            task.step(simulation, scene, dt)
            sample_robot()
            done = task.stage is TaskStage.VERIFY_HOLD and task.metrics.upright_hold_sec >= 0.6
            if video:
                video.capture(simulation, task, step, done or step == max_steps)
            if done:
                break
        metrics = task.metrics.as_dict()
        metrics.update(task.telemetry())
        if args.trace_dir:
            args.trace_dir.mkdir(parents=True, exist_ok=True)
            np.savez(args.trace_dir / f'trace_{args.seed}_{episode}.npz', **task.trace())
        if args.audit_dir:
            args.audit_dir.mkdir(parents=True, exist_ok=True)
            stages = ['SETTLE'] * 60 + [row['stage'] for row in task.rows]
            np.savez_compressed(args.audit_dir / f'{args.arm}_{args.seed}_{episode}.npz',
                                states=torch.stack(states).cpu().numpy(), joints=robot.joint_names, links=robot.body_names, stages=stages)
        metrics['arm_travel'] = task.controller.travel()
        metrics["episode"] = episode
        metrics.update(offset_xy_m=[offset_x, offset_y], yaw_deg=math.degrees(yaw),
                       friction_scales=friction, mass_kg=body.get_masses().item())
        results.append(metrics)
        print(json.dumps(metrics, sort_keys=True))

    if video:
        video.close()
    successes = sum(result['success'] for result in results)
    inhand_successes = sum(item['success'] and item['pivot_pass'] for item in results)
    payload = {"seed": args.seed, "randomize": args.randomize, "domain_rand": args.domain_rand,
               "episodes": results, "successes": successes, "success_rate": successes / len(results),
               "arm": args.arm, "mode": "inhand", "inhand_successes": inhand_successes,
               "passed": inhand_successes == len(results)}
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if payload['passed'] else 1)


if __name__ == "__main__":
    main()
