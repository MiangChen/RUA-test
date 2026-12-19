"""Headless G1 scene and closed-loop stability verification."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_LIBS = REPO_ROOT / "runtime_libs"
if RUNTIME_LIBS.exists():
    os.environ["LD_LIBRARY_PATH"] = f"{RUNTIME_LIBS}:{os.environ.get('LD_LIBRARY_PATH', '')}"

from isaaclab.app import AppLauncher

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _assert_finite(name: str, tensor) -> None:
    import torch

    if not torch.isfinite(tensor).all():
        raise AssertionError(f"{name} contains non-finite values")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=('g1_ryh5',), default='g1_ryh5')
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--ik-seconds", type=float, default=1.0)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app_launcher = AppLauncher(args)
    app = app_launcher.app

    import torch
    import omni.kit.app
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationCfg, SimulationContext

    from sharpa_bolt.assets import flat_bolt_pose
    from sharpa_bolt.scene_cfg import G1BoltSceneCfg
    from sharpa_bolt.assets import ARMS
    from sharpa_bolt.ryh5 import ry_h5_6ch_to_15j

    extension_manager = omni.kit.app.get_app().get_extension_manager()
    extension_manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf-2.4.31", True)

    physics_dt = 1.0 / 120.0
    simulation = SimulationContext(SimulationCfg(dt=physics_dt, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/Ground", ground_cfg)
    light_cfg = sim_utils.DomeLightCfg(intensity=1800.0)
    light_cfg.func("/World/Light", light_cfg)
    scene = InteractiveScene(G1BoltSceneCfg())
    simulation.reset()

    robot: Articulation = scene["robot"]
    bolt: RigidObject = scene["bolt"]
    table: RigidObject = scene["table"]
    robot.update(physics_dt)
    bolt.update(physics_dt)
    table.update(physics_dt)

    assert robot.num_joints == 44
    arm_ids, hand_ids, hold_ids = ARMS[args.arm].indices(robot)
    body_ids, body_names = robot.find_bodies(ARMS[args.arm].wrist)
    if not body_ids:
        raise AssertionError(f"arm end link was not found in {robot.body_names}")
    ee_body = body_ids[0]
    fingertip_ids, fingertip_names = robot.find_bodies('right_.*_fingertip')
    if len(fingertip_ids) != 5:
        raise AssertionError(f"expected 5 fingertip bodies, got {fingertip_names}")
    _assert_finite("robot joint positions", robot.data.joint_pos)
    _assert_finite("robot joint velocities", robot.data.joint_vel)
    print(f"[PASS] scene loaded, robot joints={robot.num_joints}, ee={body_names[0]}, fingertips={fingertip_names}")

    ik = DifferentialIKController(
        DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        num_envs=1,
        device="cuda:0",
    )
    ee_pose = torch.cat((robot.data.body_state_w[:, ee_body, :3], robot.data.body_state_w[:, ee_body, 3:7]), dim=-1)
    target = ee_pose.clone()
    target[:, 2] += 0.03
    ik.reset()
    ik.set_command(target)
    previous_error = float(torch.linalg.vector_norm(target[:, :3] - ee_pose[:, :3]).item())
    max_error = previous_error
    ik_steps = max(1, int(args.ik_seconds / physics_dt))
    for step in range(ik_steps):
        robot.update(physics_dt)
        ee_pose = torch.cat((robot.data.body_state_w[:, ee_body, :3], robot.data.body_state_w[:, ee_body, 3:7]), dim=-1)
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_body - 1, :, arm_ids]
        joint_target = ik.compute(ee_pose[:, :3], ee_pose[:, 3:7], jacobian, robot.data.joint_pos[:, arm_ids])
        arm_target = robot.data.joint_pos.clone()
        arm_target[:, arm_ids] = joint_target
        arm_target[:, hold_ids] = robot.data.default_joint_pos[:, hold_ids]
        robot.set_joint_effort_target(robot.root_physx_view.get_gravity_compensation_forces())
        robot.set_joint_position_target(arm_target)
        scene.write_data_to_sim()
        simulation.step()
        robot.update(physics_dt)
        current_error = float(torch.linalg.vector_norm(target[:, :3] - ee_pose[:, :3]).item())
        max_error = max(max_error, current_error)
        if not math.isfinite(current_error) or current_error > 0.75:
            raise AssertionError(f"IK diverged at step {step}, error={current_error:.4f} m")
    if max_error > max(previous_error * 1.5, 0.2):
        raise AssertionError(f"IK tracking was not stable, initial={previous_error:.4f}, max={max_error:.4f}")
    print(f"[PASS] differential IK closed loop stable, initial_error={previous_error:.4f}m, max_error={max_error:.4f}m")

    arm_target = robot.data.joint_pos.clone()
    max_joint_speed = 0.0
    hand_steps = max(1, int(1.0 / physics_dt))
    for target in (.08, .62, .08):
        start = arm_target[:, hand_ids].clone()
        initial = .62 if start[0, 0] > .5 else .08
        for step in range(hand_steps):
            value = initial + (target-initial)*(step+1)/hand_steps
            arm_target[:, hand_ids] = start.new_tensor(ry_h5_6ch_to_15j([value]*6))
            robot.set_joint_position_target(arm_target)
            scene.write_data_to_sim()
            simulation.step()
            robot.update(physics_dt)
            _assert_finite("hand joint positions", robot.data.joint_pos)
            max_joint_speed = max(max_joint_speed, float(torch.abs(robot.data.joint_vel[:, hand_ids]).max().item()))
    if max_joint_speed > 25.0:
        raise AssertionError(f"hand motion became unstable, max joint speed={max_joint_speed:.3f} rad/s")
    print(f"[PASS] hand open-close-open motion stable, max_hand_speed={max_joint_speed:.3f}rad/s")

    settle_steps = max(1, int(args.settle_seconds / physics_dt))
    flat_pose = bolt.data.root_state_w.new_tensor([flat_bolt_pose(.10, 0., 0.)])
    bolt.write_root_pose_to_sim(flat_pose)
    bolt.write_root_velocity_to_sim(torch.zeros_like(bolt.data.root_vel_w))
    scene.write_data_to_sim()
    flat_positions = []
    for _ in range(settle_steps):
        simulation.step()
        bolt.update(physics_dt)
        flat_positions.append(bolt.data.root_pos_w[0].clone())
        _assert_finite("flat bolt pose", bolt.data.root_state_w)
    flat_positions = torch.stack(flat_positions)
    flat_z = float(flat_positions[-1, 2].item())
    flat_xy_drift = float(torch.linalg.vector_norm(flat_positions[-1, :2] - flat_positions[0, :2]).item())
    if flat_z < 0.005 or flat_xy_drift > 0.03:
        raise AssertionError(f"flat bolt unstable, final_z={flat_z:.4f}, xy_drift={flat_xy_drift:.4f}")
    print(f"[PASS] flat bolt stable for {args.settle_seconds:.1f}s, final_z={flat_z:.4f}m, xy_drift={flat_xy_drift:.4f}m")

    upright_pose = torch.tensor([[0.0, 0.0, 0.001, 1.0, 0.0, 0.0, 0.0]], device="cuda:0")
    bolt.write_root_pose_to_sim(upright_pose)
    bolt.write_root_velocity_to_sim(torch.zeros_like(bolt.data.root_vel_w))
    scene.write_data_to_sim()
    upright_positions = []
    for _ in range(settle_steps):
        simulation.step()
        bolt.update(physics_dt)
        upright_positions.append(bolt.data.root_pos_w[0].clone())
        _assert_finite("bolt pose", bolt.data.root_state_w)
    upright_positions = torch.stack(upright_positions)
    upright_z = float(upright_positions[-1, 2].item())
    upright_xy_drift = float(torch.linalg.vector_norm(upright_positions[-1, :2] - upright_positions[0, :2]).item())
    if upright_z < -0.001 or upright_xy_drift > 0.02:
        raise AssertionError(f"upright bolt unstable, final_z={upright_z:.4f}, xy_drift={upright_xy_drift:.4f}")
    print(f"[PASS] upright bolt stable for {args.settle_seconds:.1f}s, final_z={upright_z:.4f}m, xy_drift={upright_xy_drift:.4f}m")

    print("G1 scene verification OK")
    del app
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
