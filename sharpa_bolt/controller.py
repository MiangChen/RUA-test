"""Pose IK and named RY-H5 joint commands, in radians."""

import torch
from .assets import ARMS
from .ryh5 import ry_h5_6ch_to_15j


class LayeredController:
    def __init__(self, robot, device, arm='g1_ryh5'):
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

        self.robot = robot
        self.spec = ARMS[arm]
        self.arm_joint_ids, self.hand_joint_ids, self.hold_joint_ids = self.spec.indices(robot)
        self.ee_body = robot.find_bodies(self.spec.wrist)[0][0]
        self.ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type='pose', use_relative_mode=False, ik_method='dls'),
            num_envs=1, device=device,
        )
        self.open_channels = (.635, .09, .42, .45, .89, .94)
        self.grasp_channels = (.635, .145, .481, .512, .89, .94)
        self.hand_open = robot.data.joint_pos.new_tensor(ry_h5_6ch_to_15j(self.open_channels))[None]
        self.ready = robot.data.default_joint_pos.clone()
        self.ready[:, self.arm_joint_ids] = self.ready.new_tensor(self.spec.ready)
        self.ready[:, self.hand_joint_ids] = self.hand_open
        if self.hold_joint_ids:
            self.ready[:, self.hold_joint_ids] = self.ready.new_tensor([angle for _, angle in self.spec.hold])

    def reset(self):
        self.ik.reset()
        self.robot.write_joint_state_to_sim(self.ready, torch.zeros_like(self.ready))
        self.robot.set_joint_position_target(self.ready)
        self.minimum = self.ready[:, self.arm_joint_ids].clone()
        self.maximum = self.minimum.clone()

    def observe(self, positions):
        self.minimum = torch.minimum(self.minimum, positions)
        self.maximum = torch.maximum(self.maximum, positions)

    def travel(self):
        limits = self.robot.data.joint_pos_limits[:, self.arm_joint_ids]
        margin = torch.minimum(self.minimum - limits[..., 0], limits[..., 1] - self.maximum)
        if not torch.all(margin > 0):
            raise RuntimeError(f'Arm exceeded hard limits: {margin}')
        return dict(names=self.spec.joints, min_rad=self.minimum[0].tolist(), max_rad=self.maximum[0].tolist(),
                    margin_rad=margin[0].tolist())

    def command(self, pose, *, hand_target):
        current = self.robot.data.body_state_w[:, self.ee_body, :7]
        jacobian = self.robot.root_physx_view.get_jacobians()[:, self.ee_body - 1, :, self.arm_joint_ids]
        self.ik.set_command(pose)
        arm = self.ik.compute(current[:, :3], current[:, 3:], jacobian, self.robot.data.joint_pos[:, self.arm_joint_ids])
        hand = self.ready.new_tensor(ry_h5_6ch_to_15j(hand_target))
        targets = self.ready.clone()
        targets[:, self.arm_joint_ids] = arm
        targets[:, self.hand_joint_ids] = hand
        self.robot.set_joint_position_target(targets)
        self.robot.set_joint_effort_target(self.robot.root_physx_view.get_gravity_compensation_forces())
