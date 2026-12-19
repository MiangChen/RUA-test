"""State extraction for the physical stand-up task."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class TaskObservations:
    arm_joint_pos: torch.Tensor
    arm_joint_vel: torch.Tensor
    hand_joint_pos: torch.Tensor
    hand_joint_vel: torch.Tensor
    bolt_pose_w: torch.Tensor
    bolt_com_w: torch.Tensor
    bolt_velocity_w: torch.Tensor
    fingertip_pose_w: torch.Tensor
    bolt_table_contact: torch.Tensor
    bolt_fingertip_contact: torch.Tensor
    fingertip_contact_force_w: torch.Tensor


def collect_observations(robot, bolt, contact_sensor, fingertip_ids, arm_ids, hand_ids) -> TaskObservations:
    fingertip_state = robot.data.body_state_w[:, fingertip_ids]
    forces = contact_sensor.data.force_matrix_w[:, 0].norm(dim=-1)
    table_contact = forces[:, 0] > .01
    fingertip_contact = forces[:, 1:].reshape(-1, 5, 2).amax(dim=-1) > .02
    return TaskObservations(
        arm_joint_pos=robot.data.joint_pos[:, arm_ids].clone(),
        arm_joint_vel=robot.data.joint_vel[:, arm_ids].clone(),
        hand_joint_pos=robot.data.joint_pos[:, hand_ids].clone(),
        hand_joint_vel=robot.data.joint_vel[:, hand_ids].clone(),
        bolt_pose_w=bolt.data.root_state_w[:, :7].clone(),
        bolt_com_w=bolt.data.root_com_pos_w.clone(),
        bolt_velocity_w=bolt.data.root_state_w[:, 7:13].clone(),
        fingertip_pose_w=fingertip_state[:, :, :7].clone(),
        bolt_table_contact=table_contact,
        bolt_fingertip_contact=fingertip_contact,
        fingertip_contact_force_w=contact_sensor.data.force_matrix_w[:, 0, 1:].reshape(-1, 5, 2, 3).sum(2),
    )
