"""Strict, state-derived success metrics for bolt stand-up."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .assets import BOLT_SPEC
from .observations import TaskObservations


@dataclass
class EpisodeMetrics:
    table_top_z: float = 0.0
    initial_tilt_deg: float = 0.0
    lifted_off_table: bool = False
    max_lift_height_m: float = 0.0
    recontacted_table: bool = False
    upright_tilt_deg: float = 180.0
    upright_hold_sec: float = 0.0
    no_severe_penetration: bool = True
    fingertip_contact_seen: bool = False
    arm_retracted: bool = False
    min_fingertip_distance_m: float = 0.0

    @property
    def success(self) -> bool:
        return all((
            self.lifted_off_table,
            self.max_lift_height_m > 0.05,
            self.recontacted_table,
            self.upright_tilt_deg < 5.0,
            self.upright_hold_sec >= 0.6,
            self.initial_tilt_deg > 70.0,
            self.fingertip_contact_seen,
            self.arm_retracted,
            self.no_severe_penetration,
        ))

    def as_dict(self) -> dict:
        return {
            "lifted_off_table": self.lifted_off_table,
            "initial_tilt_deg": self.initial_tilt_deg,
            "arm_retracted": self.arm_retracted,
            "min_fingertip_distance_m": self.min_fingertip_distance_m,
            "max_lift_height_m": self.max_lift_height_m,
            "recontacted_table": self.recontacted_table,
            "upright_tilt_deg": self.upright_tilt_deg,
            "upright_hold_sec": self.upright_hold_sec,
            "no_severe_penetration": self.no_severe_penetration,
            "fingertip_contact_seen": self.fingertip_contact_seen,
            "success": self.success,
        }


def bolt_tilt_deg(pose_w: torch.Tensor) -> torch.Tensor:
    quat = pose_w[..., 3:7]
    w, x, y, z = quat.unbind(-1)
    return torch.rad2deg(torch.acos(torch.clamp(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)))


def bolt_clearance(pose, table_top_z):
    """Project both end discs and all hex vertices onto world vertical."""
    scalar, roll, pitch, yaw = pose[3:7].tolist()
    local_x = 2 * (roll * yaw - scalar * pitch)
    local_y = 2 * (pitch * yaw + scalar * roll)
    local_z = 1 - 2 * (roll**2 + pitch**2)
    radial = math.hypot(local_x, local_y)
    head = min(0., BOLT_SPEC.head_height * local_z) - max(
        abs(local_x) * BOLT_SPEC.head_radius,
        abs(local_x) * BOLT_SPEC.head_radius / 2 + abs(local_y) * BOLT_SPEC.head_across_flats / 2,
    )
    shaft = min(BOLT_SPEC.head_height * local_z, BOLT_SPEC.total_height * local_z) - radial * BOLT_SPEC.shaft_radius
    return pose[2].item() - table_top_z + min(head, shaft)


def update_metrics(metrics: EpisodeMetrics, obs: TaskObservations, fingers_released: bool, dt: float) -> EpisodeMetrics:
    height = bolt_clearance(obs.bolt_pose_w[0], metrics.table_top_z)
    table_contact = bool(obs.bolt_table_contact.item())
    touching = bool(obs.bolt_fingertip_contact.any().item())
    metrics.fingertip_contact_seen |= touching
    if touching and not table_contact:
        metrics.max_lift_height_m = max(metrics.max_lift_height_m, height)
        metrics.lifted_off_table |= height > .05
    metrics.upright_tilt_deg = float(bolt_tilt_deg(obs.bolt_pose_w[0]).item())
    standing = table_contact and abs(height) < .002 and metrics.upright_tilt_deg < 5.
    metrics.recontacted_table |= metrics.lifted_off_table and standing
    metrics.min_fingertip_distance_m = (obs.fingertip_pose_w[0, :, :3] - obs.bolt_com_w[0]).norm(dim=-1).min().item()
    metrics.arm_retracted = metrics.min_fingertip_distance_m > .05 and not touching
    if fingers_released and metrics.arm_retracted and standing:
        metrics.upright_hold_sec += dt
    else:
        metrics.upright_hold_sec = 0.0
    fingertips_above_table = bool(obs.fingertip_pose_w[..., 2].min().item() >= metrics.table_top_z - 0.008)
    metrics.no_severe_penetration &= (
        -.008 <= height < .5 and fingertips_above_table and torch.isfinite(obs.bolt_pose_w).all().item()
        and obs.bolt_velocity_w[0, :3].norm().item() < 2.
    )
    return metrics
