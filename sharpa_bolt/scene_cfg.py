"""Isaac Lab configuration objects for the G1 scene."""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from .assets import ARMS, BOLT_URDF

G1 = ARMS['g1_ryh5']

@configclass
class G1BoltSceneCfg(InteractiveSceneCfg):
    """G1 with RY-H5 hands, table, and task-logic bolt."""

    num_envs: int = 1
    env_spacing: float = 2.5

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(G1.urdf),
            fix_base=True,
            merge_fixed_joints=False,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=None, damping=None
                )
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=G1.base,
            rot=(math.cos(G1.yaw/2), 0., 0., math.sin(G1.yaw/2)),
            joint_pos={**dict(zip(G1.joints, G1.ready)), **dict(G1.hold), 'right_.*': 0.},
            joint_vel={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(G1.joints), stiffness=3500., damping=140., effort_limit_sim=100.),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=['right_.*'], stiffness=8., damping=.15, effort_limit_sim=5., velocity_limit_sim=6.),
            "hold": ImplicitActuatorCfg(
                joint_names_expr=list(dict(G1.hold)), stiffness=6000., damping=180., effort_limit_sim=100.),
        },
    )

    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.9, 0.7, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.65),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.18, 0.10)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.02)),
    )

    bolt = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bolt",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(BOLT_URDF),
            fix_base=False,
            merge_fixed_joints=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
            activate_contact_sensors=True,
        ),
        # The URDF link origin is the centre of the flat head's bottom face.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.001)),
    )

    bolt_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Bolt/bolt",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"] + [
            '{ENV_REGEX_NS}/Robot/right_' + f'{letter}link{digit}{segment}'
            for digit, letter in enumerate('mszwx', 1) for segment in (3, 4)]
    )
