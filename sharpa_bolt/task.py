"""Force-regulated gravity pivot with a fixed wrist orientation."""

import os
import xml.etree.ElementTree as xml
from enum import Enum, auto

import numpy as np
from scipy.spatial.transform import Rotation

from .controller import LayeredController
from .assets import ARMS
from .metrics import EpisodeMetrics, bolt_tilt_deg, update_metrics
from .observations import collect_observations


class TaskStage(Enum):
    APPROACH = auto()
    GRASP = auto()
    LIFT = auto()
    REORIENT = auto()
    PLACE = auto()
    RELEASE = auto()
    VERIFY_HOLD = auto()


def smooth(value):
    value = min(max(value, 0.), 1.)
    return value * value * (3 - 2 * value)


def palm_frame(spec):
    joints = {joint.find('child').get('link'): joint for joint in xml.parse(spec.urdf).iter('joint')}
    child = 'right_H5'
    frame = np.eye(4)
    while child != spec.wrist:
        joint = joints[child]
        assert joint.get('type') == 'fixed'
        origin = joint.find('origin')
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
        frame = transform @ frame
        child = joint.find('parent').get('link')
    return frame


class StandupTask:
    durations = (1.1, .85, 1., 1.8, 1.6, 1.7)

    def __init__(self, robot, bolt, contact_sensor, table_top_z, device='cuda:0', arm='g1_ryh5'):
        self.open_loop = False
        self.robot = robot
        self.bolt = bolt
        self.sensor = contact_sensor
        self.controller = LayeredController(robot, device, arm)
        hand = Rotation.from_euler('y', .30) * Rotation.from_matrix([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]) * Rotation.from_euler('y', .28)
        delta = np.linalg.inv(palm_frame(ARMS[arm]))
        self.wrist_offset = hand.apply(delta[:3, 3] - [.062, .021, .128]) + [.013, 0., 0.]
        self.wrist_rotation = hand * Rotation.from_matrix(delta[:3, :3])
        self.table_top_z = table_top_z
        self.tips = robot.find_bodies('right_.*_fingertip')[0]

    def reset(self, samples=None):
        if self.sensor.data.force_matrix_w[0, 0, 0].norm().item() <= .01 or self.bolt.data.root_vel_w.norm().item() > .05:
            raise RuntimeError('Bolt did not settle on the table before approach')
        self.stage = TaskStage.APPROACH
        self.metrics = EpisodeMetrics(table_top_z=self.table_top_z, initial_tilt_deg=bolt_tilt_deg(self.bolt.data.root_state_w[0]).item())
        self.elapsed = 0.
        if samples:
            position, axis = np.mean(samples, axis=0)
            axis /= np.linalg.norm(axis)
        else:
            position, axis = self.bolt_state()
        self.center = position + .043 * axis
        self.yaw = Rotation.from_euler('z', np.arctan2(axis[1], axis[0]))
        self.center -= self.yaw.apply([.009, 0, 0])
        self.twist = -.11
        self.center += self.yaw.apply([0., -.02 * self.twist, 0.])
        self.yaw *= Rotation.from_euler('z', self.twist)
        self.yaw *= Rotation.from_euler('x', -.14)
        self.rows = []
        self.stable = 0
        self.forces = np.zeros(5)
        self.reference = None
        self.wrist_rot = self.trim = self.window = 0.
        self.place_height = .062
        self.lift_height = .15
        self.retreat = .12
        self.touch_height = None
        self.braking = False
        self.pinch = np.array(self.controller.grasp_channels)

    noise = None

    def observed_bolt(self):
        position, axis = self.bolt_state()
        if self.noise is None:
            return position, axis
        position = position + self.noise.normal(0., .0015, 3)
        error = Rotation.from_rotvec(self.noise.normal(0., np.deg2rad(1.), 3))
        return position, error.apply(axis)

    def bolt_state(self):
        pose = self.bolt.data.root_state_w[0, :7].cpu().numpy()
        return pose[:3], Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()[:, 2]

    def command_stage(self):
        time = self.elapsed
        opened = np.array(self.controller.open_channels)
        channels = np.array(self.controller.grasp_channels)
        height = self.lift_height
        if self.stage == TaskStage.APPROACH:
            height = .011 + .098 * (1 - smooth(time / .95))
            channels = opened
        elif self.stage == TaskStage.GRASP:
            closure = smooth(time / .7)
            height = .011 - .003 * closure
            channels = opened + closure * (channels - opened)
        elif self.stage == TaskStage.LIFT:
            height = .008 + (self.lift_height - .008) * smooth(time / .85)
        elif self.stage == TaskStage.REORIENT:
            channels[3] -= .15 * smooth(time / .18)
            tilt = self.metrics.upright_tilt_deg
            self.window = 4. + 1.8 * smooth((25 - tilt) / 17)
            if time > .45 and self.forces[2] == 0:
                self.window = 1.05 + 2.8 * smooth((9 - tilt) / 5)
                if time > 1.15 and tilt < 5 and self.speed > 1.:
                    self.braking = True
                if self.braking:
                    self.window = 4.2
            force = min(self.forces[:2])
            if not self.open_loop:
                error = self.window - force
                delta = np.clip(.0008 * error, -.001, .001) if abs(error) > .15 else 0.
                if force < .65:
                    delta = .003
                elif tilt > 60 and self.speed < .5 and error < -.15:
                    delta -= .0004
                self.trim = np.clip(self.trim + delta, -.035, .035)
            channels[1:3] += self.trim
        elif self.stage == TaskStage.PLACE:
            height = self.lift_height + (self.place_height - self.lift_height) * smooth(time / 1.45)
            if self.touch_height is not None:
                height = self.touch_height
            channels = self.pinch
        else:
            if self.stage == TaskStage.VERIFY_HOLD:
                time = 1.7
            height = self.place_height + self.retreat * smooth((time - .8) / .85)
            channels = self.pinch + (opened - self.pinch) * smooth(time / .7)
        if self.stage.value <= TaskStage.REORIENT.value:
            channels[0] -= .03
            channels[3] += .09 * self.twist
            channels[2] -= .035 * self.twist
        if self.stage == TaskStage.REORIENT:
            self.pinch = channels.copy()
        self.height = height
        self.channels = channels
        wrist = self.center + self.yaw.apply(self.wrist_offset)
        wrist[2] += self.table_top_z + height - self.center[2]
        quat = (self.yaw * self.wrist_rotation).as_quat(scalar_first=True)
        pose = self.robot.data.joint_pos.new_tensor([[*wrist, *quat]])
        self.controller.command(pose, hand_target=channels)
        return pose

    def feedback(self, obs, done, dt):
        self.forces = obs.fingertip_contact_force_w[0].norm(dim=-1).cpu().numpy()
        self.speed = obs.bolt_velocity_w[0, 3:].norm().item()
        wrist = self.robot.data.body_state_w[0, self.controller.ee_body, :7].cpu().numpy().copy()
        rotation = Rotation.from_quat(wrist[3:], scalar_first=True)
        if self.stage == TaskStage.GRASP:
            self.stable = self.stable + 1 if min(self.forces[:3]) > .2 else 0
            done &= self.stable >= 6
            if done:
                self.reference = rotation
                elbow = obs.arm_joint_pos[0, 3].item()
                if elbow > 1.68:
                    self.lift_height = np.clip(.15 - .27 * (elbow - 1.68), .115, .15)
                    self.retreat = .06
        if self.reference is not None:
            self.wrist_rot = np.degrees((rotation * self.reference.inv()).magnitude())
        if self.stage == TaskStage.REORIENT and done:
            self.place_height = np.clip(self.lift_height - self.bolt_state()[0][2] + self.table_top_z - .0005, .045, .08)
        if self.stage == TaskStage.PLACE and obs.bolt_table_contact.item() and self.touch_height is None:
            self.touch_height = self.place_height = self.height
        position, axis = self.bolt_state()
        self.rows.append(dict(stage=self.stage.name, tilt=self.metrics.upright_tilt_deg, wrist=wrist,
                              rotation=self.wrist_rot, force=self.forces, channels=self.channels,
                              target=self.window, bolt=position.copy(), axis=axis, speed=self.speed))
        return done

    def trace(self):
        return {key: np.array([row[key] for row in self.rows]) for key in self.rows[0]}

    def telemetry(self):
        data = self.trace()
        pivot = data['stage'] == 'REORIENT'
        if not pivot.any():
            return dict(reorient_frames=0, open_loop=self.open_loop, pivot_pass=False)
        xyz = data['wrist'][pivot, :3].astype(float)
        forces = data['force'][pivot]
        tilt = data['tilt'][pivot]
        names = ('thumb', 'index', 'middle', 'ring', 'pinky')
        moving = np.isin(data['stage'], ['LIFT', 'REORIENT', 'PLACE'])
        result = dict(open_loop=self.open_loop, reorient_frames=len(xyz),
                    reorient_max_wrist_rot_deg=float(data['rotation'][moving].max()),
                    reorient_wrist_disp_mm=1000*np.linalg.norm(xyz-xyz[0], axis=1).max(),
                    reorient_wrist_peak_acc_mps2=np.linalg.norm(np.diff(xyz, n=2, axis=0), axis=1).max(initial=0)*120**2,
                    reorient_bolt_turn_deg=tilt[0]-tilt[-1], reorient_end_tilt_deg=tilt[-1],
                    reorient_contact_frames=dict(zip(names, (forces > .02).sum(0).tolist())),
                    pivot_force_stats={name: dict(min=float(values.min()), mean=float(values.mean()), max=float(values.max()))
                                       for name, values in zip(names[:3], forces.T)})
        result['pivot_pass'] = bool(len(xyz) == round(120*self.durations[3]) and
                                    result['reorient_max_wrist_rot_deg'] < 3 and
                                    result['reorient_wrist_disp_mm'] < 2 and
                                    result['reorient_wrist_peak_acc_mps2'] < 1 and
                                    result['reorient_bolt_turn_deg'] > 85 and
                                    np.all(forces[:, :2] > .02) and np.all(forces[-60:, 2:] == 0))
        return result

    def step(self, simulation, scene, dt):
        target = self.command_stage()
        scene.write_data_to_sim()
        simulation.step(render=simulation.has_gui())
        scene.update(dt)
        obs = collect_observations(self.robot, self.bolt, self.sensor, self.tips, self.controller.arm_joint_ids, self.controller.hand_joint_ids)
        self.controller.observe(obs.arm_joint_pos)
        released = self.stage == TaskStage.VERIFY_HOLD and (obs.hand_joint_pos - self.controller.hand_open).abs().max().item() < .04
        update_metrics(self.metrics, obs, released, dt)
        self.elapsed += dt
        done = self.stage != TaskStage.VERIFY_HOLD and self.elapsed + 1e-8 >= self.durations[self.stage.value-1]
        done = self.feedback(obs, done, dt)
        if done or (os.getenv('SHARPA_DEBUG') and round(self.elapsed/dt) % 12 == 0):
            error = self.robot.data.body_state_w[0, self.controller.ee_body, :3] - target[0, :3]
            forces = self.sensor.data.force_matrix_w[0, 0].norm(dim=-1)
            print(self.stage.name, round(self.elapsed, 2), 'bolt', np.round(self.bolt_state()[0]*1000, 2),
                  'tilt', round(self.metrics.upright_tilt_deg, 2), 'err', np.round(error.cpu().numpy()*1000, 2),
                  'N', np.round(forces.cpu().numpy(), 2), 'tips', np.round(obs.fingertip_pose_w[0,:,:3].cpu().numpy()*1000, 1).flatten(), flush=True)
        if done:
            self.elapsed = 0.
            self.stage = TaskStage(self.stage.value+1)
