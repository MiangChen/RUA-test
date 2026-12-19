"""Fit POE and symmetric arm models on held-out RRD time blocks."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def rot(vectors):
    return Rotation.from_rotvec(vectors).as_matrix()


def logrot(matrices):
    return Rotation.from_matrix(matrices).as_rotvec()


def chain(angles, axes):
    parts = rot((angles[:, :, None]*axes).reshape(-1, 3)).reshape(-1, 7, 3, 3)
    prefix = [np.broadcast_to(np.eye(3), parts[:, 0].shape)]
    for part in parts.transpose(1, 0, 2, 3):
        prefix.append(prefix[-1] @ part)
    return prefix


def fit_axes(angles, target, train):
    relative = target[:, :3, :3] @ target[0, :3, :3].T
    delta = angles-angles[0]
    seed = np.linalg.lstsq(delta[train], logrot(relative[train]), rcond=None)[0]
    seed /= np.linalg.norm(seed, axis=1)[:, None]
    basis = np.eye(3)[np.argmin(abs(seed), axis=1)]
    tangent = np.cross(seed, basis)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    plane = np.stack([tangent, np.cross(seed, tangent)], axis=2)

    def directions(params):
        return (rot((plane @ params.reshape(7, 2, 1)).squeeze(-1)) @ seed[:, :, None]).squeeze(-1)

    def residual(params):
        return (chain(delta[train], directions(params))[-1]-relative[train]).ravel()

    solution = least_squares(residual, np.zeros(14), gtol=1e-13, ftol=1e-13)
    axes = directions(solution.x)
    prefix = chain(delta, axes)
    design = np.concatenate([before-after for before, after in zip(prefix, prefix[1:])], axis=2)
    offset = prefix[-1] @ target[0, :3, 3]
    points, _, rank, singular = np.linalg.lstsq(design[train].reshape(-1, 21),
        (target[train, :3, 3]-offset[train]).ravel(), rcond=1e-10)
    prediction = target.copy()
    prediction[:, :3, :3] = prefix[-1] @ target[0, :3, :3]
    prediction[:, :3, 3] = offset + design @ points
    points = points.reshape(7, 3)
    centers = []
    gaps = []
    for index in range(6):
        pair = axes[index:index+2]
        distances = np.linalg.lstsq(np.stack([pair[0], -pair[1]], axis=1),
                                     points[index+1]-points[index], rcond=None)[0]
        closest = points[index:index+2]+distances[:, None]*pair
        centers.append(closest.mean(0))
        gaps.append(float(np.linalg.norm(closest[1]-closest[0])))
    geometry = dict(q_ref=angles[0], tcp_ref=target[0], axes=axes, nearest_origin_points=points,
                    adjacent_angle_deg=np.rad2deg(np.arccos((axes[1:]*axes[:-1]).sum(1))),
                    adjacent_gap=gaps, closest_midpoints=np.array(centers),
                    midpoint_distances=np.linalg.norm(np.diff(centers, axis=0), axis=1),
                    rank=int(rank), condition=float(singular[0]/singular[rank-1]))
    return prediction, geometry


def symmetric(angles, side, geometry):
    sign = 1 if side == 'left' else -1
    centers = np.array(geometry['closest_midpoints']).reshape(3, 2, 3).mean(1)
    shoulder = centers[0].round(5)
    shoulder[1] = sign*abs(shoulder[1])
    upper, lower = np.linalg.norm(np.diff(centers, axis=0), axis=1).round(4)
    tool = round(float(np.linalg.norm(geometry['tcp_ref'][:3, 3]-centers[2])), 4)
    zero = chain(-geometry['q_ref'][None, :], geometry['axes'])[-1][0] @ geometry['tcp_ref'][:3, :3]
    tilt = round(float(np.arctan2(zero[2, 0], zero[0, 0])), 5)
    lateral = np.array([0, sign, 0])
    forward = np.array([np.cos(tilt), 0, np.sin(tilt)])
    axes = np.array([lateral, np.cross(forward, [0,1,0]), lateral, forward, lateral, -forward, lateral])
    elbow = shoulder+upper*lateral
    wrist = elbow+lower*lateral
    points = np.array([shoulder]*3+[elbow]*2+[wrist]*2)
    home = np.eye(4)
    home[:3, :3] = np.column_stack([forward, np.cross(lateral, forward), lateral])
    home[:3, 3] = wrist+tool*lateral
    prefix = chain(angles, axes)
    prediction = np.tile(home, (len(angles), 1, 1))
    prediction[:, :3, :3] = prefix[-1] @ home[:3, :3]
    prediction[:, :3, 3] = prefix[-1] @ home[:3, 3] + sum(
        (before-after) @ point for before, after, point in zip(prefix, prefix[1:], points))
    return prediction, dict(axes_at_zero=axes, points_at_zero=points, tcp_at_zero=home,
                            lengths_m=[upper,lower,tool], tilt_rad=tilt, shoulder=shoulder)


def errors(prediction, target):
    distance = np.linalg.norm(prediction[:, :3, 3]-target[:, :3, 3], axis=1)*1000
    angle = np.linalg.norm(logrot(prediction[:, :3, :3] @ target[:, :3, :3].transpose(0, 2, 1)), axis=1)
    return np.column_stack([distance, np.rad2deg(angle)])


def rms(values):
    return np.sqrt(np.mean(values**2, axis=0))


def analyze(out):
    summary = json.loads((out/'rrd_summary.json').read_text())
    data = np.load(out/'streams.npz')
    summary['fits'] = {}
    figure, plots = plt.subplots(3, 2, figsize=(14, 9), layout='constrained')
    for column, side in [(1, 'right'), (0, 'left')]:
        paths = [f'/hal/arm_joint_state/position/{side}_arm_joint{number}' for number in range(1, 8)]
        tcp = f'/mink_fk/{side}_tcp_pose'
        times = data[tcp+'/timestamp']
        joint_times = data[paths[0]+'/timestamp']
        assert all(np.array_equal(joint_times, data[path+'/timestamp']) for path in paths)
        angles = np.column_stack([data[path+'/Scalar'] for path in paths])
        target = data[tcp+'/matrix']
        seconds = (times-times[0])/1e9
        test = (seconds.astype(int) % 5 == 3)
        train = np.flatnonzero(~test)[::6]
        results = dict(test_count=int(test.sum()), train_count=len(train),
                       q_minus_fk_ms_percentiles_0_50_100=np.percentile((joint_times-times)/1e6, [0,50,100]))
        summary['fits'][side] = results
        for label, model in [('POE', fit_axes), ('symmetric', None)]:
            if model is None:
                prediction, params = symmetric(angles, side, summary['fits']['right']['POE']['parameters'])
            else:
                prediction, params = model(angles, target, train)
            error = errors(prediction, target)
            results[label] = dict(parameters=params, train_rmse_mm_deg=rms(error[train]),
                                  test_rmse_mm_deg=rms(error[test]), all_rmse_mm_deg=rms(error),
                                  lag_minus1_plus1_rmse=[rms(errors(prediction[1:], target[:-1])),
                                                       rms(errors(prediction[:-1], target[1:]))])
            plots[2,column].semilogy(seconds, np.maximum(error[:,0], 1e-6), label=label, lw=.8)
        plots[0,column].set_title(side.title()+' arm  /  HAL')
        plots[0,column].plot((joint_times-times[0])/1e9, np.rad2deg(angles), label=[f'J{num}' for num in range(1,8)])
        plots[1,column].plot(seconds, target[:, :3, 3], label=['X','Y','Z'])
        for panel, label in zip(plots[:,column], ['Joint angle (deg)', 'Mink TCP (m)', 'Position error (mm)']):
            panel.set_ylabel(label)
            panel.grid(alpha=.2)
            panel.legend(ncol=4, fontsize=8, loc='best')
        plots[2,column].set_xlabel('Time since first FK sample (s)')
    summary['identification'] = dict(arm_model=None, hand_model=None, hardware_limits=None,
        arm_channels_per_side=7, hand_channels_per_side=6, hand_namespace='ry_hand',
        mount_world=None, flange_to_hand=None, geometry_source='right POE training, rounded and mirrored',
        assumptions='arm radians, TCP metres, shared Mink frame, fixed waist; FK consistency only',
        sample_pairing='independent timestamp sort, equal ordinal; hold out floor(FK elapsed seconds)%5==3',
        missing=['link TF', 'URDF', 'mesh', 'depth', 'right arm velocity', 'arm joint torque', 'left hand targets'])
    figure.savefig(out/'kinematics_overview.png', dpi=155)
    plt.close(figure)
    (out/'rrd_summary.json').write_text(json.dumps(summary, indent=2, default=lambda value:value.tolist(), allow_nan=False))


if __name__ == '__main__':
    analyze(ROOT/'results/rrd_analysis')
