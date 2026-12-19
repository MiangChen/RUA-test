"""Independent batched URDF replay and OpenCV silhouette projection."""
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as xml

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'sharpa_bolt/assets/g1_ryh5'
MAC = ROOT / 'assets_external/mac_a2d_h5/model'
RRD = ROOT / 'results/rrd_analysis'
OUT = ROOT / 'results/g1_ryh5_alignment'
sys.path.insert(0, str(ROOT))
from sharpa_bolt.ryh5 import JOINTS, ry_h5_6ch_to_15j


def vector(node, key):
    return np.fromstring(node.get(key, '0 0 0'), sep=' ')


def origin(node):
    result = np.eye(4)
    pose = node.find('origin')
    if pose is not None:
        result[:3, :3] = Rotation.from_euler('xyz', vector(pose, 'rpy')).as_matrix()
        result[:3, 3] = vector(pose, 'xyz')
    return result


def fk(robot, angles, count):
    frames = {'base_link': np.tile(np.eye(4), (count, 1, 1))}
    pending = robot.findall('joint')
    while pending:
        before = len(pending)
        for joint in pending.copy():
            parent = joint.find('parent').get('link')
            if parent not in frames:
                continue
            frame = frames[parent] @ origin(joint)
            if joint.get('type') != 'fixed':
                axis = vector(joint.find('axis'), 'xyz')
                delta = np.asarray(angles[joint.get('name')]).reshape(-1, 1) * axis / np.linalg.norm(axis)
                if joint.get('type') == 'prismatic':
                    frame[:, :3, 3] += (frame[:, :3, :3] @ delta[..., None]).squeeze(-1)
                else:
                    frame[:, :3, :3] = frame[:, :3, :3] @ Rotation.from_rotvec(delta).as_matrix()
            frames[joint.find('child').get('link')] = frame
            pending.remove(joint)
        assert len(pending) < before
    return frames


def errors(actual, target):
    delta = np.linalg.inv(target) @ actual
    angle = Rotation.from_matrix(delta[:, :3, :3]).magnitude()
    return dict(rmse_mm=1000*np.sqrt(np.mean(np.sum(delta[:, :3, 3]**2, axis=1))),
                rmse_deg=np.rad2deg(np.sqrt(np.mean(angle**2))))


def overlay(robot, frames, camera, sample, path):
    image = cv2.imread(str(path))
    assert list(image.shape[1::-1]) == camera['resolution']
    view = np.linalg.inv(frames[camera['camera'] + '_optical'][sample])
    for link in robot.findall('link'):
        name = link.get('name')
        if name.startswith('arm_') and name.endswith(('link5', 'link6', 'end_link')):
            color = (255, 160, 0)
        elif name.endswith('_H5'):
            color = (0, 255, 255)
        elif name.startswith(('right_', 'left_')) and 'link' in name:
            color = (70, 255, 70) if name.endswith(('3', '4')) else (200, 80, 240)
        else:
            continue
        mask = np.zeros(image.shape[:2], np.uint8)
        for visual in link.findall('visual'):
            mesh = trimesh.load_mesh(MODEL / visual.find('geometry/mesh').get('filename'), process=False)
            mesh.apply_transform(view @ frames[name][sample] @ origin(visual))
            points = mesh.vertices @ np.array(camera['K']).T
            triangles = points[mesh.faces]
            triangles = triangles[triangles[:, :, 2].min(axis=1) > .003]
            pixels = np.rint(triangles[:, :, :2] / triangles[:, :, 2:]).astype(np.int32)
            for polygon in pixels:
                cv2.fillConvexPoly(mask, polygon, 255)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(image, contours, -1, color, 1, cv2.LINE_AA)
    assert cv2.imwrite(str(OUT / path.name), image)


def shell_errors(robot, angles, times, key, camera, evidence):
    rows = evidence[key + '_shell']
    side = 'right' if key == 'head' else key
    link = side + '_H5'
    mesh = trimesh.load_mesh(MODEL / 'meshes' / (link + '.stl'))
    indices = np.unique(rows[:, 0]).astype(int)
    samples = evidence[key][indices] + camera['robot_time_minus_image_time_s']
    frames = fk(robot, {name: np.interp(samples, times, values) for name, values in angles.items()}, len(indices))
    transforms = np.linalg.inv(frames[camera['camera'] + '_optical']) @ frames[link]
    residual = []
    for index, pose in zip(indices, transforms):
        points = (mesh.vertices @ pose[:3, :3].T + pose[:3, 3]) @ np.asarray(camera['K']).T
        pixels = points[:, :2] / points[:, 2:]
        if key != 'head':
            pixels = pixels[:, ::-1]
        edges = mesh.edges_unique
        edges = edges[np.all(points[edges, 2] > .001, axis=1)]
        first, second = pixels[edges].transpose(1, 0, 2)
        for _, scan, observed in rows[rows[:, 0] == index]:
            line = int(scan) + .5
            crosses = (first[:, 0] < line) != (second[:, 0] < line)
            start = first[crosses]
            delta = second[crosses] - start
            edge = np.min(start[:, 1] + (line-start[:, 0])*delta[:, 1]/delta[:, 0])
            residual.append(abs(np.ceil(edge-.5)-.5-observed))
    return dict(n=len(residual), mean=np.mean(residual), p95=np.percentile(residual, 95), max=max(residual))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    robot = xml.parse(MODEL / 'g1_ryh5.urdf')
    streams = np.load(RRD / 'streams.npz')
    replay = np.load(MAC / 'urdf_motion.npz')
    count = len(replay['time'])
    assert count == 6737
    angles = dict(zip(replay['names'], replay['qpos'].T))
    for side, code in [('right', 6), ('left', 2)]:
        for index in range(1, 8):
            angles[f'idx{code}{index}_arm_{side[0]}_joint{index}'] = streams[f'/hal/arm_joint_state/position/{side}_arm_joint{index}/Scalar']
    frames = fk(robot, angles, count)
    reference = fk(xml.parse(MAC / 'A2D_H5.urdf'), angles, count)
    report = dict(samples=count, mac_reference_only=json.loads((MAC / 'metrics.json').read_text()))
    evidence = np.load(MAC / 'evidence.npz')
    feedback = np.load(MAC / 'feedback.npz')
    for side in ('right', 'left'):
        signals = np.stack([np.interp(replay['time'], *feedback[side + '_' + name].T) for name in
                            ('thumb_rotation', 'thumb_bend', 'index', 'middle', 'ring', 'pinky')], axis=1)
        expected = np.stack([angles[side + '_' + name] for name in JOINTS], axis=1)
        report[side + '_mapping_max_rad'] = np.max(abs(ry_h5_6ch_to_15j(signals)-expected))
        assert report[side + '_mapping_max_rad'] < 1e-9
        tcp, palm = side + '_tcp', side + '_palm'
        target = streams[f'/mink_fk/{side}_tcp_pose/matrix']
        report[tcp] = errors(frames[tcp], target)
        report[palm] = errors(frames[palm], target @ np.linalg.inv(reference[tcp]) @ reference[palm])
    cameras = json.loads((MODEL / 'cameras.json').read_text())
    for key, photo in [('head', 'head_color_0613'), ('right', 'hand_right_color_0612'), ('left', 'hand_left_color_0000')]:
        camera = cameras[key]
        optical = camera['camera'] + '_optical'
        view = np.linalg.inv(frames[optical]) @ frames[camera['parent']]
        np.testing.assert_allclose(view[:, :3] - np.c_[camera['R_parent_to_opencv'], camera['t_parent_to_opencv_m']], 0, atol=1e-9)
        path = next((RRD / 'frames').glob(photo + '_*.png'))
        time = (int(path.stem.split('_')[-1]) - int(streams['/hal/arm_joint_state/position/right_arm_joint1/timestamp'][0])) / 1e9
        sample = int(np.argmin(abs(replay['time'] - time - camera['robot_time_minus_image_time_s'])))
        report[key] = dict(image=path.name, sample=sample, vs_mac_camera=errors(frames[optical], reference[optical]),
                           shell_px=shell_errors(robot, angles, replay['time'], key, camera, evidence))
        overlay(robot, frames, camera, sample, path)
    (OUT / 'alignment_check.json').write_text(json.dumps(report, indent=2) + '\n')
    report.pop('mac_reference_only')
    print(report)


if __name__ == '__main__':
    main()
