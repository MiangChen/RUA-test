"""Audit 120 Hz Isaac link frames against URDF and non-neighbour triangle meshes."""
import itertools
import json
import sys
import xml.etree.ElementTree as xml
from pathlib import Path

import fcl
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sharpa_bolt.assets import ARMS, REPO_ROOT

SPEC = ARMS['g1_ryh5']
ROBOT = xml.parse(SPEC.urdf)
DIRECTORY = REPO_ROOT / 'results/g1_ryh5_inhand_audit'


def vector(node, key):
    return np.fromstring(node.get(key, '0 0 0'), sep=' ')


def origin(node):
    transform = np.eye(4)
    pose = node.find('origin')
    if pose is not None:
        transform[:3, 3] = vector(pose, 'xyz')
        transform[:3, :3] = Rotation.from_euler('xyz', vector(pose, 'rpy')).as_matrix()
    return transform


def geometry(role='collision'):
    meshes = {}
    for link in ROBOT.iter('link'):
        name = link.get('name')
        parts = []
        for shape in link.findall(role) or link.findall('visual') or link.findall('collision'):
            primitive = shape.find('geometry')[0]
            if primitive.tag == 'box':
                mesh = trimesh.creation.box(vector(primitive, 'size'))
            elif primitive.tag == 'sphere':
                mesh = trimesh.creation.icosphere(radius=float(primitive.get('radius')))
            elif primitive.tag == 'cylinder':
                mesh = trimesh.creation.cylinder(float(primitive.get('radius')), float(primitive.get('length')))
            else:
                mesh = trimesh.load_mesh(SPEC.urdf.parent / primitive.get('filename'))
            parts.append(mesh.apply_transform(origin(shape)))
        if parts:
            meshes[name] = trimesh.util.concatenate(parts)
    return meshes


def audit(path, meshes, surfaces=None):
    data = np.load(path)
    names = list(data['joints'])
    states = data['states'].astype(float)
    links = states[:, len(names):].reshape(len(states), -1, 7)
    poses = {name: links[:, index] for index, name in enumerate(data['links'])}
    root = np.tile(np.eye(4), (len(states), 1, 1))
    root[:, :3, 3] = SPEC.base
    root[:, :3, :3] = Rotation.from_euler('z', SPEC.yaw).as_matrix()
    frames = {'base_link': root}
    neighbors = set()
    assemblies = {name: name for name in frames}
    interfaces = set()
    for joint in ROBOT.iter('joint'):
        parent, child = [joint.find(key).get('link') for key in ('parent', 'child')]
        neighbors.add(frozenset((parent, child)))
        assemblies[child] = assemblies[parent] if joint.get('type') == 'fixed' else child
        interfaces.add(frozenset((assemblies[parent], assemblies[child])))
        frame = frames[parent] @ origin(joint)
        if joint.get('type') == 'revolute':
            angle = states[:, names.index(joint.get('name'))]
            axis = vector(joint.find('axis'), 'xyz')
            frame[:, :3, :3] = frame[:, :3, :3] @ Rotation.from_rotvec(angle[:, None] * axis / np.linalg.norm(axis)).as_matrix()
        frames[child] = frame
    assert set(frames) == set(poses)
    arm_frames = [frames[joint.find('child').get('link')] for joint in ROBOT.iter('joint') if joint.get('name') in SPEC.joints]
    axes = np.stack([frame[:, :3, 2] for frame in arm_frames], axis=1)
    offsets = np.stack([frames[SPEC.wrist][:, :3, 3] - frame[:, :3, 3] for frame in arm_frames], axis=1)
    jacobian = np.concatenate((np.cross(axes, offsets), axes), axis=2)
    sigma_min = np.linalg.svd(jacobian, compute_uv=False)[:, -1].min()
    arm = states[:, [names.index(name) for name in SPEC.joints]]
    limits = [ROBOT.find(f"joint[@name='{name}']/limit") for name in SPEC.joints]
    margin = np.minimum(arm.min(axis=0) - [float(limit.get('lower')) for limit in limits],
                        [float(limit.get('upper')) for limit in limits] - arm.max(axis=0))
    assert np.all(margin > 0) and sigma_min > 1e-5
    position_error = max(np.linalg.norm(frame[:, :3, 3] - poses[name][:, :3], axis=1).max() for name, frame in frames.items())
    angle_error = max((Rotation.from_matrix(frame[:, :3, :3]).inv() * Rotation.from_quat(poses[name][:, 3:], scalar_first=True)).magnitude().max() for name, frame in frames.items())
    collisions, bounds = intersections(meshes, frames, neighbors)
    clearance = min(bounds[name][0][:, 2].min() for name in meshes if name.startswith('arm_'))
    extra = {}
    detailed, _ = intersections(surfaces, frames, neighbors)
    mating = {}
    for pair, index in detailed.items():
        if frozenset(assemblies[name] for name in pair.split('/')) in interfaces:
            mating[pair] = index
    extra.update(proxy_first_intersection_frame=collisions, visual_first_intersection_frame=detailed,
                 rigid_interface_first_frame=mating)
    collisions = {pair: index for pair, index in detailed.items() if pair not in mating}
    drift = {name: float(np.max(np.abs(states[:, names.index(name)] - angle))) for name, angle in SPEC.hold}
    stationary = ('body_', 'head_', 'left_', 'arm_l_')
    locked = {name: float(np.max(np.linalg.norm(poses[name][:, :3] - poses[name][0, :3], axis=1)))
              for name in poses if name.startswith(stationary)}
    rotation_drift = {}
    for name in locked:
        rotations = Rotation.from_quat(poses[name][:, 3:], scalar_first=True)
        rotation_drift[name] = float((rotations[0].inv() * rotations).magnitude().max())
    gaps = {}
    for name, mesh in meshes.items():
        vertices = np.vstack((mesh.convex_hull.vertices, surfaces[name].convex_hull.vertices)).T
        frame = frames[name]
        distances = []
        planes = [(1, .35, 1), (2, 0., 1)]
        planes.extend([(0, .45, 1), (0, .45, -1), (1, .35, -1), (2, .04, -1)])
        for axis, edge, sign in planes:
            distances.append((sign*frame[:, axis, :3] @ vertices).min(axis=1) + sign*frame[:, axis, 3] - edge)
        gaps[name] = float(np.maximum.reduce(distances).min())
    extra.update(hold_error_rad=drift, standby_translation_m=locked, standby_rotation_rad=rotation_drift,
                 table_separation_m=gaps, min_table_separation_m=min(gaps.values()))
    return dict(frames=len(states), max_fk_mm=1000*position_error, max_fk_deg=np.degrees(angle_error),
                min_arm_aabb_height_m=clearance, min_jacobian_singular_value=sigma_min, margin_rad=margin.tolist(),
                first_intersection_frame=collisions, **extra)


def intersections(meshes, frames, neighbors):
    objects, bounds = {}, {}
    for name, mesh in meshes.items():
        model = fcl.BVHModel()
        model.beginModel(len(mesh.faces), len(mesh.vertices))
        model.addSubModel(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        model.endModel()
        objects[name] = fcl.CollisionObject(model)
        corners = frames[name][:, :3, :3] @ mesh.bounding_box.vertices.T + frames[name][:, :3, 3:4]
        bounds[name] = corners.min(2), corners.max(2)
    collisions = {}
    for first, second in itertools.combinations(objects, 2):
        if frozenset((first, second)) in neighbors:
            continue
        lower, upper = bounds[first]
        other_lower, other_upper = bounds[second]
        possible = np.all((lower <= other_upper) & (upper >= other_lower), axis=1)
        for index in np.flatnonzero(possible):
            for name in (first, second):
                frame = frames[name][index]
                objects[name].setTransform(fcl.Transform(frame[:3, :3], frame[:3, 3]))
            if fcl.collide(objects[first], objects[second], fcl.CollisionRequest(), fcl.CollisionResult()):
                collisions[f'{first}/{second}'] = int(index)
                break
    return collisions, bounds


def audit_pivot(path):
    data = np.load(path)
    stages = data['stages']
    poses = data['states'][:, len(data['joints']):].reshape(len(stages), -1, 7)
    wrist = poses[:, list(data['links']).index(SPEC.wrist)].astype(float)
    rotation = Rotation.from_quat(wrist[:, 3:], scalar_first=True)
    reference = rotation[np.flatnonzero(stages == 'GRASP')[-1]]
    moving = np.isin(stages, ['LIFT', 'REORIENT', 'PLACE'])
    angle = np.degrees((reference.inv() * rotation[moving]).magnitude()).max()
    xyz = wrist[stages == 'REORIENT', :3]
    displacement = np.linalg.norm(xyz - xyz[0], axis=1).max()*1000
    acceleration = np.linalg.norm(np.diff(xyz, n=2, axis=0), axis=1).max()*120**2
    retreat = wrist[-1, 2] - wrist[stages == 'PLACE'][-1, 2]
    result = dict(reorient_max_wrist_rot_deg=angle, reorient_wrist_disp_mm=displacement,
                  reorient_wrist_peak_acc_mps2=acceleration, retreat_mm=retreat*1000,
                  wrist_pass=bool(angle < 3 and displacement < 2 and acceleration < 1 and retreat > .05))
    trace = path.with_name(path.name.replace('g1_ryh5_', 'trace_'))
    if trace.exists():
        telemetry = np.load(trace)
        assert np.array_equal(stages[60:], telemetry['stage'])
        assert np.array_equal(wrist[60:], telemetry['wrist'])
        forces = telemetry['force'][telemetry['stage'] == 'REORIENT']
        lifting = telemetry['force'][telemetry['stage'] == 'LIFT']
        tilt = telemetry['tilt'][telemetry['stage'] == 'REORIENT']
        result.update(three_finger_lift=bool(np.all(lifting[:, :3] > .02)),
                      uninterrupted_pinch=bool(np.all(forces[:, :2] > .02)),
                      middle_last_contact_frame=int(np.flatnonzero(forces[:, 2] > 0).max(initial=-1)),
                      reorient_bolt_turn_deg=tilt[0] - tilt[-1], reorient_end_tilt_deg=tilt[-1])
    return result


if __name__ == '__main__':
    shapes = geometry()
    surfaces = geometry('visual')
    results = {}
    if not DIRECTORY.is_dir():
        sys.exit(f'Run standup with --audit-dir {DIRECTORY} first')
    for trace in sorted(DIRECTORY.glob('g1_ryh5_*.npz')):
        results[trace.stem] = audit(trace, shapes, surfaces)
        results[trace.stem].update(audit_pivot(trace))
        print(trace.stem, results[trace.stem]['first_intersection_frame'], results[trace.stem].get('min_table_separation_m'), flush=True)
    (DIRECTORY / 'check.json').write_text(json.dumps(results, indent=2))
    assert all(item['wrist_pass'] for item in results.values())
    assert set(results) == {f'g1_ryh5_{seed}_{episode}' for seed in (7, 200) for episode in range(5)}
    assert results and all(not item['first_intersection_frame'] and item['max_fk_mm'] < .1 and item['max_fk_deg'] < .01 for item in results.values())
    assert len(results) == 10 and all(item['min_table_separation_m'] > 0 and max(item['hold_error_rad'].values()) < .001
                                      and max(item['standby_translation_m'].values()) < .001
                                      and max(item['standby_rotation_rad'].values()) < .001 for item in results.values())
