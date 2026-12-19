"""Build the G1, RY-H5 hands and calibrated cameras via bash scripts/build_a2d.sh."""
import argparse
import json
import shutil
import xml.etree.ElementTree as xml
from pathlib import Path

import numpy as np
import trimesh
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'assets_external/agibot_g1_120s'
MAC = ROOT / 'assets_external/mac_a2d_h5'
OUT = ROOT / 'sharpa_bolt/assets/g1_ryh5'
LOCK = {'body_link1': .42, 'body_link2': .645699, 'head_link1': .46, 'head_link2': .26}
element = xml.SubElement


def numbers(values):
    return ' '.join(format(value, '.12g') for value in values)


def quat(value):
    return Rotation.from_quat([*value.GetImaginary(), value.GetReal()])


def joint_xml(robot, name, parent, child, xyz, rpy, kind='fixed'):
    joint = element(robot, 'joint', name=name, type=kind)
    element(joint, 'parent', link=parent)
    element(joint, 'child', link=child)
    element(joint, 'origin', xyz=numbers(xyz), rpy=numbers(rpy))
    return joint


def geometry(body, link, transform):
    name = body.GetName()
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if prim.GetTypeName() == 'Cylinder':
            mesh = trimesh.creation.cylinder(prim.GetAttribute('radius').Get(), prim.GetAttribute('height').Get(), sections=64)
        elif prim.GetTypeName() == 'Mesh':
            counts = np.asarray(prim.GetAttribute('faceVertexCounts').Get())
            assert np.all(counts == 3), prim.GetPath()
            mesh = trimesh.Trimesh(np.asarray(prim.GetAttribute('points').Get()),
                                   np.asarray(prim.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3), process=False)
            if prim.GetAttribute('orientation').Get() == 'leftHanded':
                mesh.invert()
        else:
            assert prim.GetTypeName() not in ('Cube', 'Sphere', 'Capsule')
            continue
        mesh.apply_transform(transform(prim))
        role = 'collision' if '/collisions/' in str(prim.GetPath()) else 'visual'
        subsets = [child for child in prim.GetChildren() if child.GetTypeName() == 'GeomSubset']
        if subsets:
            indices = np.concatenate([subset.GetAttribute('indices').Get() for subset in subsets])
            assert np.array_equal(np.sort(indices), np.arange(len(mesh.faces)))
        for subset in subsets or [prim]:
            part = mesh if not subsets else mesh.submesh([np.asarray(subset.GetAttribute('indices').Get())], append=True, repair=False)
            filename = f'meshes/{name}_{role}_{len(link)}.stl'
            part.export(OUT / filename)
            shape = element(link, role)
            element(shape, 'origin', xyz='0 0 0', rpy='0 0 0')
            element(element(shape, 'geometry'), 'mesh', filename=filename)
            if role == 'visual':
                binding = str(subset.GetRelationship('material:binding').GetTargets()).lower()
                color = '.9 .9 .9 1'
                if 'black' in binding or 'omnipbr' in binding or name.startswith('gripper_r_'):
                    color = '.035 .043 .055 1'
                if name.endswith('_end_link'):
                    color = '.18 .2 .23 1'
                if 'rad_002' in binding or name.endswith(('_link3', '_link5')) and name.startswith('arm_'):
                    color = '.59 .008 .008 1'
                element(element(shape, 'material', name=f'{name}_{len(link)}'), 'color', rgba=color)


def rigid_link(robot, bodies, cache):
    link = element(robot, 'link', name=bodies[0].GetName())
    inverse = cache.GetLocalToWorldTransform(bodies[0]).GetInverse()
    def transform(prim):
        return np.array(cache.GetLocalToWorldTransform(prim) * inverse).T
    components = []
    for body in bodies:
        geometry(body, link, transform)
        def attr(key):
            return body.GetAttribute('physics:' + key).Get()
        if not attr('mass'):
            assert body.GetName() in ('arm_base_link', 'gripper_r_center_link')
            continue
        frame = transform(body)
        center = frame[:3, :3] @ attr('centerOfMass') + frame[:3, 3]
        axes = frame[:3, :3] @ quat(attr('principalAxes')).as_matrix()
        components.append((attr('mass'), center, axes @ np.diag(attr('diagonalInertia')) @ axes.T))
    if not components:
        return
    mass = sum(weight for weight, _, _ in components)
    centroid = sum(weight * center for weight, center, _ in components) / mass
    tensor = np.zeros((3, 3))
    for weight, center, inertia in components:
        delta = center - centroid
        tensor += inertia + weight * (np.dot(delta, delta)*np.eye(3) - np.outer(delta, delta))
    inertial = element(link, 'inertial')
    element(inertial, 'mass', value=str(mass))
    element(inertial, 'origin', xyz=numbers(centroid), rpy='0 0 0')
    element(inertial, 'inertia', **dict(zip(('ixx','ixy','ixz','iyy','iyz','izz'), map(str, tensor[np.triu_indices(3)]))))


def build_body():
    stage = Usd.Stage.Open(str(SOURCE / 'robot.usda'))
    assert {'G1_120s_base.usd', 'G1_120s_physics.usd'} <= {layer.GetDisplayName() for layer in stage.GetUsedLayers()}
    (OUT / 'meshes').mkdir(parents=True, exist_ok=True)
    robot = xml.Element('robot', name='g1_ryh5')
    cache = UsdGeom.XformCache()
    bodies = {body.GetName(): body for body in stage.GetPrimAtPath('/G1').GetChildren() if 'link' in body.GetName()}
    rigid_link(robot, [bodies['base_link']], cache)
    for joint in stage.GetPrimAtPath('/G1/joints').GetChildren():
        parent, child = [joint.GetRelationship(f'physics:body{index}').GetTargets()[0].name for index in (0, 1)]
        if 'gripper' in parent or 'gripper' in child:
            continue
        rigid_link(robot, [bodies[child]], cache)
        def attr(key):
            return joint.GetAttribute('physics:' + key).Get()
        assert not any(attr('localPos1')) and attr('localRot1').GetReal() == 1 and attr('axis') in (None, 'Z')
        xyz = np.array(attr('localPos0'), dtype=float)
        rotation = quat(attr('localRot0'))
        if child == 'body_link1':
            xyz[2] += LOCK[child]
        elif child in LOCK:
            rotation *= Rotation.from_euler('z', LOCK[child])
        moving = child not in LOCK and joint.GetTypeName() == 'PhysicsRevoluteJoint'
        axis = joint_xml(robot, joint.GetName(), parent, child, xyz, rotation.as_euler('xyz'), 'revolute' if moving else 'fixed')
        if moving:
            element(axis, 'axis', xyz='0 0 1')
            element(axis, 'limit', lower=str(np.radians(attr('lowerLimit'))), upper=str(np.radians(attr('upperLimit'))), effort='100', velocity='5')
    return robot


def transform(xyz, rotation):
    frame = np.eye(4)
    frame[:3, 3] = xyz
    frame[:3, :3] = rotation
    return frame


def local(robot, child):
    origin = next(joint.find('origin') for joint in robot.findall('joint') if joint.find('child').get('link') == child)
    return transform(np.fromstring(origin.get('xyz'), sep=' '),
                     Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix())


def attach(robot, parent, child, pose, link=None):
    if link is None:
        element(robot, 'link', name=child)
    else:
        robot.append(link)
    joint_xml(robot, child + '_fixed', parent, child, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_euler('xyz'))


def mount(robot, mac, side):
    prefix = side + '_'
    flange = 'arm_' + side[0] + '_end_link'
    tcp, palm, housing = [prefix + name for name in ('tcp', 'palm', 'H5')]
    attach(robot, flange, tcp, transform([0, 0, .0005], Rotation.from_euler('z', -np.pi/2).as_matrix()))
    attach(robot, tcp, palm, np.linalg.inv(local(mac, tcp)) @ local(mac, palm), mac.find(f"link[@name='{palm}']"))
    source = MAC / 'reference' / f'0615{side[0].upper()}.urdf'
    hand = xml.parse(source)
    def rename(name):
        return housing if name == 'base_link' else prefix + name
    for link in hand.findall('link'):
        name = rename(link.get('name'))
        link.set('name', name)
        for mesh in link.iter('mesh'):
            filename = 'meshes/' + name + '.stl'
            shutil.copyfile(source.parent / mesh.get('filename'), OUT / filename)
            mesh.set('filename', filename)
        material = link.find('visual/material')
        material.set('name', name + '_finish')
        material.find('color').set('rgba', '.48 .52 .57 1' if name == housing or name.endswith('2') else '.035 .042 .05 1')
        if name == housing:
            attach(robot, palm, housing, local(mac, housing), link)
        else:
            robot.append(link)
    for joint in hand.findall('joint'):
        for mimic in joint.findall('mimic'):
            joint.remove(mimic)
        joint.set('name', prefix + joint.get('name'))
        robot.append(joint)
        for tag in ('parent', 'child'):
            node = joint.find(tag)
            node.set('link', rename(node.get('link')))
        limit = joint.find('limit')
        if float(limit.get('upper')) == float(limit.get('lower')):
            joint.set('type', 'fixed')
            joint.remove(limit)
            joint.remove(joint.find('axis'))
            digit = int(joint.get('name')[-2]) - 1
            finger = ('thumb', 'index', 'middle', 'ring', 'pinky')[digit]
            attach(robot, joint.find('child').get('link'), prefix + finger + '_fingertip', np.eye(4))
        else:
            limit.attrib.update(effort='5.0', velocity='6.0')


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    OUT = parser.parse_args().output_dir
    robot = build_body()
    mac = xml.parse(MAC / 'model/A2D_H5.urdf')
    for side in ('left', 'right'):
        mount(robot, mac, side)
    torso = local(robot, 'body_link1') @ local(robot, 'body_link2')
    chest = local(mac, 'lift') @ local(mac, 'torso') @ local(mac, 'chest')
    cameras = json.loads((MAC / 'model/cameras.json').read_text())
    for key, camera in cameras.items():
        pose = transform(camera['center_m'], np.array(camera['R_parent_to_opencv']).T)
        if key == 'head':
            pose = np.linalg.inv(torso) @ chest @ pose
            camera['parent'] = 'body_link2'
        attach(robot, camera['parent'], camera['camera'] + '_optical', pose)
        rotation = pose[:3, :3].T
        camera.update(center_m=pose[:3, 3].tolist(), R_parent_to_opencv=rotation.tolist(),
                      t_parent_to_opencv_m=(-rotation @ pose[:3, 3]).tolist(),
                      mujoco_xyaxes=np.r_[rotation[0], -rotation[1]].tolist())
    assert len(robot.findall("joint[@type='revolute']")) == 44
    xml.indent(robot)
    xml.ElementTree(robot).write(OUT / 'g1_ryh5.urdf', encoding='utf-8', xml_declaration=True)
    (OUT / 'cameras.json').write_text(json.dumps(cameras, indent=2) + '\n')


if __name__ == '__main__':
    main()
