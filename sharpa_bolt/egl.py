"""EGL renderer for Isaac Lab hosts where Kit's RTX plugin cannot start."""

import json
import xml.etree.ElementTree as xml
from pathlib import Path

import moderngl as gl
import numpy as np
import trimesh
from PIL import Image
from pxr import Gf
from scipy.spatial.transform import Rotation

from .assets import BOLT_URDF


VERTEX = '''#version 330
uniform mat4 model, camera;
in vec3 position, normal;
out vec3 world, surface;
void main() {
    world = (model * vec4(position, 1)).xyz;
    surface = mat3(model) * normal;
    gl_Position = camera * vec4(world, 1);
}
'''

FRAGMENT = '''#version 330
uniform sampler2DShadow depthMap;
uniform mat4 lightSpace;
uniform vec3 eye, color;
uniform bool brass;
in vec3 world, surface;
out vec4 pixel;
void main() {
    vec3 view = normalize(eye - world);
    vec3 norm = normalize(surface);
    if (dot(norm, view) < 0.) norm = -norm;
    vec3 light = normalize(vec3(.55, -.8, 1.4));
    vec3 coord = (lightSpace * vec4(world, 1)).xyz * .5 + .5;
    float shadow = 0.;
    for (int row=-2; row<=2; row++)
        for (int col=-2; col<=2; col++)
            shadow += texture(depthMap, coord + vec3(vec2(row,col)/4096., -.00032)) / 25.;
    float key = max(dot(norm,light),0.) * shadow;
    float fill = max(dot(norm,normalize(vec3(-1.,-.2,.5))),0.);
    float spec = pow(max(dot(norm,normalize(view+light)),0.),brass ? 32. : 55.);
    vec3 result = color * (.27 + .12*norm.z + .68*key + .23*fill);
    result += (brass ? .85 : .18) * spec * shadow;
    if (brass) {
        vec3 ray = reflect(-view,norm);
        result += color * (.12 + .65 * pow(abs(ray.x), 9.) + .26 * ray.z);
    }
    pixel = vec4(pow(max(result,vec3(0.)),vec3(.4545)),1.);
}
'''


def visuals(path):
    for link in xml.parse(path).iter('link'):
        for visual in link.findall('visual'):
            shape = visual.find('geometry')[0]
            if shape.tag == 'box':
                mesh = trimesh.creation.box(np.fromstring(shape.get('size'), sep=' '))
            elif shape.tag == 'sphere':
                mesh = trimesh.creation.icosphere(radius=float(shape.get('radius')))
            elif shape.tag == 'cylinder':
                mesh = trimesh.creation.cylinder(float(shape.get('radius')), float(shape.get('length')), sections=96)
                mesh = trimesh.graph.smooth_shade(mesh)
            else:
                mesh = trimesh.load_mesh(path.parent / shape.get('filename'))
                if path == BOLT_URDF:
                    mesh.unmerge_vertices()
            origin = visual.find('origin')
            if path.stem == 'g1_ryh5':
                mesh.apply_transform(trimesh.transformations.euler_matrix(*np.fromstring(origin.get('rpy'), sep=' ')))
            mesh.apply_translation(np.fromstring(origin.get('xyz'), sep=' '))
            name = link.get('name')
            color = visual.find('material/color')
            if color is not None and path != BOLT_URDF:
                yield name, mesh, tuple(np.fromstring(color.get('rgba'), sep=' ')[:3])
            else:
                yield name, mesh, finish(name)


def finish(name):
    if name == 'bolt':
        return (1., .46, .035)
    return (.64, .73, .82)


class OffscreenScene:
    def __init__(self, scene, width, height, layout):
        self.scene = scene
        self.layout = layout
        self.calibration = None
        self.size = width, height
        if layout in ('3cam', '2x2'):
            self.calibration = json.loads(Path(scene.cfg.robot.spawn.asset_path).with_name('cameras.json').read_text())
        if layout == '3cam':
            width, height = 2128, 960
        self.context = gl.create_standalone_context(backend='egl')
        self.context.enable(gl.DEPTH_TEST)
        self.frame = self.context.simple_framebuffer((width, height), samples=4)
        self.output = self.context.simple_framebuffer((width, height))
        self.depth = self.context.depth_texture((4096, 4096))
        self.shadow = self.context.framebuffer(depth_attachment=self.depth)
        self.program = self.context.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
        self.depth_program = self.context.program(vertex_shader=VERTEX, fragment_shader='#version 330\nvoid main() {}')
        light = Gf.Matrix4d().SetLookAt(Gf.Vec3d(.55, -.8, 1.4), Gf.Vec3d(0), Gf.Vec3d(0, 0, 1))
        self.light = np.asarray(light, dtype='f4') @ np.diag([1.25, 1.25, -.5, 1.]).astype('f4')
        self.light[3, 2] -= .8
        self.program['lightSpace'].write(self.light)
        self.objects = []
        robot_path = Path(scene.cfg.robot.spawn.asset_path)
        for path in (robot_path, BOLT_URDF):
            for name, mesh, color in visuals(path):
                self.add(name, mesh, color)
        table = trimesh.creation.box(scene.cfg.table.spawn.size)
        table.unmerge_vertices()
        self.add('Table', table, (.52, .55, .58))

    def add(self, name, mesh, color):
        vertices = np.column_stack((mesh.vertices, mesh.vertex_normals)).astype('f4')
        buffer = self.context.buffer(vertices)
        indices = self.context.buffer(mesh.faces.astype('i4'))
        full = self.context.vertex_array(self.program, [(buffer, '3f 3f', 'position', 'normal')], indices)
        depth = self.context.vertex_array(self.depth_program, [(buffer, '3f 12x', 'position')], indices)
        self.objects.append((name, color, full, depth))

    def set_cameras(self, frustums):
        self.cameras = [(tuple(view.position), np.asarray(view.ComputeViewMatrix() * view.ComputeProjectionMatrix(), dtype='f4'))
                        for view in frustums]

    def calibrated_view(self, models, key, viewport):
        camera = self.calibration[key]
        width, height = camera['resolution']
        intrinsic = np.asarray(camera['K'])
        pose = models[camera['parent']].T
        view = np.eye(4)
        view[:3, :3] = camera['R_parent_to_opencv']
        view[:3, 3] = camera['t_parent_to_opencv_m']
        view = view @ np.linalg.inv(pose)
        near, far = .003, 10.
        vw, vh = viewport[2], viewport[3]
        eff_w = height * vw / vh
        projection = np.array([[2*intrinsic[0, 0]/eff_w, 0, 2*intrinsic[0, 2]/width-1, 0],
                               [0, -2*intrinsic[1, 1]/height, 1-2*intrinsic[1, 2]/height, 0],
                               [0, 0, (far+near)/(far-near), -2*far*near/(far-near)], [0, 0, 1, 0]])
        return tuple(np.linalg.inv(view)[:3, 3]), (projection @ view).T.copy().astype('f4'), viewport

    def calibrated_views(self, models):
        for key, offset in [('head', (0, 80)), ('right', (1280, 480)), ('left', (1280, 0))]:
            width, height = self.calibration[key]['resolution']
            yield self.calibrated_view(models, key, (*offset, width, height))

    def render(self):
        robot = self.scene['robot']
        names = [*robot.body_names, 'bolt', 'Table']
        poses = np.vstack([robot.data.body_state_w[0, :, :7].cpu().numpy(),
                           *(self.scene[asset].data.root_state_w[0, :7].cpu().numpy() for asset in ('bolt', 'table'))])
        matrices = np.tile(np.eye(4, dtype='f4'), (len(names), 1, 1))
        matrices[:, :3, :3] = Rotation.from_quat(poses[:, 3:], scalar_first=True).inv().as_matrix()
        matrices[:, 3, :3] = poses[:, :3]
        models = dict(zip(names, matrices))
        self.shadow.use()
        self.shadow.clear()
        self.depth_program['camera'].write(self.light)
        for name, _, _, depth in self.objects:
            self.depth_program['model'].write(models[name])
            depth.render()
        self.frame.use()
        self.frame.clear(.12, .17, .23)
        self.depth.use()
        width, height = self.frame.size
        if self.layout == '3cam':
            views = self.calibrated_views(models)
        elif self.layout == '2x2':
            qw, qh = width // 2, height // 2
            views = [
                (*self.cameras[0], (0, qh, qw, qh)),
                (*self.cameras[1], (qw, qh, qw, qh)),
                self.calibrated_view(models, 'head', (0, 0, qw, qh)),
                self.calibrated_view(models, 'right', (qw, 0, qw, qh)),
            ]
        else:
            views = ((eye, camera, (index * (width // 2), 0, width // 2, height)) for index, (eye, camera) in enumerate(self.cameras))
        for eye, camera, viewport in views:
            self.context.viewport = viewport
            self.program['eye'].value = eye
            self.program['camera'].write(camera)
            for name, color, full, _ in self.objects:
                self.program['model'].write(models[name])
                self.program['color'].value = color
                self.program['brass'].value = name == 'bolt'
                full.render()
        self.context.copy_framebuffer(self.output, self.frame)
        image = Image.frombytes('RGB', self.frame.size, self.output.read(), 'raw', 'RGB', 0, -1)
        if self.layout == '3cam':
            from PIL import ImageOps
            return ImageOps.pad(image, self.size, color='#101e2c')
        return image
