"""Offscreen cameras sampled on the 120 Hz physics clock."""

import subprocess

import numpy as np
import omni.usd
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from .metrics import bolt_clearance


class Recorder:
    def __init__(self, path, width, height, fps, backend, scene, layout='dual'):
        self.layout = layout
        self.fps = fps
        self.scale = min(width / 1920, height / 1080)
        self.fonts = [ImageFont.truetype('DejaVuSans-Bold.ttf', round(size * self.scale)) for size in (32, 24)]
        light = sim_utils.DistantLightCfg(intensity=2200, angle=4)
        light.func('/World/Key', light, orientation=(.866, .5, 0., 0.))
        stage = omni.usd.get_context().get_stage()
        self.egl = None
        if backend == 'egl':
            from .egl import OffscreenScene
            self.egl = OffscreenScene(scene, width, height, layout)
        else:
            import omni.replicator.core as rep
            gold = sim_utils.PreviewSurfaceCfg(diffuse_color=(.95, .47, .055), metallic=.55, roughness=.28)
            gold.func('/World/Brass', gold)
            visuals = '/World/envs/env_0/Bolt/bolt/visuals'
            stage.GetPrimAtPath(visuals).SetInstanceable(False)
            sim_utils.bind_visual_material(visuals, '/World/Brass')
        self.views = []
        for name in ('Overview', 'Detail'):
            camera = UsdGeom.Camera.Define(stage, '/World/' + name)
            camera.CreateClippingRangeAttr((.01, 100.))
            camera.CreateHorizontalApertureAttr(20.)
            camera.CreateVerticalApertureAttr(40. * height / width)
            camera.CreateFocalLengthAttr(29. if name == 'Overview' else 40.)
            transform = camera.AddTransformOp()
            product = rgb = None
            if not self.egl:
                product = rep.create.render_product(str(camera.GetPath()), (width // 2, height))
                rgb = rep.AnnotatorRegistry.get_annotator('rgb')
                rgb.attach([product])
            self.views.append((transform, product, rgb))
        path.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = subprocess.Popen([
            'ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-c:v', 'libx264',
            '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)
        ], stdin=subprocess.PIPE)

    def prepare(self, simulation, center):
        targets = (Gf.Vec3d(.17, .46, -.11), Gf.Vec3d(float(center[0]), float(center[1]), .116))
        offsets = (Gf.Vec3d(-1.85, -2.1, .65), Gf.Vec3d(.23, -.52, .19))
        for (transform, _, _), target, offset in zip(self.views, targets, offsets):
            transform.Set(Gf.Matrix4d().SetLookAt(target + offset, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        if self.egl:
            self.egl.set_cameras([UsdGeom.Camera(view[0].GetAttr().GetPrim()).GetCamera(0).frustum for view in self.views])
        else:
            for _ in range(10):
                simulation.render()

    def capture(self, simulation, task, step, final):
        if not final and (step - 1) * self.fps % 120 >= self.fps:
            return
        if self.egl:
            image = self.egl.render()
        else:
            simulation.render()
            pixels = np.concatenate([rgb.get_data()[..., :3] for _, _, rgb in self.views], axis=1)
            image = Image.fromarray(pixels)
        draw = ImageDraw.Draw(image, 'RGBA')
        unit = self.scale
        if self.layout == 'dual':
            draw.line((image.width // 2, 0, image.width // 2, image.height), fill='#101e2c', width=max(1, round(4*unit)))
        draw.rounded_rectangle(tuple(value * unit for value in (30, 30, 495, 215)), 14 * unit, (10, 23, 40, 225))
        draw.text((52*unit, 44*unit), task.stage.name, font=self.fonts[0], fill='white')
        metrics = task.metrics
        lift = bolt_clearance(task.bolt.data.root_state_w[0], task.table_top_z) * 1000
        label = f'tilt_deg  {metrics.upright_tilt_deg:5.1f}     lift_mm  {max(0., lift):5.1f}'
        draw.text((52*unit, 97*unit), label, font=self.fonts[1], fill='#9ddfff')
        draw.text((52*unit, 133*unit), f'wrist_rot  {task.wrist_rot:.2f}°', font=self.fonts[1], fill='#9ddfff')
        forces = '  '.join(f'{name}:{force:.1f}' for name, force in zip('TIM', task.forces))
        draw.text((52*unit, 169*unit), 'F(N)  ' + forces, font=self.fonts[1], fill='#ffdb84')
        if final:
            passed = metrics.success
            draw.text((470*unit, 44*unit), 'PASS' if passed else 'FAIL', anchor='ra',
                      font=self.fonts[0], fill='#65ffc1' if passed else '#ff8070')
        data = image.tobytes()
        for _ in range(self.fps if final else 1):
            self.encoder.stdin.write(data)

    def close(self):
        self.encoder.stdin.close()
        if self.encoder.wait():
            raise RuntimeError('Video encoding failed')
        for _, product, rgb in self.views:
            if product is not None:
                rgb.detach([product])
                product.destroy()
