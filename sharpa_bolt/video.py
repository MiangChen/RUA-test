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
        self.fonts = [ImageFont.truetype('DejaVuSans-Bold.ttf', round(size * self.scale)) for size in (32, 24, 20)]
        self.hud_unit = self.scale * (.76 if layout == '2x2' else 1.)
        self.hud_fonts = [ImageFont.truetype('DejaVuSans-Bold.ttf', round(size * self.hud_unit)) for size in (32, 24)]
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
        v_aperture = 40. * height / width
        h_aperture = v_aperture * width / height if layout == '2x2' else 20.
        for name in ('Overview', 'Detail'):
            camera = UsdGeom.Camera.Define(stage, '/World/' + name)
            camera.CreateClippingRangeAttr((.01, 100.))
            camera.CreateHorizontalApertureAttr(h_aperture)
            camera.CreateVerticalApertureAttr(v_aperture)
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
        if self.layout in ('dual', '2x2'):
            draw.line((image.width // 2, 0, image.width // 2, image.height), fill='#101e2c', width=max(1, round(4*unit)))
        if self.layout == '2x2':
            draw.line((0, image.height // 2, image.width, image.height // 2), fill='#101e2c', width=max(1, round(4*unit)))
            hw, hh = image.width // 2, image.height // 2
            for text, x, y in (
                ('Overview', hw - 18*unit, 16*unit),
                ('Detail', image.width - 18*unit, 16*unit),
                ('Head Camera', hw - 18*unit, hh + 16*unit),
                ('Right Wrist Camera', image.width - 18*unit, hh + 16*unit),
            ):
                bbox = draw.textbbox((x, y), text, anchor='ra', font=self.fonts[2])
                pad = 8 * unit
                draw.rounded_rectangle((bbox[0]-pad, bbox[1]-pad/2, bbox[2]+pad, bbox[3]+pad/2), 8*unit, (10, 23, 40, 200))
                draw.text((x, y), text, anchor='ra', font=self.fonts[2], fill='#e8f4ff')
        hud_unit, hud_fonts = self.hud_unit, self.hud_fonts
        draw.rounded_rectangle(tuple(value * hud_unit for value in (24, 24, 495, 215)), 14 * hud_unit, (10, 23, 40, 225))
        draw.text((46*hud_unit, 38*hud_unit), task.stage.name, font=hud_fonts[0], fill='white')
        metrics = task.metrics
        lift = bolt_clearance(task.bolt.data.root_state_w[0], task.table_top_z) * 1000
        label = f'tilt_deg  {metrics.upright_tilt_deg:5.1f}     lift_mm  {max(0., lift):5.1f}'
        draw.text((46*hud_unit, 91*hud_unit), label, font=hud_fonts[1], fill='#9ddfff')
        draw.text((46*hud_unit, 127*hud_unit), f'wrist_rot  {task.wrist_rot:.2f}°', font=hud_fonts[1], fill='#9ddfff')
        forces = '  '.join(f'{name}:{force:.1f}' for name, force in zip('TIM', task.forces))
        draw.text((46*hud_unit, 163*hud_unit), 'F(N)  ' + forces, font=hud_fonts[1], fill='#ffdb84')
        if final:
            passed = metrics.success
            draw.text((470*hud_unit, 38*hud_unit), 'PASS' if passed else 'FAIL', anchor='ra',
                      font=hud_fonts[0], fill='#65ffc1' if passed else '#ff8070')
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
