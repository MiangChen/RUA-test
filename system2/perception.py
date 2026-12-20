"""3-camera RGB-D perception bridge: 0..1000 stitched grids, Mask Snap, and pixel_to_3d."""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CAMERA_SPECS = {
    "head_cam": ("HEAD_CAM (Global)", 640, 400),
    "left_wrist_cam": ("LEFT_WRIST_CAM", 424, 240),
    "right_wrist_cam": ("RIGHT_WRIST_CAM (Close-up)", 424, 240),
}


@dataclass
class CameraFrame:
    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 meters
    cam_pos: np.ndarray  # (3,) world position
    cam_mat: np.ndarray  # (3, 3) OpenGL camera-to-world rotation
    fovy_deg: float


def _font(size: int):
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def capture_three_cameras(model: mj.MjModel, data: mj.MjData) -> dict[str, CameraFrame]:
    """Render RGB + metric depth from all three calibrated onboard cameras."""
    frames: dict[str, CameraFrame] = {}
    for cam_name, (_, w, h) in CAMERA_SPECS.items():
        cid = model.camera(cam_name).id
        with mj.Renderer(model, height=h, width=w) as renderer:
            renderer.update_scene(data, camera=cam_name)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cam_name)
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
        frames[cam_name] = CameraFrame(
            name=cam_name,
            rgb=rgb,
            depth=depth,
            cam_pos=data.cam_xpos[cid].copy(),
            cam_mat=data.cam_xmat[cid].reshape(3, 3).copy(),
            fovy_deg=float(model.cam_fovy[cid]),
        )
    return frames


def pixel_to_3d(frame: CameraFrame, norm_xy: tuple[float, float]) -> np.ndarray:
    """Unproject normalized [0..1000] pixel coordinates to world 3D using metric depth."""
    h, w = frame.depth.shape
    u = float(np.clip(norm_xy[0] / 1000.0 * w, 0.0, w - 1.0))
    v = float(np.clip(norm_xy[1] / 1000.0 * h, 0.0, h - 1.0))
    ui, vi = int(round(u)), int(round(v))
    # Median over 3x3 patch for depth stability on edges.
    patch = frame.depth[max(0, vi - 1) : min(h, vi + 2), max(0, ui - 1) : min(w, ui + 2)]
    valid = patch[np.isfinite(patch) & (patch > 0.01) & (patch < 5.0)]
    z_cam = float(np.median(valid)) if valid.size > 0 else float(frame.depth[vi, ui])

    fy = (h / 2.0) / math.tan(math.radians(frame.fovy_deg) / 2.0)
    fx = fy
    cx, cy = w / 2.0, h / 2.0
    # OpenGL camera coordinates: +x right, +y up, -z forward.
    x_gl = (u - cx) / fx * z_cam
    y_gl = -(v - cy) / fy * z_cam
    z_gl = -z_cam
    return frame.cam_pos + frame.cam_mat @ np.array([x_gl, y_gl, z_gl], dtype=float)


def snap_grasp_on_mask(
    frame: CameraFrame,
    head_xy: tuple[float, float],
    grasp_xy: tuple[float, float],
    tip_xy: tuple[float, float],
) -> dict:
    """Snap a VLM-proposed grasp point onto the local foreground object centerline."""
    h, w, _ = frame.rgb.shape
    p_head = np.array([head_xy[0] / 1000.0 * w, head_xy[1] / 1000.0 * h], dtype=float)
    p_grasp = np.array([grasp_xy[0] / 1000.0 * w, grasp_xy[1] / 1000.0 * h], dtype=float)
    p_tip = np.array([tip_xy[0] / 1000.0 * w, tip_xy[1] / 1000.0 * h], dtype=float)

    # Local ROI around the annotated endpoints
    pad = int(max(w, h) * 0.08)
    x0 = max(0, int(min(p_head[0], p_grasp[0], p_tip[0]) - pad))
    x1 = min(w, int(max(p_head[0], p_grasp[0], p_tip[0]) + pad))
    y0 = max(0, int(min(p_head[1], p_grasp[1], p_tip[1]) - pad))
    y1 = min(h, int(max(p_head[1], p_grasp[1], p_tip[1]) + pad))

    roi_rgb = frame.rgb[y0:y1, x0:x1].astype(float)
    if roi_rgb.size == 0:
        return {
            "snapped_xy": [round(grasp_xy[0], 1), round(grasp_xy[1], 1)],
            "snap_error_px": 0.0,
            "snapped": False,
        }

    # Foreground mask: object brighter than background table cloth in ROI (works in sim & real cloth)
    gray = roi_rgb.mean(axis=2)
    thresh = max(float(np.percentile(gray, 78)), float(np.median(gray)) + 25.0)
    mask = gray >= thresh
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return {
            "snapped_xy": [round(grasp_xy[0], 1), round(grasp_xy[1], 1)],
            "snap_error_px": 0.0,
            "snapped": False,
        }

    pts = np.stack([xs + x0, ys + y0], axis=1).astype(float)
    axis = p_tip - p_head
    norm = float(np.linalg.norm(axis))
    if norm < 1e-3:
        return {
            "snapped_xy": [round(grasp_xy[0], 1), round(grasp_xy[1], 1)],
            "snap_error_px": 0.0,
            "snapped": False,
        }
    axis /= norm
    perp = np.array([-axis[1], axis[0]])
    proj_axis = (pts - p_grasp) @ axis
    proj_perp = (pts - p_grasp) @ perp
    band = (np.abs(proj_axis) < max(4.0, w * 0.015)) & (np.abs(proj_perp) < max(12.0, w * 0.06))
    if int(band.sum()) < 5:
        return {
            "snapped_xy": [round(grasp_xy[0], 1), round(grasp_xy[1], 1)],
            "snap_error_px": 0.0,
            "snapped": False,
        }
    snapped_px = pts[band].mean(axis=0)
    err_px = float(np.linalg.norm(snapped_px - p_grasp))
    return {
        "snapped_xy": [round(float(snapped_px[0] / w * 1000.0), 1), round(float(snapped_px[1] / h * 1000.0), 1)],
        "snap_error_px": round(err_px, 2),
        "snapped": True,
    }


def resolve_plan_to_3d(frames: dict[str, CameraFrame], plan: dict) -> dict:
    """Resolve 2D normalized keypoints (+ optional Mask Snap) into world 3D coordinates."""
    kps = plan["keypoints"]
    snap_info = {"snapped": False, "snap_error_px": 0.0}
    grasp_item = dict(kps["grasp_point"])

    if (
        plan.get("mask_snap", True)
        and kps["object_head"]["cam"] == grasp_item["cam"] == kps["object_tip"]["cam"]
    ):
        snap_info = snap_grasp_on_mask(
            frames[grasp_item["cam"]],
            tuple(kps["object_head"]["xy"]),
            tuple(grasp_item["xy"]),
            tuple(kps["object_tip"]["xy"]),
        )
        if snap_info["snapped"]:
            grasp_item["xy"] = snap_info["snapped_xy"]

    p_head = pixel_to_3d(frames[kps["object_head"]["cam"]], tuple(kps["object_head"]["xy"]))
    p_grasp = pixel_to_3d(frames[grasp_item["cam"]], tuple(grasp_item["xy"]))
    p_tip = pixel_to_3d(frames[kps["object_tip"]["cam"]], tuple(kps["object_tip"]["xy"]))
    p_place = pixel_to_3d(frames[kps["place_target"]["cam"]], tuple(kps["place_target"]["xy"]))

    # Clamp grasp height gently to tabletop operational envelope and keep place_target on z=0.
    p_grasp_cmd = p_grasp.copy()
    p_grasp_cmd[2] = float(np.clip(p_grasp_cmd[2] - 0.004, 0.0085, 0.025))
    p_place_cmd = np.array(
        [
            float(np.clip(p_place[0], -0.24, 0.24)),
            float(np.clip(p_place[1], -0.18, 0.18)),
            0.0,
        ],
        dtype=float,
    )

    return {
        "P_head": p_head.tolist(),
        "P_grasp": p_grasp_cmd.tolist(),
        "P_grasp_raw_3d": p_grasp.tolist(),
        "P_tip": p_tip.tolist(),
        "P_place": p_place_cmd.tolist(),
        "snapped_grasp_2d": grasp_item,
        "snap_info": snap_info,
    }


def _draw_panel(
    rgb: np.ndarray,
    title: str,
    target_w: int,
    *,
    show_grid: bool = True,
    annotations: list[tuple[str, tuple[float, float], tuple[int, int, int]]] | None = None,
    line_pair: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> Image.Image:
    h0, w0, _ = rgb.shape
    target_h = int(round(h0 * target_w / w0))
    img = Image.fromarray(rgb).convert("RGBA").resize((target_w, target_h), Image.Resampling.LANCZOS)
    ov = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)

    if show_grid:
        for v in range(100, 1000, 100):
            x = int(round(v / 1000.0 * target_w))
            y = int(round(v / 1000.0 * target_h))
            for yy in range(0, target_h, 12):
                od.line([(x, yy), (x, min(yy + 6, target_h))], fill=(0, 235, 255, 110), width=1)
            for xx in range(0, target_w, 12):
                od.line([(xx, y), (min(xx + 6, target_w), y)], fill=(0, 235, 255, 110), width=1)

    if line_pair is not None:
        (x1, y1), (x2, y2) = line_pair
        od.line(
            [(x1 / 1000 * target_w, y1 / 1000 * target_h), (x2 / 1000 * target_w, y2 / 1000 * target_h)],
            fill=(0, 255, 210, 220),
            width=3,
        )

    font_tag = _font(13)
    if annotations:
        for label, (nx, ny), col in annotations:
            px, py = nx / 1000.0 * target_w, ny / 1000.0 * target_h
            od.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(*col, 255), width=2)
            od.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(*col, 255))
            od.text((px + 8, py - 8), label, font=font_tag, fill=(*col, 255))

    comp = Image.alpha_composite(img, ov)

    pad_top, pad_bot, pad_l, pad_r = 52, 26, 40, 32
    panel = Image.new("RGBA", (target_w + pad_l + pad_r, target_h + pad_top + pad_bot), (17, 22, 30, 255))
    panel.paste(comp, (pad_l, pad_top))
    d = ImageDraw.Draw(panel)
    d.rectangle([pad_l - 1, pad_top - 1, pad_l + target_w, pad_top + target_h], outline=(0, 215, 255, 200), width=1)
    d.text((pad_l, 8), title, font=_font(16), fill=(240, 246, 255, 255))

    ft = _font(12)
    for v in range(0, 1001, 200):
        x = pad_l + int(round(v / 1000.0 * target_w))
        y = pad_top + int(round(v / 1000.0 * target_h))
        d.line([(x, pad_top - 5), (x, pad_top)], fill=(0, 235, 255, 255), width=1)
        d.line([(x, pad_top + target_h), (x, pad_top + target_h + 5)], fill=(0, 235, 255, 255), width=1)
        d.text((x - 10, pad_top - 20), str(v), font=ft, fill=(195, 215, 235, 255))
        d.text((x - 10, pad_top + target_h + 6), str(v), font=ft, fill=(195, 215, 235, 255))
        d.line([(pad_l - 5, y), (pad_l, y)], fill=(0, 235, 255, 255), width=1)
        d.text((4, y - 6), str(v), font=ft, fill=(195, 215, 235, 255))
    return panel


def render_stitched_3cam_png(
    frames: dict[str, CameraFrame],
    *,
    show_grid: bool = True,
    plan: dict | None = None,
    resolved: dict | None = None,
) -> bytes:
    """Stitch head_cam on top + left_wrist_cam & right_wrist_cam below with 0..1000 rulers."""
    ann_by_cam: dict[str, list] = {"head_cam": [], "left_wrist_cam": [], "right_wrist_cam": []}
    line_by_cam: dict[str, tuple | None] = {"head_cam": None, "left_wrist_cam": None, "right_wrist_cam": None}

    if plan and isinstance(plan.get("keypoints"), dict):
        colors = {
            "object_head": (255, 215, 0),
            "grasp_point": (255, 85, 85),
            "object_tip": (255, 215, 0),
            "place_target": (0, 255, 160),
        }
        for name, item in plan["keypoints"].items():
            cam = item.get("cam")
            if cam in ann_by_cam:
                ann_by_cam[cam].append((name, tuple(item["xy"]), colors.get(name, (255, 255, 255))))
        if resolved and resolved.get("snap_info", {}).get("snapped"):
            sg = resolved["snapped_grasp_2d"]
            ann_by_cam[sg["cam"]].append(("snapped", tuple(sg["xy"]), (0, 255, 140)))
        h_it = plan["keypoints"].get("object_head")
        t_it = plan["keypoints"].get("object_tip")
        if h_it and t_it and h_it["cam"] == t_it["cam"]:
            line_by_cam[h_it["cam"]] = (tuple(h_it["xy"]), tuple(t_it["xy"]))

    p_head = _draw_panel(
        frames["head_cam"].rgb,
        "[head_cam] Global View  |  x,y in [0..1000]",
        target_w=760,
        show_grid=show_grid,
        annotations=ann_by_cam["head_cam"],
        line_pair=line_by_cam["head_cam"],
    )
    half_w = (p_head.width - 12 - 72 * 2) // 2
    p_left = _draw_panel(
        frames["left_wrist_cam"].rgb,
        "[left_wrist_cam] Left Wrist  |  [0..1000]",
        target_w=half_w,
        show_grid=show_grid,
        annotations=ann_by_cam["left_wrist_cam"],
        line_pair=line_by_cam["left_wrist_cam"],
    )
    p_right = _draw_panel(
        frames["right_wrist_cam"].rgb,
        "[right_wrist_cam] Right Wrist  |  [0..1000]",
        target_w=half_w,
        show_grid=show_grid,
        annotations=ann_by_cam["right_wrist_cam"],
        line_pair=line_by_cam["right_wrist_cam"],
    )

    gap = 12
    total_w = max(p_head.width, p_left.width + p_right.width + gap)
    total_h = p_head.height + max(p_left.height, p_right.height) + gap
    canvas = Image.new("RGBA", (total_w, total_h), (10, 14, 20, 255))
    canvas.paste(p_head, ((total_w - p_head.width) // 2, 0))
    canvas.paste(p_left, (0, p_head.height + gap))
    canvas.paste(p_right, (p_left.width + gap, p_head.height + gap))

    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def encode_camera_jpeg(rgb: np.ndarray, quality: int = 86) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
