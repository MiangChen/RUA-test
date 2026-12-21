from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path(os.environ.get("RUABENCH_STAGE", ROOT / "outputs/videos/wu15_fr3_sharpa_stage.usda"))
TRAJECTORY = Path(os.environ.get("RUABENCH_TRAJECTORY", ROOT / "outputs/grasp_wu15_run7/env_0/events.jsonl"))
TRACE = Path(os.environ.get("RUABENCH_TRACE", ROOT / "outputs/videos/grasp_policy_trace.jsonl"))
OUT_DIR = ROOT / "outputs/videos"
WIDTH, HEIGHT, FPS = 1280, 640, 20
PANEL_WIDTH = WIDTH // 2
FRAME_COUNT = 180
TARGET_ID = os.environ.get("RUABENCH_GRASP_OBJECT", "part0")


VERTEX = """
#version 330
in vec3 position;
in vec3 normal;
in vec3 color;
out vec3 v_normal;
out vec3 v_color;
void main() {
    v_normal = normal;
    v_color = color;
    gl_Position = vec4(position, 1.0);
}
"""
FRAGMENT = """
#version 330
in vec3 v_normal;
in vec3 v_color;
out vec4 pixel;
void main() {
    vec3 n = normalize(v_normal);
    vec3 light_a = normalize(vec3(-0.45, -0.55, 1.0));
    vec3 light_b = normalize(vec3(0.55, 0.25, 0.70));
    float diffuse = 0.28 + 0.55 * max(dot(n, light_a), 0.0) + 0.20 * max(dot(n, light_b), 0.0);
    pixel = vec4(pow(max(v_color * diffuse, vec3(0.0)), vec3(0.4545)), 1.0);
}
"""


def pose_matrix(pose):
    values = [float(value) for value in pose]
    if len(values) == 3:
        x, y, z = values
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        x, y, z, qw, qx, qy, qz = values
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw), x],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw), y],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy), z],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    return np.array(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
            [0, 0, -1, 0],
        ],
        dtype=np.float32,
    )


def look_at(eye, target, up=(0, 0, 1)):
    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up = np.asarray(up, dtype=np.float32)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    true_up = np.cross(right, forward)
    return np.array(
        [
            [right[0], right[1], right[2], -np.dot(right, eye)],
            [true_up[0], true_up[1], true_up[2], -np.dot(true_up, eye)],
            [-forward[0], -forward[1], -forward[2], np.dot(forward, eye)],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_trajectory():
    rows = [row for row in read_jsonl(TRAJECTORY) if row.get("type") == "state"]
    if len(rows) < 3:
        raise RuntimeError(f"trajectory contains fewer than three state frames: {TRAJECTORY}")
    return rows


def triangulate(counts, indices):
    faces = []
    cursor = 0
    for count in counts:
        face = list(indices[cursor : cursor + count])
        cursor += count
        for index in range(1, len(face) - 1):
            faces.append((face[0], face[index], face[index + 1]))
    return np.asarray(faces, dtype=np.int32)


def mesh_payload(mesh, cache, prim):
    points = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    if not points or not counts or not indices:
        return None
    points = np.asarray(points, dtype=np.float32)
    local_to_world = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=np.float32)
    points_h = np.column_stack((points, np.ones(len(points), dtype=np.float32)))
    world = (points_h @ local_to_world.T)[:, :3]
    faces = triangulate(counts, indices)
    if len(faces) == 0:
        return None
    return world, faces


def robot_body(path, body_names):
    parent = path
    while parent and parent != "/":
        segment = parent.rsplit("/", 1)[-1]
        if segment in body_names:
            return segment
        parent = parent.rsplit("/", 1)[0]
    return None


def object_group(path, entity_names):
    marker = "/Objects/"
    if marker not in path:
        return None
    suffix = path.split(marker, 1)[1]
    entity = suffix.split("/", 1)[0]
    if entity in entity_names:
        return f"entity:{entity}"
    return None


def launch_usd_export(stage_path, first_row):
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(
        headless=True,
        enable_cameras=False,
        experience="isaaclab.python.headless.kit",
        kit_args="--/renderer/multiGpu/enabled=false --/renderer/activeGpu=0",
    )
    app = launcher.app
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        raise RuntimeError(f"could not open USD stage: {stage_path}")
    stage.Load()
    cache = UsdGeom.XformCache()
    link_names = set(first_row["link_poses"])
    entity_names = set(first_row.get("entity_positions", {}))
    groups = {}
    for prim in stage.TraverseAll():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "/World/envs/env_0/Robot/" in path:
            body = robot_body(path, link_names)
            if body is None:
                continue
            payload = mesh_payload(UsdGeom.Mesh(prim), cache, prim)
            if payload is None:
                continue
            world, faces = payload
            body_path = path
            while body_path.rsplit("/", 1)[-1] != body:
                body_path = body_path.rsplit("/", 1)[0]
            body_world = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(body_path)), dtype=np.float32)
            relative = (
                np.linalg.inv(body_world)
                @ np.column_stack((world, np.ones(len(world), dtype=np.float32))).T
            ).T[:, :3]
            first = pose_matrix(first_row["link_poses"][body])
            initial_world = (
                first @ np.column_stack((relative, np.ones(len(relative), dtype=np.float32))).T
            ).T[:, :3]
            groups.setdefault(body, []).append((initial_world, faces, path))
        elif "/World/envs/env_0/Objects/" in path:
            payload = mesh_payload(UsdGeom.Mesh(prim), cache, prim)
            if payload is None:
                continue
            world, faces = payload
            group = object_group(path, entity_names) or "static"
            groups.setdefault(group, []).append((world, faces, path))
        elif "/World/envs/env_0/Static/Workcell/" in path:
            lower_path = path.lower()
            if not any(token in lower_path for token in ("table", "workbench", "desk")):
                continue
            payload = mesh_payload(UsdGeom.Mesh(prim), cache, prim)
            if payload is None:
                continue
            world, faces = payload
            groups.setdefault("static", []).append((world, faces, path))
    object_assets = {
        "part0": ROOT / "assets/objects/items/number_tile/robodojo_1/asset.usd",
        "part1": ROOT / "assets/objects/items/number_tile/robodojo_1/asset.usd",
        "part2": ROOT / "assets/objects/items/number_tile/robodojo_1/asset.usd",
        "part3": ROOT / "assets/objects/items/number_tile/robodojo_1/asset.usd",
        "carrier0": ROOT / "assets/objects/mechanisms/number_carrier/three_places/asset.usd",
    }
    for entity, asset_path in object_assets.items():
        group = f"entity:{entity}"
        if group in groups or entity not in entity_names or not asset_path.is_file():
            continue
        object_stage = Usd.Stage.Open(str(asset_path))
        if object_stage is None:
            continue
        object_stage.Load()
        object_cache = UsdGeom.XformCache()
        placement = pose_matrix(first_row["entity_positions"][entity])
        for prim in object_stage.TraverseAll():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            payload = mesh_payload(UsdGeom.Mesh(prim), object_cache, prim)
            if payload is None:
                continue
            local, faces = payload
            local_h = np.column_stack((local, np.ones(len(local), dtype=np.float32)))
            world = (placement @ local_h.T).T[:, :3]
            groups.setdefault(group, []).append((world, faces, f"task_asset:{asset_path}"))
    if not any(name.startswith("right_") for name in groups) or not any(
        name.startswith("fr3_link") for name in groups
    ):
        robot_stage_path = ROOT / "assets/robots/fr3_sharpa/FR3_Sharpa_right.usd"
        robot_stage = Usd.Stage.Open(str(robot_stage_path))
        if robot_stage is not None:
            robot_stage.Load()
            robot_cache = UsdGeom.XformCache()
            for prim in robot_stage.TraverseAll():
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                path = str(prim.GetPath())
                body = robot_body(path, link_names)
                if body is None:
                    continue
                payload = mesh_payload(UsdGeom.Mesh(prim), robot_cache, prim)
                if payload is None:
                    continue
                world, faces = payload
                body_path = path
                while body_path.rsplit("/", 1)[-1] != body:
                    body_path = body_path.rsplit("/", 1)[0]
                body_world = np.asarray(
                    robot_cache.GetLocalToWorldTransform(robot_stage.GetPrimAtPath(body_path)),
                    dtype=np.float32,
                )
                relative = (
                    np.linalg.inv(body_world)
                    @ np.column_stack((world, np.ones(len(world), dtype=np.float32))).T
                ).T[:, :3]
                first = pose_matrix(first_row["link_poses"][body])
                initial_world = (
                    first @ np.column_stack((relative, np.ones(len(relative), dtype=np.float32))).T
                ).T[:, :3]
                groups.setdefault(body, []).append((initial_world, faces, f"official:{path}"))
    if not any(name.startswith("right_") for name in groups):
        hand_stage_path = ROOT / "assets/robots/fr3_sharpa/official_wave_01/right_sharpa_wave/right_sharpa_wave_with_flange.usda"
        hand_stage = Usd.Stage.Open(str(hand_stage_path))
        if hand_stage is not None:
            hand_stage.Load()
            hand_cache = UsdGeom.XformCache()
            for prim in hand_stage.TraverseAll():
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                path = str(prim.GetPath())
                body = robot_body(path, link_names)
                if body is None or not body.startswith("right_"):
                    continue
                payload = mesh_payload(UsdGeom.Mesh(prim), hand_cache, prim)
                if payload is None:
                    continue
                world, faces = payload
                body_path = path
                while body_path.rsplit("/", 1)[-1] != body:
                    body_path = body_path.rsplit("/", 1)[0]
                body_world = np.asarray(
                    hand_cache.GetLocalToWorldTransform(hand_stage.GetPrimAtPath(body_path)),
                    dtype=np.float32,
                )
                relative = (
                    np.linalg.inv(body_world)
                    @ np.column_stack((world, np.ones(len(world), dtype=np.float32))).T
                ).T[:, :3]
                first = pose_matrix(first_row["link_poses"][body])
                initial_world = (
                    first @ np.column_stack((relative, np.ones(len(relative), dtype=np.float32))).T
                ).T[:, :3]
                groups.setdefault(body, []).append((initial_world, faces, f"official_hand:{path}"))
    if not any(name.startswith("right_") for name in groups):
        raise RuntimeError("USD stage did not contain Sharpa Wave01 meshes")
    if not any(name.startswith("fr3_link") for name in groups):
        raise RuntimeError("USD stage did not contain FR3 link meshes")
    payload = {
        "stage": str(stage_path),
        "groups": {key: len(value) for key, value in groups.items()},
        "mesh_count": sum(len(value) for value in groups.values()),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "usd_mesh_export.json").write_text(json.dumps(payload, indent=2) + "\n")
    return groups, app


def group_color(group, path):
    if group == "static":
        if "/Objects/" in path:
            return (0.22, 0.40, 0.60)
        return (0.42, 0.47, 0.52)
    if group == "entity:part0":
        return (0.98, 0.04, 0.03)
    if group == "entity:part1":
        return (0.04, 0.30, 0.98)
    if group == "entity:part2":
        return (0.98, 0.75, 0.02)
    if group == "entity:part3":
        return (0.08, 0.78, 0.24)
    if group.startswith("entity:"):
        return (0.55, 0.18, 0.78)
    if group.startswith("right_"):
        return (0.95, 0.30, 0.06)
    return (0.68, 0.71, 0.76)


def merge_groups(groups, first_row):
    first_links = {name: pose_matrix(pose) for name, pose in first_row["link_poses"].items()}
    first_entities = {
        name: pose_matrix(position)
        for name, position in first_row.get("entity_positions", {}).items()
    }
    merged = {}
    for group, meshes in groups.items():
        vertices = []
        faces = []
        colors = []
        offset = 0
        for points, triangles, path in meshes:
            if group in first_links:
                points_h = np.column_stack((points, np.ones(len(points), dtype=np.float32)))
                points = (np.linalg.inv(first_links[group]) @ points_h.T).T[:, :3]
            elif group.startswith("entity:"):
                entity = group.split(":", 1)[1]
                points_h = np.column_stack((points, np.ones(len(points), dtype=np.float32)))
                points = (np.linalg.inv(first_entities[entity]) @ points_h.T).T[:, :3]
            vertices.append(points)
            faces.append(triangles + offset)
            offset += len(points)
            colors.append(np.tile(group_color(group, path), (len(points), 1)))
        if vertices:
            merged[group] = {
                "vertices": np.concatenate(vertices).astype(np.float32),
                "faces": np.concatenate(faces).astype(np.int32),
                "colors": np.concatenate(colors).astype(np.float32),
            }
    return merged


def frame_geometry(merged, row):
    link_poses = row["link_poses"]
    entity_positions = row.get("entity_positions", {})
    arrays = []
    for group, data in merged.items():
        vertices = data["vertices"]
        if group in link_poses:
            matrix = pose_matrix(link_poses[group])
            vertices_h = np.column_stack((vertices, np.ones(len(vertices), dtype=np.float32)))
            vertices = (vertices_h @ matrix.T)[:, :3]
        elif group.startswith("entity:"):
            entity = group.split(":", 1)[1]
            matrix = pose_matrix(entity_positions[entity])
            vertices_h = np.column_stack((vertices, np.ones(len(vertices), dtype=np.float32)))
            vertices = (vertices_h @ matrix.T)[:, :3]
        triangles = data["faces"]
        tri_vertices = vertices[triangles].reshape(-1, 3)
        normals = np.cross(
            tri_vertices[1::3] - tri_vertices[0::3],
            tri_vertices[2::3] - tri_vertices[0::3],
        )
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(lengths, 1e-8)
        normals = np.repeat(normals, 3, axis=0)
        colors = np.repeat(data["colors"][triangles[:, 0]], 3, axis=0)
        arrays.append(np.column_stack((tri_vertices, normals, colors)).astype("f4"))
    return np.concatenate(arrays)


def sample_rows(rows):
    indices = np.rint(np.linspace(0, len(rows) - 1, FRAME_COUNT)).astype(int)
    return [rows[index] for index in indices]


def phase_times():
    if not TRACE.is_file():
        return {}
    times = {}
    for row in read_jsonl(TRACE):
        phase = row.get("phase")
        if phase in {"approach", "contact_close", "lift", "hold"} and phase not in times:
            times[phase] = float(row["sim_time_s"])
    return times


def nearest_row(rows, time_s):
    return min(rows, key=lambda row: abs(float(row["sim_time_s"]) - time_s))


def draw_hud(image, row, phase, dz):
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    draw.rectangle((0, 0, WIDTH, 38), fill=(5, 8, 14))
    text = f"RUABench W-U15-DEX | {phase} | t={float(row['sim_time_s']):.2f}s | dz={dz:+.3f}m"
    draw.text((14, 9), text, fill=(242, 246, 250), font=bold)
    draw.text((18, HEIGHT - 30), "GLOBAL 3D USD MESH", fill=(230, 235, 242), font=font)
    draw.text((PANEL_WIDTH + 18, HEIGHT - 30), "GRASP CLOSE 3D USD MESH", fill=(230, 235, 242), font=font)
    draw.line((PANEL_WIDTH, 0, PANEL_WIDTH, HEIGHT), fill=(150, 160, 180), width=2)
    return image


def render_panel(ctx, framebuffer, program, packed, camera):
    homogeneous = np.column_stack((packed[:, :3], np.ones(len(packed), dtype=np.float32)))
    clip = (camera @ homogeneous.T).T
    clip[:, :3] /= np.maximum(np.abs(clip[:, 3:4]), 1e-8)
    panel_packed = packed.copy()
    panel_packed[:, :3] = clip[:, :3]
    vbo = ctx.buffer(panel_packed.tobytes())
    vao = ctx.simple_vertex_array(program, vbo, "position", "normal", "color")
    framebuffer.use()
    framebuffer.clear(0.025, 0.040, 0.065, 1.0, depth=1.0)
    vao.render(moderngl.TRIANGLES)
    image = Image.frombytes(
        "RGB",
        (PANEL_WIDTH, HEIGHT),
        framebuffer.read(components=3, alignment=1),
    ).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    vao.release()
    vbo.release()
    return image


def render_frame(ctx, framebuffer, program, packed, cameras, row, z0, phase):
    left = render_panel(ctx, framebuffer, program, packed, cameras[0])
    right = render_panel(ctx, framebuffer, program, packed, cameras[1])
    image = Image.new("RGB", (WIDTH, HEIGHT))
    image.paste(left, (0, 0))
    image.paste(right, (PANEL_WIDTH, 0))
    dz = float(row["entity_positions"][TARGET_ID][2]) - z0
    return draw_hud(image, row, phase, dz)


def render(rows, merged, output):
    ctx = moderngl.create_standalone_context(backend="egl")
    ctx.enable(moderngl.DEPTH_TEST)
    framebuffer = ctx.framebuffer(
        color_attachments=[ctx.texture((PANEL_WIDTH, HEIGHT), 4)],
        depth_attachment=ctx.depth_renderbuffer((PANEL_WIDTH, HEIGHT)),
    )
    program = ctx.program(vertex_shader=VERTEX, fragment_shader=FRAGMENT)
    cameras = (
        perspective(55, PANEL_WIDTH / HEIGHT, 0.01, 10.0)
        @ look_at((0.82, -1.05, 1.30), (-0.18, -0.14, 0.86)),
        perspective(48, PANEL_WIDTH / HEIGHT, 0.01, 10.0)
        @ look_at((0.08, -0.62, 1.10), (-0.27, -0.24, 0.96)),
    )
    all_vertices = np.concatenate([data["vertices"] for data in merged.values()])
    print("geometry_bounds", all_vertices.min(axis=0).tolist(), all_vertices.max(axis=0).tolist(), flush=True)
    sampled = sample_rows(rows)
    z0 = float(rows[0]["entity_positions"][TARGET_ID][2])
    times = phase_times()
    first_lift_row = next(
        (
            row
            for row in rows
            if float(row["entity_positions"][TARGET_ID][2]) > z0 + 0.06
        ),
        nearest_row(rows, times.get("lift", 11.6)),
    )
    key_specs = {
        "grasp_01_approach.png": ("approach", times.get("approach", 3.2)),
        "grasp_02_contact.png": ("contact", times.get("contact_close", 7.6)),
        "grasp_03_lift.png": ("lift", float(first_lift_row["sim_time_s"])),
        "grasp_04_hold.png": ("hold", times.get("hold", 14.0)),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    key_rows = {name: nearest_row(rows, time_s) for name, (_, time_s) in key_specs.items()}
    for name, row in key_rows.items():
        packed = frame_geometry(merged, row)
        image = render_frame(ctx, framebuffer, program, packed, cameras, row, z0, key_specs[name][0])
        image.save(OUT_DIR / name)
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for index, row in enumerate(sampled):
            packed = frame_geometry(merged, row)
            phase = "approach"
            if float(row["sim_time_s"]) >= times.get("hold", 14.0):
                phase = "hold"
            elif float(row["sim_time_s"]) >= times.get("lift", 11.6):
                phase = "lift"
            elif float(row["sim_time_s"]) >= times.get("contact_close", 7.6):
                phase = "grasp"
            image = render_frame(ctx, framebuffer, program, packed, cameras, row, z0, phase)
            ffmpeg.stdin.write(image.tobytes())
            if index % 30 == 0:
                print(f"rendered_frame={index + 1}/{len(sampled)} sim_time_s={row['sim_time_s']}", flush=True)
    finally:
        ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        raise RuntimeError("ffmpeg failed while encoding the EGL mesh video")


def main():
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("ACCEPT_EULA", "Y")
    rows = read_trajectory()
    groups, app = launch_usd_export(STAGE, rows[0])
    try:
        merged = merge_groups(groups, rows[0])
        render(rows, merged, OUT_DIR / "ruabench_sharpa_grasp.mp4")
        print(
            json.dumps(
                {
                    "frames": FRAME_COUNT,
                    "fps": FPS,
                    "resolution": [WIDTH, HEIGHT],
                    "groups": sorted(merged),
                    "video": str(OUT_DIR / "ruabench_sharpa_grasp.mp4"),
                    "renderer": "ModernGL EGL rasterized USD Mesh geometry",
                },
                indent=2,
            )
        )
    finally:
        app.close()


if __name__ == "__main__":
    main()
