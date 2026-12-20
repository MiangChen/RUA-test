"""Render saved joint configurations on a separate MjData after validation."""

from pathlib import Path
from functools import lru_cache
import shutil
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 900
VIEW = 680
TOP = 84
FPS = 30
WHITE = "#eff6ff"
SOFT = "#a5bbce"
MINT = "#5febca"
ORANGE = "#ffae59"
INK = "#0c1927"
FONT = next(
    (
        s
        for s in [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        ]
        if Path(s).exists()
    ),
    None,
)
MONO = next(
    (
        s
        for s in [
            "/System/Library/Fonts/Menlo.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
        if Path(s).exists()
    ),
    None,
)
from scene import model_xml, shorten, R


@lru_cache(None)
def font(size, number=False):
    path = MONO if number else FONT or MONO
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size)


def label(zh, en):
    return zh if FONT else en


def view(log):
    model = mj.MjModel.from_xml_string(shorten(model_xml({}, True), log.mm))
    data = mj.MjData(model)
    release = next(
        (i for i, r in enumerate(log.rows) if r["stage"] == 8 and not r["hand_touch"]),
        len(log.rows) - 1,
    )
    return (model, data, log, release)


def zoom(model):
    eye = np.array([-0.315, -0.21, 0.083])
    z = eye - np.array([-0.103, 0.041, 0.043])
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    c = model.cam("side")
    c.pos[:] = eye
    c.quat[:] = R.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat(
        scalar_first=True
    )
    c.fovy[0] = 21


def movie(result, original, out):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Install FFmpeg for video export")
    dual = original is not None
    views = [view(original), view(result)] if dual else [view(result)]
    width = 800 * len(views)
    name = (f"75_vs_{result.mm}mm" if dual else f"{result.mm}mm") + ".mp4"
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / name),
    ]
    # One renderer per model. Replay uses a separate data object, never the simulator.
    from contextlib import ExitStack

    with ExitStack() as stack, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        renderers = [
            stack.enter_context(mj.Renderer(m, height=VIEW, width=800))
            for m, *_ in views
        ]
        dt = result.dt
        frames = round(max(len(v[2].rows) for v in views) * dt * FPS)
        for slow, count in [(False, frames), (True, 216)]:
            if slow:
                for m, *_ in views:
                    zoom(m)
            for frame in range(count):
                image = Image.new("RGB", (width, H), INK)
                draw = ImageDraw.Draw(image)

                def put(x, y, s, col=WHITE, size=24, num=False, anchor="lm"):
                    draw.text((x, y), s, font=font(size, num), fill=col, anchor=anchor)

                for j, ((m, d, log, release), renderer) in enumerate(
                    zip(views, renderers)
                ):
                    off = j * 800
                    t = (frame / (4 * FPS) - 1) if slow else frame / FPS
                    i = int(
                        np.clip(
                            round(t / dt) + (release if slow else 0),
                            0,
                            len(log.rows) - 1,
                        )
                    )
                    d.qpos[:] = log.states[i]
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera="side")
                    image.paste(Image.fromarray(renderer.render()), (off, TOP))
                    row = log.rows[i]
                    col = ORANGE if dual and j == 0 else MINT
                    put(off + 28, 42, f"{log.mm:d} mm", col, 31, True)
                    put(off + 178, 42, f"{log.mass*1000:.1f} g", SOFT, 22, True)
                    status = (
                        label("实时", "1x")
                        if not slow
                        else label("首次脱离 · 0.25×", "Release / 0.25x")
                    )
                    put(off + 365, 42, status, WHITE, 21)
                    put(
                        off + 774,
                        42,
                        f"{t:+.3f} s" if slow else f'{row["time_s"]:.2f} s',
                        col,
                        22,
                        True,
                        "rm",
                    )
                    draw.rectangle((off, TOP - 4, off + 799, TOP - 1), fill=col)
                    if row["stage"] >= 7:
                        state = label("下降", "Lowering")
                        if row["table_N"] > 0.01:
                            state = label("螺帽触桌", "Contact")
                        if i >= release:
                            state = (
                                label("再接触", "Recontact")
                                if row["hand_touch"]
                                else label("无接触", "Released")
                            )
                        if row["stage"] == 9:
                            state = (
                                label("独立站立", "Upright")
                                if row["tilt_deg"] < 8 and row["head_only"]
                                else label("倒伏", "Fallen")
                            )
                        draw.rounded_rectangle(
                            (off + 20, TOP + 20, off + 177, TOP + 65), 10, fill=INK
                        )
                        put(off + 98, TOP + 42, state, col, 22, False, "mm")
                    values = [
                        (label("偏离竖直", "Axis tilt"), f'{row["tilt_deg"]:.2f}°'),
                        (label("拇指", "Thumb"), f'{row["thumb_N"]:.2f} N'),
                        (label("食指", "Index"), f'{row["index_N"]:.2f} N'),
                        (label("中指", "Middle"), f'{row["middle_N"]:.2f} N'),
                    ]
                    for k, (key, val) in enumerate(values):
                        x = off + 28 + k * 198
                        put(x, 804, key, SOFT, 20)
                        put(x, 853, val, col if not k else WHITE, 28, True)
                if dual:
                    draw.line((799, 0, 799, H), fill="#294259", width=3)
                proc.stdin.write(image.tobytes())
                if frame % 120 == 0:
                    print("frame", frame, slow, flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video export failed")
    print(out / name)
