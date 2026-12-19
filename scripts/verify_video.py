"""Verify fixed, random and three-camera G1 recordings and extract keyframes."""

import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


RESULTS = Path(__file__).resolve().parents[1] / 'results'
FRAMES = {'01_grasp': 1.8, '02_lift': 2.8, '03_reorient': 3.7, '04_stand_hold': 9.0}


def verify(mode):
    stem = 'g1_ryh5_inhand'
    path = RESULTS / f'demo_{stem}_{mode}.mp4'
    run = json.loads(path.with_suffix('.json').read_text())
    if run.get('arm') != 'g1_ryh5':
        raise ValueError('Expected G1 with H5 hands')
    if not (run['passed'] and run['randomize'] == (mode == 'random') and len(run['episodes']) == 1
            and run['episodes'][0]['success'] and run['episodes'][0]['pivot_pass']):
        raise ValueError(f'{mode}: expected one successful episode')
    info = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-show_streams', '-show_format', '-of', 'json', path
    ]))
    stream, = info['streams']
    duration = float(info['format']['duration'])
    if (stream['codec_name'] != 'h264' or stream['pix_fmt'] != 'yuv420p' or path.stat().st_size < 100_000
            or stream['nb_read_frames'] != stream['nb_frames'] or duration < 9.6
            or (stream['width'], stream['height'], stream['avg_frame_rate']) != (1920, 1080, '30/1')):
        raise ValueError(f'Unexpected stream: {stream}')
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-xerror', '-i', path, '-vf', 'scale=320:180',
                                   '-pix_fmt', 'gray', '-f', 'rawvideo', '-'])
    if mode == '3cam':
        decoded = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 180, 320)
        for name, panel in [('head', decoded[:, 31:149, :192]), ('right', decoded[:, 19:90, 193:]),
                            ('left', decoded[:, 90:161, 193:])]:
            brightness = panel.mean(axis=(1, 2)).min()
            variance = panel.var(axis=(1, 2)).min()
            motion = np.abs(np.diff(panel.astype(float), axis=0)).mean()
            print(name, 'min mean', brightness, 'min variance', variance, 'mean motion', motion)
            if brightness < 12 or variance < 100 or (name != 'left' and motion <= 0):
                raise ValueError(f'{name}: dark, blank or static active view')
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(int(stream['nb_frames']), 180, 2, 160)[:, 27:]
    minimum = frames.mean(axis=(1, 3)).min(axis=0)
    variance = frames.var(axis=(1, 3)).min(axis=0)
    motion = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(0, 1, 3))
    if minimum.min() < 12 or variance.min() < 100 or motion.min() <= 0:
        raise ValueError(f'{mode}: dark, blank or static view')
    print(mode, 'all frames min mean', minimum, 'min variance', variance, 'mean motion', motion)
    print(mode, path.stat().st_size, 'bytes', duration, 's', stream['nb_frames'], 'frames')
    previous = None
    samples = FRAMES
    if mode != '3cam':
        samples = {'01_3finger_grasp': 1.85, '02_lift': 2.8, '03_release_1finger_pivot': 3.066,
                   '04_gravity_swing_catch': 4.6, '05_place': 6.3, '06_stand_hold': 8.9}
    for name, seconds in samples.items():
        png = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(seconds), '-i', path,
                                       '-frames:v', '1', '-f', 'image2pipe', '-c:v', 'png', '-'])
        pixels = np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=np.float32)
        views = np.stack(np.hsplit(pixels[160:], 2))
        means = views.mean(axis=(1, 2))
        variances = views.var(axis=(1, 2))
        if means.min() < 12 or variances.min() < 100:
            raise ValueError(f'{name}: dark or blank view')
        change = None if previous is None else np.abs(views - previous).mean(axis=(1, 2))
        if previous is not None and mode != '3cam':
            work_area = np.s_[0, 140:440, 400:760]
            change[0] = np.abs(views[work_area] - previous[work_area]).mean()
            print(name, 'overview motion measured in hand/bolt ROI')
        if change is not None and change.min() < .5:
            raise ValueError(f'{name}: static view')
        print(name, 'mean', means, 'variance', variances, 'motion', change)
        previous = views
        if mode in ('fixed', '3cam'):
            directory = RESULTS / ('keyframes_' + stem + ('_3cam' if mode == '3cam' else ''))
            directory.mkdir(exist_ok=True)
            (directory / f'{name}.png').write_bytes(png)


if __name__ == '__main__':
    for mode in ('fixed', 'random', '3cam'):
        verify(mode)
