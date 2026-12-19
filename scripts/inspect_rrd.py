"""Extract episode 12181 with Rerun 0.23.3, preserving each entity's own clock."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rerun.dataframe as dataframe
from scipy.spatial.transform import Rotation

SOURCE = Path('/home/ubuntu/Downloads/episode_12181.rrd')
OUT = Path(__file__).resolve().parents[1] / 'results/rrd_analysis'


def stats(values):
    return {key: value.tolist() for key, value in dict(
        initial=values[0], min=values.min(0), max=values.max(0), mean=values.mean(0),
        std=values.std(0), span=np.ptp(values, axis=0), median=np.median(values, axis=0)).items()}


def clock(times):
    duration = int(times.max() - times.min()) / 1e9
    return dict(count=len(times), unique=len(np.unique(times)), start_ns=int(times.min()),
                end_ns=int(times.max()), seconds=duration, hz=(len(times)-1)/duration if duration else None)


def scan(recording=None):
    (OUT / 'frames').mkdir(parents=True, exist_ok=True)
    recording = recording or dataframe.load_recording(str(SOURCE))
    entities, arrays, timelines = {}, {}, {}
    with SOURCE.open('rb') as stream:
        header = stream.read(12).hex()
        stream.seek(0)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    summary = dict(source=str(SOURCE), bytes=SOURCE.stat().st_size, sha256=digest, header=header,
                   application=recording.application_id(), recording=recording.recording_id(),
                   entities=entities, timelines={}, transforms='parent_from_entity; homogeneous column vectors; no inferred edges')
    for column in recording.schema().component_columns():
        entry = entities.setdefault(column.entity_path, dict(static=column.is_static, components=[]))
        entry['components'].append(column.component_name)
    summary['tree'] = {}
    for path, entry in entities.items():
        node = summary['tree']
        for segment in path.strip('/').split('/'):
            node = node.setdefault(segment, {})
        view = recording.view(index='log_tick', contents=path)
        reader = view.select_static() if entry['static'] else view.select()
        table = reader.read_all().combine_chunks()
        entry['types'] = {field.name: str(field.type) for field in table.schema}
        if entry['static']:
            data = table.to_pydict()
            if path.startswith('/metadata/'):
                text = data[path+':Text'][0][0]
                data = json.loads(text.split('```json')[1].split('```')[0])
                data.pop('user_id', None)
                data['episode_id'] = text.split('episode_id: ')[1].splitlines()[0]
                data['omitted'] = 'user_id, hostname, request URL and upload diagnostics'
            entry['data'] = data
            continue
        times = table['timestamp'].cast('int64').to_numpy()
        order = np.argsort(times, kind='stable')
        times = times[order]
        entry.update(clock(times))
        for name in ('timestamp', 'log_time', 'log_tick'):
            values = table[name].cast('int64').to_numpy()[order]
            timelines.setdefault(name, []).append(values)
            arrays[path+'/'+name] = values
        fields = {name.split(':')[-1]: table[name].chunk(0) for name in table.column_names if ':' in name}
        for field in fields.values():
            assert not field.null_count and np.all(field.value_lengths().to_numpy() == 1), path
        if 'Blob' in fields:
            entry['media'] = sorted(set(fields['MediaType'].values.to_pylist()))
            entry['frames'] = []
            for index in np.rint(np.linspace(0, len(times)-1, 6)).astype(int):
                blob = fields['Blob'].values[int(order[index])].values.to_numpy().tobytes()
                image = Image.open(io.BytesIO(blob))
                filename = f'{path.split("/")[-1]}_{index:04d}_{times[index]}.png'
                image.save(OUT / 'frames' / filename)
                entry['frames'].append(dict(file=filename, size=image.size, mode=image.mode))
            continue
        for name, field in fields.items():
            flat = field.values if name in ('Scalar', 'AxisLength') else field.values.flatten()
            values = flat.to_numpy().reshape(len(times), -1)[order].astype(float)
            if values.shape[1] == 1:
                values = values[:, 0]
            arrays[path+'/'+name] = values
            entry[name] = stats(values)
            if name == 'Scalar' and ('arm_joint' in path and '/position/' in path or 'joint_body_pitch' in path):
                entry['degrees_assuming_rad'] = stats(np.rad2deg(values))
        if 'RotationQuat' in fields:
            rotation = Rotation.from_quat(arrays[path+'/RotationQuat'])
            entry['xyz_euler_deg'] = stats(rotation.as_euler('xyz', degrees=True))
            entry['relative_to_start_deg'] = stats(np.rad2deg((rotation[0].inv()*rotation).magnitude()))
            matrices = np.tile(np.eye(4), (len(times), 1, 1))
            matrices[:, :3, :3] = rotation.as_matrix()
            matrices[:, :3, 3] = arrays[path+'/Translation3D']
            arrays[path+'/matrix'] = matrices
        if 'Position3D' in fields:
            points = arrays[path+'/Position3D']
            entry['bbox_size'] = np.ptp(points, axis=0).tolist()
            entry['points_per_row'] = 1
    for name, parts in timelines.items():
        unique = np.unique(np.concatenate(parts))
        summary['timelines'][name] = clock(unique) if name != 'log_tick' else dict(
            first=int(unique[0]), last=int(unique[-1]), count=len(unique))
    for path, entry in entities.items():
        if 'Position3D' in entry:
            peer = path.removeprefix('/trajectories')
            entry['same_samples_as_translation'] = bool(
                np.array_equal(arrays[path+'/timestamp'], arrays[peer+'/timestamp']) and
                np.array_equal(arrays[path+'/Position3D'], arrays[peer+'/Translation3D']))
    summary['entity_count'] = len(entities)
    summary['component_columns'] = sum(len(entry['components']) for entry in entities.values())
    np.savez_compressed(OUT/'streams.npz', **arrays)
    (OUT/'rrd_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    scan()
    from rrd_fit import analyze
    analyze(OUT)
