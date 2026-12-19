"""Plot measured Stage 13 telemetry and compare the matched fixed runs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    results = Path(__file__).resolve().parents[1] / 'results'
    closed, opened = [json.loads((results / f'g1_ryh5_inhand_{suffix}.json').read_text())
                      for suffix in ('fixed_5', 'open_loop')]
    assert closed['seed'] == opened['seed'] == 7 and not closed['randomize'] and not opened['randomize']
    control, baseline = closed['episodes'][0], opened['episodes'][0]
    assert not control['open_loop'] and baseline['open_loop']
    for key in ('offset_xy_m', 'yaw_deg', 'friction_scales', 'mass_kg', 'initial_tilt_deg', 'max_lift_height_m'):
        assert control[key] == baseline[key], key
    comparison = dict(seed=7, closed_loop=control, open_loop=baseline,
                      tilt_reduction_deg=baseline['reorient_end_tilt_deg'] - control['reorient_end_tilt_deg'])
    (results / 'g1_ryh5_inhand_ablation.json').write_text(json.dumps(comparison, indent=2) + '\n')
    data = np.load(results / 'g1_ryh5_inhand_audit/trace_7_0.npz')
    time = (1 + np.arange(len(data['stage']))) / 120
    pivot = data['stage'] == 'REORIENT'
    figure, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, layout='constrained')
    figure.suptitle('G1 / RY-H5   •   Gravity pivot   |   Fixed pose, seed 7   |   120 Hz', fontsize=17)
    angle, force, command = axes
    angle.plot(time, data['tilt'], label='Bolt tilt')
    measured = np.isin(data['stage'], ['LIFT', 'REORIENT', 'PLACE', 'RELEASE'])
    angle.plot(time[measured], data['rotation'][measured], color='#c23c32', label='Wrist vs end of grasp')
    angle.set_ylabel('Angle (deg)')
    for index, name in enumerate(('Thumb', 'Index', 'Middle')):
        force.plot(time, data['force'][:, index], label=name, lw=1.3)
    target = data['target'][pivot]
    force.fill_between(time[pivot], target-.15, target+.15, color='black', alpha=.35, label='Control window')
    force.set_ylabel('Contact force (N)')
    for index, name in enumerate(('Thumb rotation', 'Thumb bend', 'Index', 'Middle', 'Ring', 'Pinky')):
        command.plot(time, data['channels'][:, index], label=name)
    command.set_ylabel('Normalized command')
    command.set_xlabel('Time (s)')
    for panel in axes:
        panel.axvspan(time[pivot][0], time[pivot][-1], color='#dff1eb', zorder=-2)
        panel.grid(alpha=.18)
        panel.legend(loc='upper right', ncol=3, fontsize=9)
        panel.set_xlim(0, time[-1])
    for stage in dict.fromkeys(data['stage']):
        center = time[data['stage'] == stage].mean()
        angle.text(center, 1.03, stage.replace('_', ' '), ha='center', fontsize=9, transform=angle.get_xaxis_transform())
    figure.savefig(results / 'g1_ryh5_inhand_forces.png', dpi=160)


if __name__ == '__main__':
    main()
