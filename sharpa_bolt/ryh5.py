"""RY-H5 normalized actuator feedback to vendor joint order."""
import numpy as np

JOINTS = tuple(f'{letter}joint{digit}{segment}' for digit, letter in enumerate('mszwx', 1) for segment in (1, 2, 3))
IP = (-3.165836419625452e-10, 3.375077694073263e-8, 1.4226203416690038e-5, .0008700587110865065, .7415826805031832, .0009504681330759783)
CURVES = ((2.608695451123226e-7, -3.767378659478008e-5, .0021938467825287455, -.0750460170208145, 2.6149131794980787, .07229526876532712),
          IP, IP, (-8.718365564212979e-10, 2.7020810946574795e-7, -1.8913072951744384e-5, -.0037483684585433263, 1.4069374583000513, .004368415527925759), IP)


def ry_h5_6ch_to_15j(channels):
    values = np.asarray(channels, dtype=float)
    if values.shape[-1:] != (6,) or not np.isfinite(values).all():
        raise ValueError('Expected six finite H5 channels')
    degrees = values * [135, 45, 90, 90, 90, 90]
    targets = [degrees[..., 0]]
    for index, curve in enumerate(CURVES, 1):
        bend = degrees[..., index]
        targets.extend((bend, np.polyval(curve, bend)))
        if index > 1:
            targets.append(bend)
    return np.clip(np.deg2rad(np.stack(targets, axis=-1)), 0, [2.27, .785, .913] + [1.57, 1.82, .81]*4)
