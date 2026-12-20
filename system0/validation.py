"""Read-only 500 Hz telemetry and offline acceptance checks."""

import hashlib, json, csv
from pathlib import Path
import mujoco as mj
import numpy as np
from scene import G1, BOLT_URDF, JOINTS
from scipy.spatial.transform import Rotation


class Recorder:
    def __init__(self, m, d, mm):
        self.mm = mm
        self.dt = m.opt.timestep
        self.states = [d.qpos.copy()]
        self.rows = []
        self.head = m.geom("head").id
        self.table = m.geom("table").id
        self.body = m.body("bolt").id
        self.mass = m.body_mass[self.body]
        self.com = m.body_ipos[self.body, 2]
        assert m.neq == 0 and m.njnt == 45 and m.nu == 44 and m.jnt_dofadr[-1] == 44
        expected = (
            list(G1.joints)
            + ["right_" + name for name in JOINTS]
            + [n for n, _ in G1.hold]
        )
        assert [m.joint(i).name for i in range(44)] == expected
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(44))
        assert (
            m.body_gravcomp[self.body] == 0 and m.jnt_type[-1] == mj.mjtJoint.mjJNT_FREE
        )
        assert m.geom_conaffinity[self.table] == 6, (
            "Table must collide with both hand (2) and bolt (4)"
        )
        self.wrist = m.body(G1.wrist).id
        self.vertices = np.array(
            [
                list(map(float, s.split()[1:]))
                for s in BOLT_URDF.with_suffix(".obj").read_text().splitlines()
                if s.startswith("v ")
            ]
        )
        self.start_omega = 0.0

    def __call__(self, backend):
        d, m = backend.data, backend.model
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
        p = d.xpos[self.body]
        R = d.xmat[self.body].reshape(3, 3)
        u = R[:, 2]
        z = u[2]
        tilt = np.degrees(np.arccos(np.clip(z, -1, 1)))
        bottom = p[2] + min(
            (self.vertices @ R[2]).min(),
            min(0.014 * z, self.mm * 0.001 * z) - 0.008 * np.linalg.norm(R[2, :2]),
        )
        other = False
        support = 0.0
        hand = False
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if m.geom_bodyid[b] == self.body:
                a, b = b, a
            if m.geom_bodyid[a] != self.body:
                continue
            if b == self.table and a == self.head:
                force = np.empty(6)
                mj.mj_contactForce(m, d, i, force)
                support += force[0]
            else:
                other = True
            if m.geom_contype[b] == 2:
                hand = True
        self.rows.append(
            dict(
                time_s=len(self.rows) * self.dt,
                stage=self.stage,
                tilt_deg=tilt,
                clearance_mm=bottom * 1000,
                x_mm=p[0] * 1000,
                y_mm=p[1] * 1000,
                z_mm=p[2] * 1000,
                omega_rad_s=self.start_omega,
                thumb_N=float(np.sum(backend.finger_normal_forces[0])),
                index_N=float(np.sum(backend.finger_normal_forces[1])),
                middle_N=float(np.sum(backend.finger_normal_forces[2])),
                max_fraction=float(
                    np.max(
                        np.sum(backend.finger_normal_forces[:3], axis=1)
                        / np.maximum(getattr(backend, "_active_max_force", np.full(3, 2.0)), 1e-6)
                    )
                ),
                hand_z_N=0.0,
                table_N=support,
                hand_touch=hand,
                head_only=support > 0 and not other,
                tcp_mm=d.site_xpos[m.site("pinch_tcp").id, 2] * 1000,
            )
        )
        self.states.append(d.qpos.copy())
        self.start_omega = np.linalg.norm(d.qvel[-3:])

    def score(self, dest, observation_s):
        # Label the observation window only after control has finished.
        for row in self.rows[-round(observation_s / self.dt):]:
            row["stage"] = 9

        def stage(i):
            return [r for r in self.rows if r["stage"] == i]

        lift = stage(4)
        swing = stage(5)
        # Angular speed is simulator ground truth, used only for offline scoring.
        swing_tail = swing[-round(0.18 / self.dt):]
        peak_omega = max(r["omega_rad_s"] for r in swing_tail)
        hold = stage(9)
        land = stage(7)
        off = next((r for r in stage(8) if not r["hand_touch"]), None)
        last_touch = max(
            (i for i, r in enumerate(self.rows) if r["hand_touch"]), default=-1
        )
        separated = (
            self.rows[last_touch + 1] if last_touch + 1 < len(self.rows) else None
        )
        touch = next((r for r in land if r["table_N"] > 0.01), None)
        gap = [r for r in swing if min(r["thumb_N"], r["index_N"]) == 0]
        end = self.states[-1]
        final = np.degrees(
            np.arccos(
                np.clip(
                    Rotation.from_quat(end[-4:], scalar_first=True).as_matrix()[2, 2],
                    -1,
                    1,
                )
            )
        )
        peak = max(r["tilt_deg"] for r in hold)
        supported = sum(bool(r["head_only"]) for r in hold)
        clear = min(r["clearance_mm"] for r in lift[-50:])
        checks = dict(
            lift=bool(clear > 100
            and all(min(r["thumb_N"], r["index_N"], r["middle_N"]) > 0 for r in lift)),
            pivot=bool(swing[-1]["tilt_deg"] < 12
            and peak_omega < 0.15
            and not any(r["middle_N"] for r in swing_tail)),
            stand=bool(supported == len(hold)
            and len(hold) * self.dt >= 1.5
            and peak < 8
            and final < 8
            and not any(r["hand_touch"] for r in hold)),
        )
        return dict(
            length_mm=self.mm,
            mass_g=float(self.mass * 1000),
            com_mm=float(self.com * 1000),
            dt=float(self.dt),
            version=mj.__version__,
            controller_sha256=hashlib.sha256(
                Path(__file__).with_name("system0.py").read_bytes()
                + Path(__file__).with_name("backend.py").read_bytes()
            ).hexdigest(),
            lift_clearance_mm=float(clear),
            lift_tilt_deg=float(lift[-1]["tilt_deg"]),
            pivot_deg=float(swing[-1]["tilt_deg"]),
            pivot_tail_peak_rad_s=float(peak_omega),
            pivot_zero_force_steps=int(len(gap)),
            force_ratio_peak=float(max(r["max_fraction"] for r in self.rows)),
            landing_stop=bool(self.stop),
            contact_s=float(touch["time_s"]) if touch else None,
            contact_deg=float(touch["tilt_deg"]) if touch else None,
            release_s=float(off["time_s"]) if off else None,
            release_deg=float(off["tilt_deg"]) if off else None,
            last_separation_s=float(separated["time_s"]) if separated else None,
            last_separation_deg=float(separated["tilt_deg"]) if separated else None,
            hold_s=float(len(hold) * self.dt),
            head_only_steps=int(supported),
            hold_peak_deg=float(peak),
            final_deg=float(final),
            xy_error_mm=float(np.linalg.norm(end[-7:-5] - dest) * 1000),
            checks=checks,
        )

    def save(self, out, dest, observation_s, stem=None, quiet=False):
        result = self.score(dest, observation_s)
        out.mkdir(parents=True, exist_ok=True)
        path_stem = out / (stem if stem is not None else f"{self.mm}mm")
        with path_stem.with_suffix(".csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.rows[0]))
            w.writeheader()
            w.writerows(self.rows)
        text = json.dumps(result, indent=2, default=lambda v: v.item(), allow_nan=False)
        if not quiet:
            print(text, flush=True)
        path_stem.with_suffix(".json").write_text(text + "\n")
        return result
