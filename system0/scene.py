"""Compile RUA's URDFs in memory. No copied or substituted robot geometry."""

from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sharpa_bolt.assets import ARMS, BOLT_URDF, BOLT_SPEC, flat_bolt_pose
from sharpa_bolt.ryh5 import JOINTS, ry_h5_6ch_to_15j

G1 = ARMS["g1_ryh5"]
sub = ET.SubElement


def fmt(a):
    return " ".join(f"{v:.15g}" for v in np.ravel(a))


def vec(a):
    return np.fromstring(a, sep=" ")


def quat(r):
    return fmt(r.as_quat(scalar_first=True))


def tf(e):
    o = e.find("origin")
    return dict(
        pos=o.get("xyz"), quat=quat(R.from_euler("xyz", vec(o.get("rpy", "0 0 0"))))
    )


def inertia(body, link):
    i = link.find("inertial")
    if i is None:
        return
    if float(i.find("mass").get("value")) == 0:
        sub(body, "inertial", pos="0 0 0", mass="1e-8", diaginertia="1e-12 1e-12 1e-12")
        return
    a = i.find("inertia")
    assert i.find("origin").get("rpy", "0 0 0") == "0 0 0"
    sub(
        body,
        "inertial",
        pos=i.find("origin").get("xyz"),
        mass=i.find("mass").get("value"),
        fullinertia=" ".join(
            a.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
        ),
    )


def geometry(asset, body, e, base, **kw):
    g = e.find("geometry")[0]
    if g.tag == "mesh":
        path = base / g.get("filename")
        name = path.stem
        if asset.find(f'mesh[@name="{name}"]') is None:
            sub(asset, "mesh", name=name, file=str(path))
        kw.update(type="mesh", mesh=name)
    elif g.tag == "box":
        kw.update(type="box", size=fmt(vec(g.get("size")) / 2))
    elif g.tag == "sphere":
        kw.update(type="sphere", size=g.get("radius"))
    else:
        assert g.tag == "cylinder"
        kw.update(
            type="cylinder",
            size=fmt([float(g.get("radius")), float(g.get("length")) / 2]),
        )
    sub(body, "geom", **tf(e), **kw)


def model_xml(points, visual=True, bolt_xy=(-0.043, 0.0), bolt_yaw=0.0):
    root = ET.Element("mujoco", model="RUA G1 + RY-H5")
    sub(root, "compiler", angle="radian", autolimits="true")
    sub(
        root,
        "option",
        timestep=".002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="5",
        iterations="60",
        tolerance="1e-10",
        ccd_tolerance="1e-10",
    )
    sub(root, "statistic", center="0 .3 .15", extent="1.55")
    vis = sub(root, "visual")
    sub(vis, "global", offwidth="1600", offheight="900")
    sub(vis, "map", znear=".002")
    sub(vis, "headlight", ambient=".52 .55 .59", diffuse=".36 .36 .36")
    sub(vis, "quality", shadowsize="2048")
    sub(sub(root, "default"), "geom", contype="0", conaffinity="0", density="0")
    asset = sub(root, "asset")
    sub(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".04 .08 .14",
        rgb2=".23 .31 .4",
        width="512",
        height="512",
    )
    world = sub(root, "worldbody")
    act = sub(root, "actuator")
    urdf = ET.parse(G1.urdf)
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = sorted(urdf.findall("joint"), key=lambda j: "arm_l" in j.get("name"))

    def add(body, n, j=None):
        l = links[n]
        if j is not None and j.get("type") == "revolute":
            name = j.get("name")
            hand = name.startswith(("left", "right"))
            lim = j.find("limit")
            sub(
                body,
                "joint",
                name=name,
                axis=j.find("axis").get("xyz"),
                range=lim.get("lower") + " " + lim.get("upper"),
                armature=".00013" if hand else ".012",
                damping=".15" if hand else "0",
            )
            lower, upper = lim.get("lower"), lim.get("upper")
            effort = lim.get("effort")
            if hand:
                sub(
                    act,
                    "position",
                    name=name,
                    joint=name,
                    kp="8",
                    kv="0.5",
                    ctrlrange=f"{lower} {upper}",
                    forcelimited="true",
                    forcerange=f"-{effort} {effort}",
                )
            else:
                sub(
                    act,
                    "position",
                    name=name,
                    joint=name,
                    kp="3000",
                    kv="100",
                    ctrlrange=f"{lower} {upper}",
                    forcelimited="true",
                    forcerange=f"-{effort} {effort}",
                )
        inertia(body, l)
        if visual:
            for e in l.findall("visual"):
                geometry(
                    asset,
                    body,
                    e,
                    G1.urdf.parent,
                    rgba=e.find("material/color").get("rgba"),
                )
        for e in l.findall("collision"):
            geometry(
                asset,
                body,
                e,
                G1.urdf.parent,
                name=n,
                rgba="0 0 0 0",
                contype="2",
                conaffinity="5",
                priority="2",
                condim="4",
                friction="1.05 .0011 .00005",
                solref=".008 2",
                solimp=".86 .995 .00055",
            )
        for child in joints:
            if child.find("parent").get("link") == n:
                key = child.find("child").get("link")
                add(sub(body, "body", name=key, **tf(child)), key, child)

    add(
        sub(
            world,
            "body",
            name="base_link",
            pos=fmt(G1.base),
            quat=quat(R.from_euler("z", G1.yaw)),
        ),
        "base_link",
    )
    sub(
        world.find('.//body[@name="right_H5"]'),
        "site",
        name="pinch_tcp",
        pos=".058 .03 .128",
        quat=".5 .5 .5 .5",
        rgba="0 0 0 0",
        size=".001",
    )
    sub(
        world,
        "geom",
        name="table",
        type="box",
        size=".45 .35 .02",
        pos="0 0 -.02",
        rgba=".22 .29 .37 1",
        contype="1",
        conaffinity="6",
        friction=".80 .0002 .00002",
        solref=".006 1",
        solimp=".96 .995 .0006",
    )
    sub(world, "geom", type="plane", size="3 3 .1", pos="0 0 -.91", rgba=".11 .15 .2 1")
    for i in (-1, 1):
        for k in (-1, 1):
            sub(
                world,
                "geom",
                type="box",
                size=".022 .022 .435",
                pos=fmt([i * 0.4, k * 0.30, -0.475]),
                rgba=".15 .18 .23 1",
            )
    pose = flat_bolt_pose(bolt_xy[0], bolt_xy[1], 0.0, yaw=bolt_yaw)
    b = sub(world, "body", name="bolt", pos=fmt(pose[:3]), quat=fmt(pose[3:]))
    sub(b, "freejoint", name="free")
    l = ET.parse(BOLT_URDF).find("link")
    inertia(b, l)
    for e, v in zip(l.findall("collision"), l.findall("visual"), strict=True):
        geometry(
            asset,
            b,
            e,
            BOLT_URDF.parent,
            name=v.find("material").get("name"),
            rgba=v.find("material/color").get("rgba"),
            contype="4",
            conaffinity="3",
            friction="1.5 .0001 .00001",
            solref=".006 1",
            solimp=".96 .995 .0006",
        )
    for (key, p), col in zip(
        points.items(), ["1 .27 .12 1", ".35 .62 1 1", ".1 .96 .71 1", "1 .8 .17 1"]
    ):
        sub(world, "site", name=key, pos=fmt(p), size=".0026", rgba=col)
    sub(
        world,
        "light",
        pos="-.3 -.6 1.4",
        dir=".25 .4 -1",
        diffuse=".65 .62 .62",
        specular=".3 .3 .3",
    )
    sub(
        world,
        "light",
        pos=".4 .6 1.3",
        dir="-.2 -.4 -1",
        castshadow="false",
        diffuse=".26 .33 .41",
    )
    for name, eye, target, fovy in [
        ("overview", [-1.25, -1.18, 0.68], [0.08, 0.37, 0.0], 48),
        ("side", [-0.085, -0.50, 0.125], [-0.05, 0, 0.104], 29),
    ]:
        z = np.subtract(eye, target)
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        sub(
            world,
            "camera",
            name=name,
            pos=fmt(eye),
            xyaxes=fmt([x, np.cross(z, x)]),
            fovy=str(fovy),
        )
    # Mount the three calibrated onboard cameras from cameras.json (head + left/right wrists).
    cam_file = G1.urdf.parent / "cameras.json"
    if cam_file.exists():
        cam_cfg = json.loads(cam_file.read_text())
        for key, cam_name in (
            ("head", "head_cam"),
            ("left", "left_wrist_cam"),
            ("right", "right_wrist_cam"),
        ):
            spec = cam_cfg.get(key)
            if not spec:
                continue
            parent_body = world.find(f'.//body[@name="{spec["parent"]}"]')
            if parent_body is None:
                continue
            sub(
                parent_body,
                "camera",
                name=cam_name,
                pos=fmt(spec["center_m"]),
                xyaxes=fmt(spec["mujoco_xyaxes"]),
                fovy=f'{float(spec["fovy_deg"]):.6f}',
            )
    return ET.tostring(root, encoding="unicode")


def configure(m, T, hand_channels):
    """Place the arm at an explicit task grasp pose without changing hardware TCP geometry."""
    d = mj.MjData(m)
    for n, v in G1.hold:
        d.joint(n).qpos[:] = v
    hand_channels = np.asarray(hand_channels, dtype=float)
    if hand_channels.shape != (6,) or not np.isfinite(hand_channels).all():
        raise ValueError("Expected six finite hand channels")
    d.qpos[7:22] = ry_h5_6ch_to_15j(hand_channels)

    def loss(q):
        d.qpos[:7] = q
        mj.mj_forward(m, d)
        site = d.site("pinch_tcp")
        return np.r_[
            site.xpos - T[:3, 3],
            R.from_matrix(site.xmat.reshape(3, 3) @ T[:3, :3].T).as_rotvec(),
            (q - G1.ready) * 1e-4,
        ]

    sol = least_squares(loss, G1.ready, max_nfev=100)
    assert np.linalg.norm(loss(sol.x)[:6]) < 1e-5, sol
    return d


def shorten(xml, mm):
    """Cut only the distal shaft. Remove the cut cylinder's mass and inertia.

    Split the original mass between a uniform head and a uniform shaft by
    matching the specified axial COM. Shift inertia to the remaining COM.
    """
    if not 48 <= mm <= 75:
        raise ValueError("Expected overall length in [48,75] mm")
    if mm == 75:
        return xml
    root = ET.fromstring(xml)
    b = root.find('.//body[@name="bolt"]')
    s = b.find('geom[@name="shaft"]')
    r, half = vec(s.get("size"))
    z = vec(s.get("pos"))[2]
    top = z + half
    bottom = z - half
    cut = top - mm * 0.001
    i = b.find("inertial")
    mass = float(i.get("mass"))
    com = vec(i.get("pos"))[2]
    shaft_mass = mass * (com - bottom / 2) / (z - bottom / 2)
    dm = shaft_mass * cut / (2 * half)
    new_m = mass - dm
    end = top - cut / 2
    new_z = (mass * com - dm * end) / new_m
    diag = vec(i.get("fullinertia"))
    diag[:2] -= (
        dm * ((3 * r * r + cut * cut) / 12 + (end - com) ** 2)
        + new_m * (new_z - com) ** 2
    )
    diag[2] -= 0.5 * dm * r * r
    i.attrib.update(mass=fmt(new_m), pos=fmt([0, 0, new_z]), fullinertia=fmt(diag))
    s.attrib.update(size=fmt([r, half - cut / 2]), pos=fmt([0, 0, z - cut / 2]))
    return ET.tostring(root, encoding="unicode")
