"""Measured toolbox contacts and display selection."""

import re

import numpy as np

from .bridge import MissingCapability


def configure_drop_support_contacts(world, *, offset=(0.0, 0.0, 0.0)):
    """Append named static contact filters, never alter geometry/collision flags.

    Called after scene construction and before physics/sensor initialization.
    Existing finger, box and delivery-pad indices remain exactly unchanged.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    obj = world.scene.objects["wrench"]
    if obj.contact is None:
        raise MissingCapability("drop monitoring requires real contact sensor")
    stage = world.sim.stage
    ns = getattr(world, "namespace", "/World") or "/World"
    table = []
    seen_paths = set()
    candidate_roots = [
        f"{ns}/Static/Workcell/table_slab",
        f"{ns}/Static/Workcell/TableSupport",
        f"{ns}/Workcell/table_slab",
        f"{ns}/Workcell/TableSupport",
    ]
    if ns == "/World":
        candidate_roots.extend(
            [
                "/World/Workcell/table_slab",
                "/World/Workcell/TableSupport",
            ]
        )
    for root_path in candidate_roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            continue
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            p_str = str(prim.GetPath())
            if (
                p_str not in seen_paths
                and prim.IsA(UsdGeom.Cube)
                and prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            ):
                seen_paths.add(p_str)
                table.append(prim)
    belt = stage.GetPrimAtPath(f"{ns}/Static/Workcell/conveyor/root/transport_surface")
    if not belt.IsValid():
        belt = stage.GetPrimAtPath(f"{ns}/Workcell/conveyor/root/transport_surface")
    if not belt.IsValid() and ns == "/World":
        belt = stage.GetPrimAtPath("/World/Workcell/conveyor/root/transport_surface")
    if not table or not belt.IsA(UsdGeom.Cube) or not belt.HasAPI(UsdPhysics.CollisionAPI):
        raise MissingCapability("verified table and belt support colliders are absent")
    cache = UsdGeom.XformCache()
    surfaces = []
    paths = list(obj.contact.cfg.filter_prim_paths_expr)
    groups = dict(obj.support_filter_indices)
    names = list(obj.support_names)
    for name, prim in [(f"workbench_{i}", v) for i, v in enumerate(table)] + [("conveyor", belt)]:
        matrix = cache.GetLocalToWorldTransform(prim)
        axes = np.array(
            [
                tuple(matrix.TransformDir(Gf.Vec3d(*(1 if j == i else 0 for j in range(3)))))
                for i in range(3)
            ]
        )
        scale = np.linalg.norm(axes, axis=1)
        rot = (axes / scale[:, None]).T
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) or rot[2, 2] < 0.999999:
            raise MissingCapability("drop support must be a horizontal unskewed physical slab")
        half = scale * float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        path = str(prim.GetPath())
        filter_path = (
            re.sub(r"/env_\d+/", "/env_.*/", path)
            if "/env_.*/" in obj.contact.cfg.prim_path
            else path
        )
        if filter_path not in paths:
            paths.append(filter_path)
        groups[name] = (paths.index(filter_path),)
        if name not in names:
            names.append(name)
        surfaces.append(
            {
                "name": name,
                "paths": [path],
                "position": [
                    float(matrix.Transform(Gf.Vec3d(0))[0]) - float(offset[0]),
                    float(matrix.Transform(Gf.Vec3d(0))[1]) - float(offset[1]),
                    float(matrix.Transform(Gf.Vec3d(0))[2]) - float(offset[2]),
                ],
                "rotation": rot.tolist(),
                "half_size": half.tolist(),
                "top_local_z_m": float(half[2]),
                "velocity": [
                    0.0,
                    float(world.scene.objects["conveyor"].spec.parameters["speed_m_s"])
                    if name == "conveyor"
                    else 0.0,
                    0.0,
                ],
            }
        )
    obj.contact.cfg.filter_prim_paths_expr = paths
    obj.support_filter_indices = groups
    obj.support_names = tuple(names)
    return {
        "surfaces": surfaces,
        "filter_paths": paths,
        "filter_indices": groups,
        "source": "named PhysX contact sensor filters on unchanged actual USD colliders",
    }


def select_tool_display(stage, target, *, namespace="/World"):
    """Show the requested tool on the workcell monitor when the scene has one."""
    display = stage.GetPrimAtPath(f"{namespace}/ToolTargetDisplay/Asset")
    if not display.IsValid():
        display = stage.GetPrimAtPath("/World/ToolTargetDisplay/Asset")
    if display:
        pages = display.GetVariantSet("targetTool")
        if target not in pages.GetVariantNames() or not pages.SetVariantSelection(target):
            raise ValueError(f"no monitor image for requested tool {target!r}")
