"""Blender 5.3 procedural hard-surface & rigged GLB generator for Bird Striker.

Run via:
    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python tools/generate_blender_birds.py
"""

from __future__ import annotations

import math
import os
import sys

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "models")
)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.actions):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def make_material(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.35,
    emission_rgba: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_rgba is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def create_mesh_object(name: str, bm: bmesh.types.BMesh, materials: list[bpy.types.Material], smooth: bool = True) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in materials:
        obj.data.materials.append(m)
    if smooth:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    return obj


def add_subsurf(obj: bpy.types.Object, levels: int = 2):
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels


def apply_modifiers(obj: bpy.types.Object):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def palette_for_bird(bird_id: str) -> dict[str, bpy.types.Material]:
    if bird_id == "eagle":
        return {
            "dorsal": make_material("dorsal", (0.14, 0.12, 0.12, 1.0), metallic=0.45, roughness=0.36),
            "chest": make_material("chest", (0.86, 0.80, 0.68, 1.0), metallic=0.18, roughness=0.40),
            "accent": make_material("accent", (0.88, 0.62, 0.18, 1.0), metallic=0.72, roughness=0.26),
            "dark": make_material("dark", (0.09, 0.10, 0.13, 1.0), metallic=0.75, roughness=0.30),
            "beak": make_material("beak", (0.94, 0.68, 0.14, 1.0), metallic=0.35, roughness=0.25),
            "eye": make_material(
                "eye",
                (1.0, 0.72, 0.12, 1.0),
                metallic=0.05,
                roughness=0.10,
                emission_rgba=(1.0, 0.72, 0.12, 1.0),
                emission_strength=3.5,
            ),
            "led": make_material(
                "led",
                (1.0, 0.72, 0.18, 1.0),
                metallic=0.0,
                roughness=0.15,
                emission_rgba=(1.0, 0.72, 0.18, 1.0),
                emission_strength=2.8,
            ),
        }
    if bird_id == "swallow":
        return {
            "dorsal": make_material("dorsal", (0.07, 0.22, 0.56, 1.0), metallic=0.55, roughness=0.26),
            "chest": make_material("chest", (0.94, 0.96, 1.00, 1.0), metallic=0.22, roughness=0.30),
            "accent": make_material("accent", (0.82, 0.24, 0.12, 1.0), metallic=0.30, roughness=0.35),
            "dark": make_material("dark", (0.08, 0.10, 0.15, 1.0), metallic=0.75, roughness=0.26),
            "beak": make_material("beak", (0.12, 0.14, 0.18, 1.0), metallic=0.65, roughness=0.24),
            "eye": make_material(
                "eye",
                (0.18, 0.94, 1.0, 1.0),
                metallic=0.05,
                roughness=0.10,
                emission_rgba=(0.18, 0.94, 1.0, 1.0),
                emission_strength=3.5,
            ),
            "led": make_material(
                "led",
                (0.20, 0.95, 1.0, 1.0),
                metallic=0.0,
                roughness=0.15,
                emission_rgba=(0.20, 0.95, 1.0, 1.0),
                emission_strength=2.8,
            ),
        }
    # falcon (sparrow-falcon mechanical striker inspired by BS-01)
    return {
        "dorsal": make_material("dorsal", (0.36, 0.22, 0.15, 1.0), metallic=0.38, roughness=0.34),
        "chest": make_material("chest", (0.90, 0.92, 0.96, 1.0), metallic=0.28, roughness=0.32),
        "accent": make_material("accent", (0.20, 0.22, 0.27, 1.0), metallic=0.68, roughness=0.28),
        "dark": make_material("dark", (0.10, 0.12, 0.16, 1.0), metallic=0.78, roughness=0.28),
        "beak": make_material("beak", (0.15, 0.18, 0.22, 1.0), metallic=0.65, roughness=0.26),
        "eye": make_material(
            "eye",
            (0.16, 0.92, 1.0, 1.0),
            metallic=0.05,
            roughness=0.10,
            emission_rgba=(0.16, 0.92, 1.0, 1.0),
            emission_strength=3.5,
        ),
        "led": make_material(
            "led",
            (0.22, 0.92, 1.0, 1.0),
            metallic=0.0,
            roughness=0.15,
            emission_rgba=(0.22, 0.92, 1.0, 1.0),
            emission_strength=2.8,
        ),
    }


def build_lofted_tube(
    bm: bmesh.types.BMesh,
    rings: list[tuple[Vector, float, float, float]],  # (center, rx, rz, pitch_rad)
    seg: int = 20,
    cap_start: bool = True,
    cap_end: bool = True,
) -> list[list[bmesh.types.BMVert]]:
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for center, rx, rz, pitch in rings:
        rot = Matrix.Rotation(pitch, 3, "X")
        verts = []
        for j in range(seg):
            a = (j / seg) * math.tau
            local = Vector((math.cos(a) * rx, 0.0, math.sin(a) * rz))
            verts.append(bm.verts.new(center + rot @ local))
        ring_verts.append(verts)

    for i in range(len(ring_verts) - 1):
        r0 = ring_verts[i]
        r1 = ring_verts[i + 1]
        for j in range(seg):
            jn = (j + 1) % seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))

    if cap_start and len(ring_verts) > 0:
        bm.faces.new(list(reversed(ring_verts[0])))
    if cap_end and len(ring_verts) > 0:
        bm.faces.new(ring_verts[-1])
    return ring_verts


def build_body_and_head(bird_id: str, mats: dict[str, bpy.types.Material], perched: bool) -> bpy.types.Object:
    """Build single seamless subdivided body + neck + head mesh with multi-material plumage zones."""
    bm = bmesh.new()

    if bird_id == "eagle":
        len_s, rx_s, rz_s = 1.12, 1.12, 1.08
        body_tilt = math.radians(22.0 if perched else 0.0)
        head_y, head_z, head_r = 0.72, 0.24, 0.24
    elif bird_id == "swallow":
        len_s, rx_s, rz_s = 1.18, 0.76, 0.80
        body_tilt = math.radians(15.0 if perched else 0.0)
        head_y, head_z, head_r = 0.76, 0.16, 0.18
    else:
        len_s, rx_s, rz_s = 1.00, 0.94, 0.96
        body_tilt = math.radians(24.0 if perched else 0.0)
        head_y, head_z, head_r = 0.65, 0.20, 0.21

    # Spine loft rings from tail root -> plump breast -> neck -> sculpted cranium -> brow tip
    spine = [
        (Vector((0.0, -0.82 * len_s, 0.04)), 0.05 * rx_s, 0.03 * rz_s, 0.0),
        (Vector((0.0, -0.58 * len_s, 0.02)), 0.18 * rx_s, 0.14 * rz_s, -0.05),
        (Vector((0.0, -0.25 * len_s, -0.02)), 0.33 * rx_s, 0.30 * rz_s, -0.05),
        (Vector((0.0, 0.12 * len_s, -0.03)), 0.37 * rx_s, 0.35 * rz_s, 0.08),
        (Vector((0.0, 0.42 * len_s, 0.04)), 0.29 * rx_s, 0.27 * rz_s, 0.26),
        # Neck transition & cranium crest
        (Vector((0.0, head_y - 0.12, head_z - 0.04)), head_r * 0.90, head_r * 0.86, 0.20),
        (Vector((0.0, head_y + 0.02, head_z + 0.02)), head_r * 0.98, head_r * 0.94, 0.0),
        (Vector((0.0, head_y + head_r * 0.58, head_z + 0.01)), head_r * 0.72, head_r * 0.68, -0.10),
        (Vector((0.0, head_y + head_r * 0.92, head_z - 0.03)), head_r * 0.26, head_r * 0.22, -0.15),
    ]

    rot_body = Matrix.Rotation(body_tilt, 3, "X")
    tilted_spine = [(rot_body @ c, rx, rz, p + body_tilt) for (c, rx, rz, p) in spine]
    build_lofted_tube(bm, tilted_spine, seg=24, cap_start=True, cap_end=True)

    bm.normal_update()
    mat_list = [mats["chest"], mats["dorsal"], mats["accent"], mats["dark"]]
    inv_rot = rot_body.inverted()

    for face in bm.faces:
        fc = inv_rot @ face.calc_center_median()
        # Use smooth clean face-center thresholds along un-rotated rings (zero zigzag seams)
        if bird_id == "eagle":
            if fc.y > 0.42:
                face.material_index = 0
            elif fc.z > -0.04:
                face.material_index = 1
            else:
                face.material_index = 0
        elif bird_id == "swallow":
            if fc.z > 0.015:
                face.material_index = 1
            elif 0.36 < fc.y < 0.62:
                face.material_index = 2
            else:
                face.material_index = 0
        else:
            if fc.z > 0.03:
                face.material_index = 1
            else:
                face.material_index = 0

    obj = create_mesh_object(f"{bird_id}_body", bm, mat_list, smooth=True)
    add_subsurf(obj, levels=2)
    apply_modifiers(obj)
    return obj


def build_head_details(
    bird_id: str,
    mats: dict[str, bpy.types.Material],
    perched: bool,
) -> list[bpy.types.Object]:
    """Build dual optic eyes, fierce brow (eagle), and sculpted two-part beak."""
    objs = []
    if bird_id == "eagle":
        body_tilt = math.radians(22.0 if perched else 0.0)
        head_y, head_z, head_r = 0.72, 0.24, 0.24
        beak_len, beak_drop = 0.34, -0.11
    elif bird_id == "swallow":
        body_tilt = math.radians(15.0 if perched else 0.0)
        head_y, head_z, head_r = 0.76, 0.16, 0.18
        beak_len, beak_drop = 0.25, -0.025
    else:
        body_tilt = math.radians(24.0 if perched else 0.0)
        head_y, head_z, head_r = 0.65, 0.20, 0.21
        beak_len, beak_drop = 0.24, -0.045

    rot_body = Matrix.Rotation(body_tilt, 3, "X")

    # Sculpted curved beak
    bm = bmesh.new()
    y0 = head_y + head_r * 0.72
    if bird_id == "eagle":
        beak_rings = [
            (Vector((0.0, y0, head_z - 0.02)), 0.092, 0.088, 0.0),
            (Vector((0.0, y0 + beak_len * 0.45, head_z - 0.03)), 0.065, 0.072, -0.18),
            (Vector((0.0, y0 + beak_len * 0.82, head_z - 0.065)), 0.032, 0.042, -0.45),
            (Vector((0.0, y0 + beak_len, head_z + beak_drop)), 0.006, 0.008, -0.75),
        ]
    else:
        beak_rings = [
            (Vector((0.0, y0, head_z - 0.025)), 0.072, 0.062, 0.0),
            (Vector((0.0, y0 + beak_len * 0.55, head_z - 0.032)), 0.040, 0.034, -0.10),
            (Vector((0.0, y0 + beak_len, head_z + beak_drop)), 0.005, 0.005, -0.15),
        ]
    build_lofted_tube(bm, [(rot_body @ c, rx, rz, p + body_tilt) for (c, rx, rz, p) in beak_rings], seg=14)
    beak_obj = create_mesh_object(f"{bird_id}_beak", bm, [mats["beak"]], smooth=True)
    add_subsurf(beak_obj, levels=1)
    apply_modifiers(beak_obj)
    objs.append(beak_obj)

    # Dual recessed optic eyes (+ armored brow shield for Eagle)
    for side in (-1, 1):
        eye_center_local = Vector((side * head_r * 0.74, head_y + head_r * 0.34, head_z + head_r * 0.16))
        eye_center = rot_body @ eye_center_local
        yaw = side * -54.0

        # Beveled dark bezel socket
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.055, depth=0.042, location=eye_center)
        sock = bpy.context.active_object
        sock.name = f"{bird_id}_eye_socket_{side}"
        sock.rotation_euler = Euler((math.radians(90) + body_tilt, 0.0, math.radians(yaw)), "XYZ")
        sock.data.materials.append(mats["dark"])
        for p in sock.data.polygons:
            p.use_smooth = True
        objs.append(sock)

        # Glowing iris dome protruding slightly out of bezel
        out_dir = Euler((body_tilt, 0.0, math.radians(yaw)), "XYZ").to_matrix() @ Vector((0.0, 0.018, 0.0))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.038, location=eye_center + out_dir)
        iris = bpy.context.active_object
        iris.name = f"{bird_id}_eye_iris_{side}"
        iris.scale = (1.0, 0.55, 1.0)
        iris.rotation_euler = Euler((body_tilt, 0.0, math.radians(yaw)), "XYZ")
        iris.data.materials.append(mats["eye"])
        for p in iris.data.polygons:
            p.use_smooth = True
        objs.append(iris)

        if bird_id == "eagle":
            brow_local = eye_center_local + Vector((side * 0.012, 0.01, 0.056))
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=rot_body @ brow_local)
            brow = bpy.context.active_object
            brow.name = f"eagle_brow_{side}"
            brow.scale = (0.045, 0.105, 0.022)
            brow.rotation_euler = Euler((body_tilt - 0.25, side * -0.22, math.radians(yaw)), "XYZ")
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            mod_b = brow.modifiers.new("Bevel", "BEVEL")
            mod_b.width = 0.008
            mod_b.segments = 2
            apply_modifiers(brow)
            brow.data.materials.append(mats["dorsal"])
            objs.append(brow)

    return objs


def make_feather_blade(
    name: str,
    length: float,
    width: float,
    thick: float,
    camber: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Create one smoothly curved, tapered airfoil feather blade oriented along +X (outward from body)."""
    bm = bmesh.new()
    stations = 6
    ring_verts = []
    for i in range(stations):
        t = i / (stations - 1)
        x = t * length
        # Taper chord smoothly to rounded feather tip
        chord = width * (1.0 - 0.72 * (t ** 1.5))
        th = thick * (1.0 - 0.65 * t)
        z_arc = camber * math.sin(t * math.pi * 0.85)
        y_sweep = -0.18 * length * (t ** 1.4)
        pts = [
            Vector((x, y_sweep + chord * 0.5, z_arc)),
            Vector((x, y_sweep + chord * 0.08, z_arc + th * 0.65)),
            Vector((x, y_sweep - chord * 0.5, z_arc - th * 0.1)),
            Vector((x, y_sweep + chord * 0.08, z_arc - th * 0.45)),
        ]
        ring_verts.append([bm.verts.new(p) for p in pts])

    for i in range(stations - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((ring_verts[i][j], ring_verts[i + 1][j], ring_verts[i + 1][jn], ring_verts[i][jn]))
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(ring_verts[-1])

    obj = create_mesh_object(name, bm, [mat], smooth=True)
    add_subsurf(obj, levels=1)
    apply_modifiers(obj)
    return obj


def build_folded_wings_and_tail(
    bird_id: str,
    mats: dict[str, bpy.types.Material],
    perched: bool,
) -> list[bpy.types.Object]:
    """Build sleek tucked wings (for perched) and sculpted tail feathers (forked for swallow!)."""
    objs = []
    if bird_id == "eagle":
        len_s, rx_s = 1.12, 1.12
        body_tilt = math.radians(22.0 if perched else 0.0)
        wing_scale = 1.12
    elif bird_id == "swallow":
        len_s, rx_s = 1.18, 0.76
        body_tilt = math.radians(15.0 if perched else 0.0)
        wing_scale = 1.05
    else:
        len_s, rx_s = 1.00, 0.94
        body_tilt = math.radians(24.0 if perched else 0.0)
        wing_scale = 0.95

    rot_body = Matrix.Rotation(body_tilt, 3, "X")

    if perched:
        for side in (-1, 1):
            # Sleek contoured folded covert shell hugging flank
            bm = bmesh.new()
            w_rings = [
                (Vector((side * 0.25 * rx_s, 0.36, 0.07)), 0.03, 0.04, 0.0),
                (Vector((side * 0.34 * rx_s, 0.14, 0.06)), 0.08, 0.16, -0.15),
                (Vector((side * 0.32 * rx_s, -0.22 * len_s, -0.01)), 0.075, 0.15, -0.15),
                (Vector((side * 0.24 * rx_s, -0.58 * len_s, -0.07)), 0.045, 0.09, -0.10),
                (Vector((side * 0.16 * rx_s, -0.84 * len_s * wing_scale, -0.11)), 0.016, 0.028, 0.0),
            ]
            build_lofted_tube(bm, [(rot_body @ c, rx, rz, p + body_tilt) for (c, rx, rz, p) in w_rings], seg=14)
            for f in bm.faces:
                fc = rot_body.inverted() @ f.calc_center_median()
                f.material_index = 1 if fc.y < -0.30 else 0
            covert = create_mesh_object(f"{bird_id}_fold_wing_{side}", bm, [mats["dorsal"], mats["dark"]], smooth=True)
            add_subsurf(covert, levels=1)
            apply_modifiers(covert)
            objs.append(covert)

            # Subtle glowing shoulder LED trim curve
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=rot_body @ Vector((side * 0.37 * rx_s, 0.16, 0.07)),
            )
            led = bpy.context.active_object
            led.name = f"{bird_id}_wing_led_{side}"
            led.scale = (0.018, 0.28, 0.018)
            led.rotation_euler = Euler((body_tilt - 0.18, 0.0, side * 0.14), "XYZ")
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            led.data.materials.append(mats["led"])
            objs.append(led)

    # Tail feathers: Swallow gets unmistakable deep V-forked streamers!
    if bird_id == "swallow":
        for side in (-1, 1):
            t_blade = make_feather_blade(
                f"tail_streamer_{side}",
                length=0.92,
                width=0.14,
                thick=0.022,
                camber=0.02,
                mat=mats["dorsal"],
            )
            # Orient +X blade backward-and-outward into deep V-fork
            t_blade.location = rot_body @ Vector((side * 0.03, -0.78 * len_s, 0.03))
            t_blade.rotation_euler = Euler((body_tilt + 0.08, 0.0, math.radians(-90 + side * 66)), "XYZ")
            objs.append(t_blade)
    else:
        count = 7 if bird_id == "eagle" else 5
        spread_deg = 28.0 if bird_id == "eagle" else 20.0
        tail_len = 0.78 if bird_id == "eagle" else 0.64
        for idx in range(count):
            frac = (idx / (count - 1)) * 2.0 - 1.0  # -1..1
            ang = frac * spread_deg
            mat = mats["dorsal"] if (idx % 2 == 0) else mats["dark"]
            tb = make_feather_blade(
                f"tail_feather_{idx}",
                length=tail_len,
                width=0.16,
                thick=0.022,
                camber=0.015,
                mat=mat,
            )
            tb.location = rot_body @ Vector((frac * 0.08, -0.76 * len_s, 0.02 + abs(frac) * 0.008))
            tb.rotation_euler = Euler((body_tilt + 0.06, 0.0, math.radians(-90 - ang)), "XYZ")
            objs.append(tb)

    return objs


def build_perched_legs(bird_id: str, mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    """Build articulated digitigrade mechanical bird legs + curved talons resting cleanly at Z=0."""
    objs = []
    if bird_id == "eagle":
        leg_h, hip_x, thick_s = 0.80, 0.17, 1.22
    elif bird_id == "swallow":
        leg_h, hip_x, thick_s = 0.66, 0.11, 0.82
    else:
        leg_h, hip_x, thick_s = 0.72, 0.14, 1.00

    for side in (-1, 1):
        hip = Vector((side * hip_x, 0.05, leg_h * 0.76))
        hock = Vector((side * hip_x * 0.90, -0.14, leg_h * 0.36))
        ankle = Vector((side * hip_x * 0.90, 0.06, 0.04))

        bm = bmesh.new()
        # Upper feathered thigh -> hock
        thigh_rings = [
            (hip, 0.072 * thick_s, 0.082 * thick_s, 0.0),
            (hip.lerp(hock, 0.55), 0.056 * thick_s, 0.062 * thick_s, 0.0),
            (hock, 0.036 * thick_s, 0.038 * thick_s, 0.0),
        ]
        # Make cylinder along segment cleanly by building rotated tube
        for idx, (p0, p1, r0, r1, mat_idx) in enumerate([
            (hip, hock, 0.070 * thick_s, 0.036 * thick_s, 0),
            (hock, ankle, 0.028 * thick_s, 0.022 * thick_s, 1),
        ]):
            seg_bm = bmesh.new()
            diff = p1 - p0
            length = diff.length
            quat = Vector((0, 1, 0)).rotation_difference(diff.normalized())
            rings = [
                (p0 + quat @ Vector((0, 0, 0)), r0 * 0.85, r0 * 0.85, 0.0),
                (p0 + quat @ Vector((0, length * 0.3, 0)), r0, r0, 0.0),
                (p0 + quat @ Vector((0, length * 0.95, 0)), r1, r1, 0.0),
                (p1, r1 * 0.8, r1 * 0.8, 0.0),
            ]
            # Build along diff directly without pitch artifact
            ring_verts = []
            for pt, rx, _, _ in rings:
                rv = []
                for j in range(12):
                    a = (j / 12.0) * math.tau
                    local = Vector((math.cos(a) * rx, 0.0, math.sin(a) * rx))
                    rv.append(seg_bm.verts.new(pt + quat @ local))
                ring_verts.append(rv)
            for i in range(len(ring_verts) - 1):
                for j in range(12):
                    jn = (j + 1) % 12
                    seg_bm.faces.new((ring_verts[i][j], ring_verts[i + 1][j], ring_verts[i + 1][jn], ring_verts[i][jn]))
            seg_bm.faces.new(list(reversed(ring_verts[0])))
            seg_bm.faces.new(ring_verts[-1])
            seg_obj = create_mesh_object(f"{bird_id}_leg_{side}_{idx}", seg_bm, [mats["chest"] if mat_idx == 0 else mats["dark"]], smooth=True)
            add_subsurf(seg_obj, levels=1)
            apply_modifiers(seg_obj)
            objs.append(seg_obj)
        bm.free()

        # Knee/hock metallic joint cap
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.038 * thick_s, location=hock)
        joint = bpy.context.active_object
        joint.name = f"{bird_id}_hock_{side}"
        joint.data.materials.append(mats["accent"])
        for p in joint.data.polygons:
            p.use_smooth = True
        objs.append(joint)

        # Articulated tapered toes + sharp claws resting at Z=0
        claw_mat = mats["accent"] if bird_id == "eagle" else mats["dark"]
        for ang in (-30.0, 0.0, 30.0, 180.0):
            t_len = 0.18 * thick_s if ang != 180.0 else 0.12 * thick_s
            rad = math.radians(ang)
            tip = ankle + Vector((math.sin(rad) * t_len, math.cos(rad) * t_len, -0.025))
            diff = tip - ankle
            quat = Vector((0, 1, 0)).rotation_difference(diff.normalized())
            toe_bm = bmesh.new()
            pts = [
                (ankle, 0.019 * thick_s),
                (ankle.lerp(tip, 0.65) + Vector((0, 0, 0.01)), 0.015 * thick_s),
                (tip, 0.005 * thick_s),
            ]
            ring_verts = []
            for pt, rx in pts:
                rv = []
                for j in range(10):
                    a = (j / 10.0) * math.tau
                    rv.append(toe_bm.verts.new(pt + quat @ Vector((math.cos(a) * rx, 0.0, math.sin(a) * rx))))
                ring_verts.append(rv)
            for i in range(len(ring_verts) - 1):
                for j in range(10):
                    jn = (j + 1) % 10
                    toe_bm.faces.new((ring_verts[i][j], ring_verts[i + 1][j], ring_verts[i + 1][jn], ring_verts[i][jn]))
            toe_bm.faces.new(list(reversed(ring_verts[0])))
            toe_bm.faces.new(ring_verts[-1])
            toe_obj = create_mesh_object(f"{bird_id}_toe_{side}_{int(ang)}", toe_bm, [claw_mat], smooth=True)
            objs.append(toe_obj)

    return objs


def make_sculpted_wing_panel(
    name: str,
    span: float,
    root_chord: float,
    tip_chord: float,
    sweep_y: float,
    dihedral_z: float,
    thickness: float,
    camber: float,
    mat_top: bpy.types.Material,
    mat_bot: bpy.types.Material,
    feathered_tip: bool = False,
) -> bpy.types.Object:
    """Create a smooth, continuous Blender Subsurf cambered airfoil wing panel along +X."""
    bm = bmesh.new()
    stations = 7
    ring_verts = []
    for i in range(stations):
        t = i / (stations - 1)
        x = t * span
        # Smooth organic avian leading-edge curve + trailing-edge taper
        le_y = root_chord * 0.50 - sweep_y * (t ** 1.35)
        chord = root_chord * (1.0 - t) + tip_chord * t
        if feathered_tip and t > 0.65:
            # Subtle scalloped trailing-edge taper toward primary wingtips
            chord *= 1.0 - 0.15 * math.sin((t - 0.65) / 0.35 * math.pi)
        te_y = le_y - chord
        mid_y = (le_y + te_y) * 0.5
        z_base = dihedral_z * t + camber * math.sin(t * math.pi * 0.8)
        th = thickness * (1.0 - 0.62 * t)

        pts = [
            Vector((x, le_y, z_base)),
            Vector((x, le_y * 0.62 + mid_y * 0.38, z_base + th * 0.65)),
            Vector((x, mid_y, z_base + th * 0.45)),
            Vector((x, te_y, z_base - th * 0.04)),
            Vector((x, te_y * 0.55 + mid_y * 0.45, z_base - th * 0.25)),
            Vector((x, le_y * 0.55 + mid_y * 0.45, z_base - th * 0.35)),
        ]
        ring_verts.append([bm.verts.new(p) for p in pts])

    for i in range(stations - 1):
        r0, r1 = ring_verts[i], ring_verts[i + 1]
        n = len(r0)
        for j in range(n):
            jn = (j + 1) % n
            f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            f.material_index = 0 if j < 3 else 1
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(ring_verts[-1])

    obj = create_mesh_object(name, bm, [mat_top, mat_bot], smooth=True)
    add_subsurf(obj, levels=1)
    apply_modifiers(obj)
    return obj


def build_articulated_flight_wings(bird_id: str, mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    """Build smooth two-jointed (shoulder + elbow) sculpted wings with clean Panda3D pivot hierarchy."""
    if bird_id == "eagle":
        span_in, span_out, chord, sweep = 1.50, 1.55, 0.94, 0.34
        shoulder_x = 0.28
    elif bird_id == "swallow":
        span_in, span_out, chord, sweep = 1.38, 1.65, 0.58, 0.85
        shoulder_x = 0.20
    else:
        span_in, span_out, chord, sweep = 1.28, 1.34, 0.76, 0.46
        shoulder_x = 0.24

    created: list[bpy.types.Object] = []
    for side in (-1, 1):
        sfx = "L" if side == -1 else "R"

        # Shoulder pivot Empty
        sh_piv = bpy.data.objects.new(f"wing_pivot_{sfx}", None)
        sh_piv.empty_display_size = 0.2
        sh_piv.location = Vector((side * shoulder_x, 0.14, 0.08))
        bpy.context.collection.objects.link(sh_piv)
        created.append(sh_piv)

        # Inner wing panel (shoulder -> elbow) in local +X then mirrored cleanly if side == -1
        w_in = make_sculpted_wing_panel(
            f"{bird_id}_wing_in_{sfx}",
            span=span_in,
            root_chord=chord,
            tip_chord=chord * 0.72,
            sweep_y=sweep * 0.40,
            dihedral_z=0.14,
            thickness=0.11,
            camber=0.05,
            mat_top=mats["dorsal"],
            mat_bot=mats["chest"],
        )
        if side < 0:
            w_in.scale = (-1.0, 1.0, 1.0)
            bpy.context.view_layer.objects.active = w_in
            w_in.select_set(True)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.flip_normals()
            bpy.ops.object.mode_set(mode="OBJECT")
            w_in.select_set(False)
        w_in.parent = sh_piv
        created.append(w_in)

        # Elbow pivot Empty at tip of inner wing
        el_piv = bpy.data.objects.new(f"elbow_pivot_{sfx}", None)
        el_piv.empty_display_size = 0.2
        el_piv.location = Vector((side * (span_in - 0.04), -sweep * 0.36, 0.14))
        el_piv.parent = sh_piv
        bpy.context.collection.objects.link(el_piv)
        created.append(el_piv)

        # Outer swept pinion wing (elbow -> tapered tip) + subtle sculpted wingtip feathers
        w_out = make_sculpted_wing_panel(
            f"{bird_id}_wing_out_{sfx}",
            span=span_out,
            root_chord=chord * 0.70,
            tip_chord=chord * 0.18,
            sweep_y=sweep * 0.95,
            dihedral_z=0.10,
            thickness=0.065,
            camber=0.04,
            mat_top=mats["chest"],
            mat_bot=mats["dark"],
            feathered_tip=True,
        )
        if side < 0:
            w_out.scale = (-1.0, 1.0, 1.0)
            bpy.context.view_layer.objects.active = w_out
            w_out.select_set(True)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.mesh.flip_normals()
            bpy.ops.object.mode_set(mode="OBJECT")
            w_out.select_set(False)
        w_out.parent = el_piv
        created.append(w_out)

        # 3 short subtle dark tip primaries at outer tip only (accentuating raptor silhouette)
        for t_i in range(3):
            f_len = span_out * (0.26 - t_i * 0.04)
            tip_b = make_feather_blade(f"{bird_id}_tip_{sfx}_{t_i}", f_len, 0.075, 0.025, 0.02, mats["dark"])
            tip_b.location = Vector((side * (span_out * 0.86), -sweep * (0.78 + t_i * 0.14), 0.10 - t_i * 0.01))
            tip_b.rotation_euler = Euler((0.0, 0.0, side * (-0.12 - t_i * 0.14)), "XYZ")
            if side < 0:
                tip_b.scale = (-1.0, 1.0, 1.0)
                bpy.context.view_layer.objects.active = tip_b
                tip_b.select_set(True)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.flip_normals()
                bpy.ops.object.mode_set(mode="OBJECT")
                tip_b.select_set(False)
            else:
                bpy.context.view_layer.objects.active = tip_b
                tip_b.select_set(True)
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                tip_b.select_set(False)
            tip_b.parent = el_piv
            created.append(tip_b)

    return created


def export_bird(bird_id: str, perched: bool):
    clear_scene()
    mats = palette_for_bird(bird_id)
    body = build_body_and_head(bird_id, mats, perched=perched)
    details = build_head_details(bird_id, mats, perched=perched)
    tail_and_fold = build_folded_wings_and_tail(bird_id, mats, perched=perched)

    body_height = {"eagle": 0.76, "swallow": 0.62, "falcon": 0.68}[bird_id]
    all_static = [body] + details + tail_and_fold

    if perched:
        build_perched_legs(bird_id, mats)
        for o in all_static:
            o.location.z += body_height
        out_name = f"bird_{bird_id}_perched.glb"
    else:
        build_articulated_flight_wings(bird_id, mats)
        out_name = f"bird_{bird_id}_flight.glb"

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_animations=False,
        export_yup=True,
    )
    print(f"Exported Blender GLB: {out_path}")


def main():
    for bird_id in ("falcon", "eagle", "swallow"):
        export_bird(bird_id, perched=True)
        export_bird(bird_id, perched=False)


if __name__ == "__main__":
    main()
