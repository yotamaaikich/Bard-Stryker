"""Legless EPP Foam-Board FPV Camera Bird + 3D UAV Catapult Launch Port (`発射口`) GLB Generator.

Exports:
  - `assets/models/bird_foam_bird_flight.glb`: Legless white EPP foam-board gull-wing bird
    with head-mounted DJI Air 3 dual-lens 3-axis gimbal camera and ventral catapult hook lug.
  - `assets/models/launcher_port.glb`: Industrial inclined (+14 deg) UAV Catapult Launch Port
    (`発射口`) with turret base, twin hydraulic elevation cylinders, armored open-slot U-channel
    muzzle shroud, amber hazard chevron trim, twin brushed-steel guide rails, pneumatic breech
    accumulators, and an articulated `launcher_shuttle` carriage node.
"""

from __future__ import annotations

import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "models")
)

RAIL_PITCH_DEG = 12.5
RAIL_PIVOT_Z = 0.72


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for col in (
        bpy.data.meshes,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.armatures,
        bpy.data.actions,
    ):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def _pack_np_image(name: str, rgba: np.ndarray, non_color: bool = False) -> bpy.types.Image:
    h, w, _ = rgba.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    flat = np.ascontiguousarray(np.clip(rgba, 0.0, 1.0), dtype=np.float32).ravel()
    img.pixels.foreach_set(flat)
    img.pack()
    return img


def _height_to_normal(height: np.ndarray, strength: float = 1.35) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nz = np.ones_like(height)
    nx, ny = -gx, -gy
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((height.shape[0], height.shape[1], 4), dtype=np.float32)
    out[..., 0] = nx * inv * 0.5 + 0.5
    out[..., 1] = ny * inv * 0.5 + 0.5
    out[..., 2] = nz * inv * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _epp_cellular_field(size: int = 512, cells: int = 56, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    jitter = rng.uniform(0.15, 0.85, size=(cells, cells, 2)).astype(np.float32)

    lin = np.linspace(0.0, float(cells), size, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    ix = np.floor(gx).astype(np.int32)
    iy = np.floor(gy).astype(np.int32)
    fx, fy = gx - ix, gy - iy

    d1 = np.full((size, size), 10.0, dtype=np.float32)
    d2 = np.full((size, size), 10.0, dtype=np.float32)

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx = (ix + dx) % cells
            cy = (iy + dy) % cells
            px = dx + jitter[cy, cx, 0] - fx
            py = dy + jitter[cy, cx, 1] - fy
            dist = np.sqrt(px * px + py * py)
            swap = dist < d1
            d2 = np.where(swap, d1, np.minimum(d2, dist))
            d1 = np.where(swap, dist, d1)

    edge = np.clip((d2 - d1) * 2.4, 0.0, 1.0)
    pillow = _smoothstep(0.0, 0.48, edge)
    dome = np.clip(1.0 - d1 * 0.85, 0.0, 1.0)
    height = 0.55 + 0.30 * pillow + 0.15 * dome
    seam = 1.0 - _smoothstep(0.0, 0.22, edge)
    return height, seam


def _make_pbr_from_maps(
    name: str,
    albedo_arr: np.ndarray,
    rough_arr: np.ndarray,
    metal_arr: np.ndarray,
    height_arr: np.ndarray,
    normal_strength: float = 1.15,
    map_strength: float = 0.42,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    img_a = _pack_np_image(f"{name}_albedo", albedo_arr, non_color=False)

    h, w = rough_arr.shape
    r_rgba = np.ones((h, w, 4), dtype=np.float32)
    r_rgba[..., :3] = rough_arr[..., None]
    img_r = _pack_np_image(f"{name}_rough", r_rgba, non_color=True)

    m_rgba = np.ones((h, w, 4), dtype=np.float32)
    m_rgba[..., :3] = metal_arr[..., None]
    img_m = _pack_np_image(f"{name}_metal", m_rgba, non_color=True)

    norm_arr = _height_to_normal(height_arr, strength=normal_strength)
    img_n = _pack_np_image(f"{name}_normal", norm_arr, non_color=True)

    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = img_a
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

    tex_r = nt.nodes.new("ShaderNodeTexImage")
    tex_r.image = img_r
    nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

    tex_m = nt.nodes.new("ShaderNodeTexImage")
    tex_m.image = img_m
    nt.links.new(tex_m.outputs["Color"], bsdf.inputs["Metallic"])

    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = img_n
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = map_strength
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_simple_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.20,
    roughness: float = 0.36,
    emission_rgba: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_rgba is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_epp_foam_material(bird_id: str, size: int = 512) -> bpy.types.Material:
    h_coarse, seam_c = _epp_cellular_field(size=size, cells=56, seed=17)
    h_fine, seam_f = _epp_cellular_field(size=size, cells=120, seed=91)
    height = 0.60 * h_coarse + 0.40 * h_fine
    seam = 0.65 * seam_c + 0.35 * seam_f

    base_rgb = np.array([0.958, 0.960, 0.964], dtype=np.float32)
    albedo = np.ones((size, size, 4), dtype=np.float32)
    shade = 1.0 - 0.034 * seam + 0.015 * (height - 0.72)
    albedo[..., :3] = np.clip(base_rgb[None, None, :] * shade[..., None], 0.0, 1.0)

    rough = np.clip(0.66 + 0.14 * seam, 0.52, 0.86).astype(np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    return _make_pbr_from_maps(f"{bird_id}_epp_foam", albedo, rough, metal, height, 1.25, 0.45)


def make_wing_foam_material(bird_id: str, size: int = 512) -> bpy.types.Material:
    h_coarse, seam_c = _epp_cellular_field(size=size, cells=58, seed=23)
    h_fine, seam_f = _epp_cellular_field(size=size, cells=122, seed=77)
    height = 0.60 * h_coarse + 0.40 * h_fine
    seam = 0.65 * seam_c + 0.35 * seam_f

    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    uu = np.broadcast_to(u, (size, size))
    vv = np.broadcast_to(v, (size, size))

    base_rgb = np.array([0.958, 0.960, 0.964], dtype=np.float32)
    shade = 1.0 - 0.032 * seam + 0.014 * (height - 0.72)
    col = np.clip(base_rgb[None, None, :] * shade[..., None], 0.0, 1.0)
    rough = np.clip(0.66 + 0.14 * seam, 0.52, 0.86).astype(np.float32)

    hinge_w = np.exp(-((vv - 0.78) / 0.0042) ** 2) * _smoothstep(0.42, 0.46, uu) * (1.0 - _smoothstep(0.92, 0.96, uu))
    col = col * (1.0 - 0.12 * hinge_w[..., None])
    height = height - 0.18 * hinge_w

    albedo = np.ones((size, size, 4), dtype=np.float32)
    albedo[..., :3] = col
    metal = np.zeros((size, size), dtype=np.float32)
    return _make_pbr_from_maps(f"{bird_id}_wing_foam", albedo, rough, metal, height, 1.20, 0.42)


def make_tail_foam_material(bird_id: str, size: int = 512) -> bpy.types.Material:
    h_coarse, seam_c = _epp_cellular_field(size=size, cells=48, seed=31)
    h_fine, seam_f = _epp_cellular_field(size=size, cells=104, seed=63)
    height = 0.62 * h_coarse + 0.38 * h_fine
    seam = 0.65 * seam_c + 0.35 * seam_f

    s_lat = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    v_lon = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    ss = np.broadcast_to(np.abs(s_lat), (size, size))
    vv = np.broadcast_to(v_lon, (size, size))

    base_rgb = np.array([0.958, 0.960, 0.964], dtype=np.float32)
    ink_rgb = np.array([0.07, 0.08, 0.10], dtype=np.float32)
    shade = 1.0 - 0.030 * seam + 0.014 * (height - 0.72)
    col = np.clip(base_rgb[None, None, :] * shade[..., None], 0.0, 1.0)

    w_v = 0.052 + (0.48 - 0.052) * vv
    x_actual = ss * w_v
    x_inner_target = 0.022 + (0.215 - 0.022) * vv
    x_outer_target = 0.040 + (0.398 - 0.040) * vv

    line_in = np.exp(-((x_actual - x_inner_target) / 0.0050) ** 2) * _smoothstep(0.01, 0.05, vv)
    line_out = np.exp(-((x_actual - x_outer_target) / 0.0050) ** 2) * _smoothstep(0.01, 0.05, vv)
    lines = np.clip(np.maximum(line_in, line_out), 0.0, 1.0)

    col = col * (1.0 - 0.94 * lines[..., None]) + ink_rgb[None, None, :] * (0.94 * lines[..., None])
    height = height - 0.24 * lines
    rough = np.clip(0.66 + 0.14 * seam - 0.18 * lines, 0.35, 0.86).astype(np.float32)

    albedo = np.ones((size, size, 4), dtype=np.float32)
    albedo[..., :3] = col
    metal = np.zeros((size, size), dtype=np.float32)
    return _make_pbr_from_maps(f"{bird_id}_tail_foam", albedo, rough, metal, height, 1.20, 0.42)


def _finalize_bmesh_obj(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material,
    smooth: bool = False,
    bevel_width: float = 0.0,
    bevel_segments: int = 2,
    subsurf_levels: int = 0,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)

    if bevel_width > 0.0:
        mod = obj.modifiers.new("CrispBevel", "BEVEL")
        mod.width = bevel_width
        mod.segments = bevel_segments
        mod.limit_method = "ANGLE"
        mod.angle_limit = math.radians(32.0)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        obj.select_set(False)

    if subsurf_levels > 0:
        smod = obj.modifiers.new("SandedSubsurf", "SUBSURF")
        smod.levels = subsurf_levels
        smod.render_levels = subsurf_levels
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=smod.name)
        obj.select_set(False)

    for poly in obj.data.polygons:
        poly.use_smooth = smooth
    return obj


def _make_cylinder_between(
    name: str,
    p0: Vector,
    p1: Vector,
    r0: float,
    r1: float,
    mat: bpy.types.Material,
    segs: int = 18,
    smooth: bool = True,
) -> bpy.types.Object:
    diff = p1 - p0
    quat = Vector((0.0, 1.0, 0.0)).rotation_difference(diff.normalized())
    bm = bmesh.new()
    rv_list = []
    for t, r in ((0.0, r0 * 0.95), (0.05, r0), (0.95, r1), (1.0, r1 * 0.95)):
        pt = p0.lerp(p1, t)
        rv = []
        for j in range(segs):
            a = (j / segs) * math.tau
            rv.append(bm.verts.new(pt + quat @ Vector((math.cos(a) * r, 0.0, math.sin(a) * r))))
        rv_list.append(rv)
    for i in range(len(rv_list) - 1):
        for j in range(segs):
            jn = (j + 1) % segs
            bm.faces.new((rv_list[i][j], rv_list[i + 1][j], rv_list[i + 1][jn], rv_list[i][jn]))
    bm.faces.new(list(reversed(rv_list[0])))
    bm.faces.new(rv_list[-1])
    return _finalize_bmesh_obj(name, bm, mat, smooth=smooth)


def _make_chamfered_box(
    name: str,
    size_xyz: tuple[float, float, float],
    loc: Vector,
    rot_euler: Euler,
    mat: bpy.types.Material,
    bevel: float = 0.006,
    smooth: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size_xyz
    for v in bm.verts:
        v.co = rot_euler.to_matrix() @ Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz)) + loc
    return _finalize_bmesh_obj(name, bm, mat, smooth=smooth, bevel_width=bevel, bevel_segments=3)


def _bird_cfg() -> dict:
    return {
        "beak_drop": -0.038,
        "beak_len": 0.20,
        "span_in": 0.52,
        "span_out": 0.76,
        "chord_in": 0.54,
        "chord_mid": 0.51,
        "chord_tip": 0.42,
        "dihedral_in_deg": 11.0,
        "anhedral_out_deg": -9.5,
        "sweep_in": 0.03,
        "sweep_out": 0.08,
        "tail_len": 0.70,
        "tail_hw": 0.50,
        "fin_h": 0.30,
    }


def _make_cambered_foam_sheet(
    name: str,
    stations: list[tuple[float, float, float, float, float]],
    thickness: float,
    camber_ratio: float,
    mat: bpy.types.Material,
    u_range: tuple[float, float] = (0.0, 1.0),
) -> bpy.types.Object:
    bm = bmesh.new()
    chord_fracs = [0.0, 0.03, 0.10, 0.24, 0.42, 0.62, 0.82, 1.0]
    n_c = len(chord_fracs)
    ring_verts, uv_map = [], {}

    n_st = len(stations)
    for idx_s, (x, y_le, y_te, z_b, twist) in enumerate(stations):
        chord = max(0.02, y_le - y_te)
        u_val = u_range[0] + (u_range[1] - u_range[0]) * (idx_s / max(1, n_st - 1))
        top_pts, bot_pts = [], []
        for cf in chord_fracs:
            y = y_le - cf * chord
            arch = 4.0 * cf * (1.0 - cf) * (chord * camber_ratio)
            z_mid = z_b + arch - (cf - 0.30) * chord * math.sin(twist)
            half_t = thickness * (0.24 if cf < 0.02 else (0.46 if cf < 0.06 else 0.50))
            top_pts.append((Vector((x, y, z_mid + half_t)), cf))
            bot_pts.append((Vector((x, y, z_mid - half_t)), cf))

        rv = []
        for p_co, cf in top_pts + list(reversed(bot_pts)):
            v = bm.verts.new(p_co)
            uv_map[v] = (u_val, cf)
            rv.append(v)
        ring_verts.append(rv)

    n_loop = 2 * n_c
    for i in range(n_st - 1):
        r0, r1 = ring_verts[i], ring_verts[i + 1]
        for j in range(n_loop):
            jn = (j + 1) % n_loop
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))

    for cap_ring in (ring_verts[0], ring_verts[-1]):
        for k in range(n_c - 1):
            bm.faces.new((cap_ring[k], cap_ring[k + 1], cap_ring[n_loop - 1 - (k + 1)], cap_ring[n_loop - 1 - k]))

    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = uv_map[loop.vert]
    return _finalize_bmesh_obj(name, bm, mat, smooth=False, bevel_width=0.0022, bevel_segments=2)


# ----------------------------------------------------------------------
# Part A: Legless White EPP Foam-Board Bird + DJI Head Gimbal Camera
# ----------------------------------------------------------------------
def build_legless_foam_bird(bird_id: str = "foam_bird") -> list[bpy.types.Object]:
    cfg = _bird_cfg()
    pure_foam_mat = make_epp_foam_material(bird_id, size=512)
    wing_foam_mat = make_wing_foam_material(bird_id, size=512)
    tail_foam_mat = make_tail_foam_material(bird_id, size=512)

    gimbal_black_mat = _make_simple_mat(f"{bird_id}_gimbal_black", (0.048, 0.051, 0.058, 1.0), metallic=0.18, roughness=0.40)
    anodized_mat = _make_simple_mat(f"{bird_id}_anodized", (0.088, 0.094, 0.108, 1.0), metallic=0.76, roughness=0.28)
    rubber_mat = _make_simple_mat(f"{bird_id}_rubber", (0.028, 0.029, 0.033, 1.0), metallic=0.02, roughness=0.76)
    chrome_mat = _make_simple_mat(f"{bird_id}_chrome", (0.76, 0.79, 0.84, 1.0), metallic=0.92, roughness=0.18)
    tape_mat = _make_simple_mat(f"{bird_id}_fibertape", (0.90, 0.91, 0.88, 1.0), metallic=0.0, roughness=0.24)
    lens_glass_mat = _make_simple_mat(f"{bird_id}_lens_glass", (0.006, 0.014, 0.024, 1.0), metallic=0.12, roughness=0.025)
    lens_coat_mat = _make_simple_mat(f"{bird_id}_lens_coat", (0.06, 0.22, 0.28, 1.0), metallic=0.65, roughness=0.14)

    objs: list[bpy.types.Object] = []
    rot0 = Euler((0.0, 0.0, 0.0), "XYZ")
    bd, bl = cfg["beak_drop"], cfg["beak_len"]

    # 1. Smoothly Sanded White EPP Foam Fuselage & Stout Curved Beak (ZERO legs!)
    stations = [
        (-0.78, 0.056, 0.010, 0.046),
        (-0.62, 0.095, -0.032, 0.072),
        (-0.42, 0.158, -0.095, 0.108),
        (-0.18, 0.218, -0.155, 0.142),
        (0.06, 0.242, -0.174, 0.158),
        (0.28, 0.245, -0.156, 0.150),
        (0.45, 0.242, -0.102, 0.130),
        (0.58, 0.248, -0.032, 0.114),
        (0.70, 0.244, 0.008, 0.102),
        (0.78, 0.216, 0.030, 0.082),
        (0.78 + bl * 0.35, 0.178, 0.036, 0.058),
        (0.78 + bl * 0.68, 0.122 + bd * 0.45, 0.030 + bd * 0.35, 0.033),
        (0.78 + bl * 0.90, 0.064 + bd * 0.80, 0.018 + bd * 0.75, 0.014),
        (0.78 + bl, 0.022 + bd, 0.008 + bd, 0.004),
    ]
    bm = bmesh.new()
    seg = 24
    rings, uv_coords = [], {}
    y_min, y_max = stations[0][0], stations[-1][0]
    for y, zt, zb, hw in stations:
        zm, hz = (zt + zb) * 0.5, (zt - zb) * 0.5
        u_val = (y - y_min) / max(1e-4, y_max - y_min)
        rv = []
        for j in range(seg):
            a = (j / seg) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            sx = math.copysign(abs(ca) ** 0.86, ca)
            sz = math.copysign(abs(sa) ** 0.90, sa)
            keel_taper = 1.0 - 0.30 * max(0.0, -sa)
            v = bm.verts.new(Vector((sx * hw * keel_taper, y, zm + sz * hz)))
            uv_coords[v] = (u_val * 2.4, j / seg)
            rv.append(v)
        rings.append(rv)
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(seg):
            jn = (j + 1) % seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = uv_coords[loop.vert]
    objs.append(_finalize_bmesh_obj(f"{bird_id}_body", bm, pure_foam_mat, smooth=True, subsurf_levels=1))

    # Streamlined Low-Profile Ventral Catapult Hook Lug recessed under belly keel (replaces all legs!)
    objs.append(
        _make_chamfered_box(
            f"{bird_id}_catapult_keel_plate",
            (0.044, 0.22, 0.012),
            Vector((0.0, 0.06, -0.173)),
            rot0,
            anodized_mat,
            bevel=0.002,
        )
    )
    objs.append(
        _make_chamfered_box(
            f"{bird_id}_catapult_lug",
            (0.016, 0.055, 0.022),
            Vector((0.0, 0.05, -0.184)),
            rot0,
            chrome_mat,
            bevel=0.002,
        )
    )

    # Formed Dorsal Wing-Saddle Foam Fairing + Carry-Through Bridge + Servo Slots
    bm_s = bmesh.new()
    saddle_stations = [
        (-0.28, 0.212, 0.236, 0.110),
        (-0.14, 0.236, 0.270, 0.145),
        (0.06, 0.244, 0.284, 0.156),
        (0.24, 0.246, 0.280, 0.148),
        (0.38, 0.242, 0.262, 0.118),
    ]
    s_rings, s_uv = [], {}
    for idx_s, (y, ze, zc, hw) in enumerate(saddle_stations):
        pts = [
            Vector((0.0, y, zc)),
            Vector((hw * 0.55, y, zc * 0.75 + ze * 0.25)),
            Vector((hw, y, ze + 0.012)),
            Vector((hw, y, ze - 0.006)),
            Vector((-hw, y, ze - 0.006)),
            Vector((-hw, y, ze + 0.012)),
            Vector((-hw * 0.55, y, zc * 0.75 + ze * 0.25)),
        ]
        rv = []
        for j, p in enumerate(pts):
            v = bm_s.verts.new(p)
            s_uv[v] = (idx_s / 4.0, j / 7.0)
            rv.append(v)
        s_rings.append(rv)
    for i in range(len(s_rings) - 1):
        r0, r1 = s_rings[i], s_rings[i + 1]
        for j in range(7):
            jn = (j + 1) % 7
            bm_s.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm_s.faces.new(list(reversed(s_rings[0])))
    bm_s.faces.new(s_rings[-1])
    uv_l = bm_s.loops.layers.uv.verify()
    for f in bm_s.faces:
        for loop in f.loops:
            loop[uv_l].uv = s_uv[loop.vert]
    objs.append(_finalize_bmesh_obj(f"{bird_id}_saddle_cap", bm_s, pure_foam_mat, smooth=True, bevel_width=0.002))

    c_in = cfg["chord_in"]
    objs.append(
        _make_cambered_foam_sheet(
            f"{bird_id}_wing_bridge",
            [(-0.125, 0.08 + c_in * 0.44, 0.08 - c_in * 0.56, 0.242, 0.0), (0.125, 0.08 + c_in * 0.44, 0.08 - c_in * 0.56, 0.242, 0.0)],
            0.022,
            0.040,
            pure_foam_mat,
            (0.0, 0.08),
        )
    )
    for side in (-1, 1):
        objs.append(_make_chamfered_box(f"{bird_id}_servo_slot_{side}", (0.024, 0.056, 0.018), Vector((side * 0.144, -0.09, 0.236)), rot0, rubber_mat, 0.002, False))
    objs.append(_make_chamfered_box(f"{bird_id}_coax_tape", (0.048, 0.028, 0.004), Vector((0.012, 0.43, 0.251)), rot0, tape_mat, 0.0008, False))

    # 2. Head-Mounted DJI Air 3 Dual-Lens 3-Axis Gimbal Camera + Conformal Saddle + Velcro Strap
    hy, hz = 0.65, 0.242
    bm_m = bmesh.new()
    m_rings = []
    for y, zb, zt, hwb, hwt in (
        (hy - 0.11, 0.218, 0.256, 0.104, 0.082),
        (hy - 0.03, 0.216, 0.258, 0.110, 0.086),
        (hy + 0.05, 0.212, 0.256, 0.102, 0.080),
        (hy + 0.12, 0.194, 0.242, 0.084, 0.066),
    ):
        pts = [
            Vector((-hwb, y, zb)),
            Vector((-hwt, y, zt)),
            Vector((hwt, y, zt)),
            Vector((hwb, y, zb)),
            Vector((hwb * 0.72, y, zb - 0.012)),
            Vector((0.0, y, zb + 0.016)),
            Vector((-hwb * 0.72, y, zb - 0.012)),
        ]
        m_rings.append([bm_m.verts.new(p) for p in pts])
    for i in range(len(m_rings) - 1):
        r0, r1 = m_rings[i], m_rings[i + 1]
        for j in range(7):
            jn = (j + 1) % 7
            bm_m.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm_m.faces.new(list(reversed(m_rings[0])))
    bm_m.faces.new(m_rings[-1])
    objs.append(_finalize_bmesh_obj(f"{bird_id}_gimbal_saddle", bm_m, gimbal_black_mat, smooth=True, bevel_width=0.0025))

    bm_st = bmesh.new()
    strap_seg = 24
    st_r0, st_r1 = [], []
    s_zt, s_zb, s_hw = 0.259, -0.022, 0.111
    s_zm, s_hz = (s_zt + s_zb) * 0.5, (s_zt - s_zb) * 0.5
    for y_s, ring_acc in ((hy - 0.035, st_r0), (hy + 0.005, st_r1)):
        for j in range(strap_seg):
            a = (j / strap_seg) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            sx = math.copysign(abs(ca) ** 0.86, ca)
            sz = math.copysign(abs(sa) ** 0.90, sa)
            keel_taper = 1.0 - 0.28 * max(0.0, -sa)
            ring_acc.append(bm_st.verts.new(Vector((sx * s_hw * keel_taper, y_s, s_zm + sz * s_hz))))
    for j in range(strap_seg):
        jn = (j + 1) % strap_seg
        bm_st.faces.new((st_r0[j], st_r1[j], st_r1[jn], st_r0[jn]))
    strap_obj = _finalize_bmesh_obj(f"{bird_id}_velcro_strap", bm_st, rubber_mat, smooth=True)
    sol = strap_obj.modifiers.new("StrapThick", "SOLIDIFY")
    sol.thickness = 0.004
    sol.offset = 1.0
    bpy.context.view_layer.objects.active = strap_obj
    strap_obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=sol.name)
    strap_obj.select_set(False)
    objs.append(strap_obj)
    objs.append(_make_chamfered_box(f"{bird_id}_strap_buckle", (0.008, 0.048, 0.032), Vector((0.110, hy - 0.015, 0.125)), rot0, chrome_mat, 0.0015))

    for idx_d, (sx, sy) in enumerate(((-0.056, hy - 0.065), (-0.056, hy + 0.035), (0.056, hy - 0.065), (0.056, hy + 0.035))):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.011, location=Vector((sx, sy, hz + 0.022)))
        ball = bpy.context.active_object
        ball.name = f"{bird_id}_damper_{idx_d}"
        ball.data.materials.append(rubber_mat)
        for p in ball.data.polygons:
            p.use_smooth = True
        objs.append(ball)
        objs.append(_make_cylinder_between(f"{bird_id}_bolt_{idx_d}", Vector((sx * 1.20, sy, hz + 0.011)), Vector((sx * 1.20, sy, hz + 0.019)), 0.0048, 0.0048, chrome_mat, 10))

    for side in (-1, 1):
        fwd_dir = Vector((side * 0.24, 0.96, -0.06)).normalized()
        base_v = Vector((side * 0.080, hy + 0.078, hz - 0.012))
        p_front = base_v + fwd_dir * 0.034
        p_rim = base_v + fwd_dir * 0.036
        objs.append(_make_cylinder_between(f"{bird_id}_vis_pod_{side}", base_v, p_front, 0.020, 0.019, gimbal_black_mat, 20))
        objs.append(_make_cylinder_between(f"{bird_id}_vis_rim_{side}", p_front, p_rim, 0.019, 0.016, anodized_mat, 20))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.0135, location=p_front + (p_rim - p_front) * 0.4)
        vg = bpy.context.active_object
        vg.name = f"{bird_id}_vis_glass_{side}"
        vg.data.materials.append(lens_glass_mat)
        for p in vg.data.polygons:
            p.use_smooth = True
        objs.append(vg)

    objs.append(_make_chamfered_box(f"{bird_id}_gimbal_iso_plate", (0.136, 0.132, 0.012), Vector((0.0, hy - 0.012, hz + 0.032)), rot0, anodized_mat, 0.0025))
    cam_cy, cam_cz = hy + 0.112, hz + 0.094
    objs.append(_make_chamfered_box(f"{bird_id}_gimbal_riser", (0.044, 0.032, 0.068), Vector((0.0, cam_cy - 0.090, hz + 0.062)), rot0, anodized_mat, 0.0035))
    objs.append(_make_cylinder_between(f"{bird_id}_roll_motor", Vector((0.0, cam_cy - 0.096, cam_cz)), Vector((0.0, cam_cy - 0.066, cam_cz)), 0.032, 0.032, anodized_mat, 24))
    objs.append(_make_chamfered_box(f"{bird_id}_gimbal_crossbar", (0.172, 0.022, 0.028), Vector((0.0, cam_cy - 0.062, cam_cz)), rot0, anodized_mat, 0.0035))
    for side in (-1, 1):
        objs.append(_make_chamfered_box(f"{bird_id}_gimbal_arm_{side}", (0.016, 0.072, 0.028), Vector((side * 0.079, cam_cy - 0.030, cam_cz)), rot0, anodized_mat, 0.0035))
        objs.append(_make_cylinder_between(f"{bird_id}_pitch_drum_{side}", Vector((side * 0.063, cam_cy, cam_cz)), Vector((side * 0.088, cam_cy, cam_cz)), 0.042, 0.041, anodized_mat, 28))
        objs.append(_make_cylinder_between(f"{bird_id}_pitch_cap_{side}", Vector((side * 0.088, cam_cy, cam_cz)), Vector((side * 0.091, cam_cy, cam_cz)), 0.035, 0.033, gimbal_black_mat, 28))

    cam_w, cam_d, cam_h = 0.126, 0.134, 0.148
    objs.append(_make_chamfered_box(f"{bird_id}_dji_cam_body", (cam_w, cam_d, cam_h), Vector((0.0, cam_cy, cam_cz)), rot0, gimbal_black_mat, 0.019, True))
    for idx_f in range(5):
        objs.append(_make_chamfered_box(f"{bird_id}_cam_fin_{idx_f}", (cam_w * 0.66, 0.008, 0.010), Vector((0.0, cam_cy - 0.034 + idx_f * 0.017, cam_cz + cam_h * 0.50)), rot0, anodized_mat, 0.0015, False))

    front_y = cam_cy + cam_d * 0.50
    bz_w, bz_h, bar_t, bz_d = cam_w * 0.86, cam_h * 0.86, 0.010, 0.016
    bz_yc = front_y + bz_d * 0.42
    for b_name, b_sz, b_off in (
        ("top", (bz_w, bz_d, bar_t), Vector((0.0, 0.0, (bz_h - bar_t) * 0.5))),
        ("bot", (bz_w, bz_d, bar_t), Vector((0.0, 0.0, -(bz_h - bar_t) * 0.5))),
        ("left", (bar_t, bz_d, bz_h - bar_t * 1.6), Vector((-(bz_w - bar_t) * 0.5, 0.0, 0.0))),
        ("right", (bar_t, bz_d, bz_h - bar_t * 1.6), Vector(((bz_w - bar_t) * 0.5, 0.0, 0.0))),
        ("mid", (bz_w - bar_t * 1.2, bz_d * 1.04, bar_t * 1.05), Vector((0.0, 0.0005, -0.005))),
    ):
        objs.append(_make_chamfered_box(f"{bird_id}_cam_bezel_{b_name}", b_sz, Vector((b_off.x, bz_yc + b_off.y, cam_cz + b_off.z)), rot0, anodized_mat, 0.0022))

    objs.append(_make_chamfered_box(f"{bird_id}_cam_backplate", (bz_w - bar_t * 1.4, 0.004, bz_h - bar_t * 1.4), Vector((0.0, front_y + 0.001, cam_cz)), rot0, rubber_mat, 0.001, False))

    up_z = cam_cz + 0.027
    objs.append(_make_cylinder_between(f"{bird_id}_wide_ring", Vector((0.0, front_y + 0.001, up_z)), Vector((0.0, front_y + 0.009, up_z)), 0.0245, 0.0225, anodized_mat, 28))
    objs.append(_make_cylinder_between(f"{bird_id}_wide_ar", Vector((0.0, front_y + 0.0085, up_z)), Vector((0.0, front_y + 0.0110, up_z)), 0.0205, 0.0185, lens_coat_mat, 28))
    objs.append(_make_cylinder_between(f"{bird_id}_wide_baffle", Vector((0.0, front_y + 0.002, up_z)), Vector((0.0, front_y + 0.0105, up_z)), 0.0180, 0.0145, rubber_mat, 24))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, radius=0.0175, location=Vector((0.0, front_y + 0.0085, up_z)))
    up_g = bpy.context.active_object
    up_g.name = f"{bird_id}_wide_glass"
    up_g.scale = (1.0, 0.38, 1.0)
    up_g.data.materials.append(lens_glass_mat)
    for p in up_g.data.polygons:
        p.use_smooth = True
    objs.append(up_g)

    lo_z = cam_cz - 0.032
    objs.append(_make_cylinder_between(f"{bird_id}_tele_ring", Vector((-0.012, front_y + 0.001, lo_z)), Vector((-0.012, front_y + 0.009, lo_z)), 0.0180, 0.0162, anodized_mat, 24))
    objs.append(_make_cylinder_between(f"{bird_id}_tele_ar", Vector((-0.012, front_y + 0.0085, lo_z)), Vector((-0.012, front_y + 0.0105, lo_z)), 0.0150, 0.0132, lens_coat_mat, 24))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.0135, location=Vector((-0.012, front_y + 0.0082, lo_z)))
    lo_g = bpy.context.active_object
    lo_g.name = f"{bird_id}_tele_glass"
    lo_g.scale = (1.0, 0.36, 1.0)
    lo_g.data.materials.append(lens_glass_mat)
    for p in lo_g.data.polygons:
        p.use_smooth = True
    objs.append(lo_g)

    objs.append(_make_cylinder_between(f"{bird_id}_tof_rim", Vector((0.022, front_y + 0.001, lo_z)), Vector((0.022, front_y + 0.008, lo_z)), 0.0088, 0.0082, anodized_mat, 18))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.0068, location=Vector((0.022, front_y + 0.0072, lo_z)))
    tof_g = bpy.context.active_object
    tof_g.name = f"{bird_id}_tof_glass"
    tof_g.scale = (1.0, 0.35, 1.0)
    tof_g.data.materials.append(lens_glass_mat)
    for p in tof_g.data.polygons:
        p.use_smooth = True
    objs.append(tof_g)

    objs.append(_make_cylinder_between(f"{bird_id}_coax_a", Vector((0.010, hy - 0.105, 0.250)), Vector((0.012, 0.44, 0.246)), 0.0055, 0.0055, rubber_mat, 10))
    objs.append(_make_cylinder_between(f"{bird_id}_coax_b", Vector((0.012, 0.44, 0.246)), Vector((0.014, 0.34, 0.255)), 0.0055, 0.0055, rubber_mat, 10))
    objs.append(_make_cylinder_between(f"{bird_id}_vtx_stalk", Vector((0.0, -0.20, 0.246)), Vector((0.0, -0.225, 0.342)), 0.005, 0.005, rubber_mat, 12))
    objs.append(_make_cylinder_between(f"{bird_id}_vtx_can", Vector((0.0, -0.225, 0.342)), Vector((0.0, -0.234, 0.376)), 0.014, 0.014, gimbal_black_mat, 18))

    # 3. Gull-Wing Stepped Foam-Board Panels (with `wing_pivot_L/R` & `elbow_pivot_L/R`)
    sh_x, sh_y, sh_z = 0.115, 0.08, 0.242
    span_in, span_out = cfg["span_in"], cfg["span_out"]
    c_in, c_mid, c_tip = cfg["chord_in"], cfg["chord_mid"], cfg["chord_tip"]
    sw_in, sw_out = cfg["sweep_in"], cfg["sweep_out"]
    dz_in = math.tan(math.radians(cfg["dihedral_in_deg"])) * span_in
    dz_out = math.tan(math.radians(cfg["dihedral_in_deg"] + cfg["anhedral_out_deg"])) * span_out
    t_sheet, t_step = 0.021, 0.014

    for side in (-1, 1):
        sfx = "L" if side == -1 else "R"
        sh_piv = bpy.data.objects.new(f"wing_pivot_{sfx}", None)
        sh_piv.location = Vector((side * sh_x, sh_y, sh_z))
        bpy.context.collection.objects.link(sh_piv)
        objs.append(sh_piv)

        in_stations = []
        for frac in (0.0, 0.34, 0.72, 1.0):
            x = side * (span_in * frac)
            yle = c_in * 0.44 - sw_in * frac
            chord = c_in + (c_mid - c_in) * frac
            in_stations.append((x, yle, yle - chord, dz_in * frac, 0.0))
        if side < 0:
            in_stations.reverse()
        w_in = _make_cambered_foam_sheet(f"win_{sfx}", in_stations, t_sheet, 0.042, wing_foam_mat, (0.0, 0.42) if side > 0 else (0.42, 0.0))
        w_in.parent = sh_piv
        objs.append(w_in)

        kfm_stations = []
        for frac in (0.0, 0.50, 1.01):
            x = side * (span_in * frac)
            yle = c_in * 0.44 - sw_in * frac + 0.002
            chord = (c_in + (c_mid - c_in) * frac) * 0.58
            kfm_stations.append((x, yle, yle - chord, dz_in * frac + t_sheet * 0.80, 0.0))
        if side < 0:
            kfm_stations.reverse()
        kfm_obj = _make_cambered_foam_sheet(f"kfm_{sfx}", kfm_stations, t_step, 0.028, pure_foam_mat, (0.0, 0.40))
        kfm_obj.parent = sh_piv
        objs.append(kfm_obj)

        cuff_stations = []
        for frac in (0.88, 1.02):
            x = side * (span_in * frac)
            yle = c_in * 0.44 - sw_in * frac + 0.003
            chord = (c_in + (c_mid - c_in) * frac) * 1.01
            cuff_stations.append((x, yle, yle - chord, dz_in * frac - t_sheet * 0.52, 0.0))
        if side < 0:
            cuff_stations.reverse()
        cuff_obj = _make_cambered_foam_sheet(f"cuff_{sfx}", cuff_stations, 0.011, 0.040, pure_foam_mat, (0.36, 0.44))
        cuff_obj.parent = sh_piv
        objs.append(cuff_obj)

        el_piv = bpy.data.objects.new(f"elbow_pivot_{sfx}", None)
        el_piv.location = Vector((side * (span_in - 0.008), -sw_in, dz_in))
        el_piv.parent = sh_piv
        bpy.context.collection.objects.link(el_piv)
        objs.append(el_piv)

        out_raw = [
            (0.00, 0.000, c_mid, 0.00, 0.00),
            (0.38, 0.000, c_mid * 0.95 + c_tip * 0.05, 0.38, -0.008),
            (0.76, 0.005, c_mid * 0.35 + c_tip * 0.65, 0.76, -0.020),
            (0.90, 0.032, c_tip * 0.92, 0.90, -0.028),
            (0.96, 0.082, c_tip * 0.76, 0.96 + 0.06, -0.032),
            (1.00, 0.145, c_tip * 0.54, 1.00 + 0.24, -0.035),
        ]
        seq_out = list(reversed(out_raw)) if side < 0 else out_raw
        out_xf = []
        for fx, le_clip, ch, fz, tw in seq_out:
            x = side * (span_out * fx)
            yle = c_in * 0.44 - sw_out * fx - le_clip
            zb = dz_out * min(1.0, fx) + max(0.0, fz - fx) * 0.11
            out_xf.append((x, yle, yle - ch, zb, tw))
        w_out = _make_cambered_foam_sheet(f"wout_{sfx}", out_xf, t_sheet * 0.88, 0.034, wing_foam_mat, (0.42, 1.0) if side > 0 else (1.0, 0.42))
        w_out.parent = el_piv
        objs.append(w_out)

    # 4. Flat Delta Bird-Fan Foam Tail (with Black Hinge Lines) + Dorsal Vertical Fin
    y_root, t_len = -0.73, cfg["tail_len"]
    y_te = y_root - t_len
    hw_root, hw_te = 0.052, cfg["tail_hw"]
    z_tail, th = 0.044, 0.017

    bm_t = bmesh.new()
    s_vals = [-1.0, -0.825, -0.448, -0.08, 0.0, 0.08, 0.448, 0.825, 1.0]
    v_vals = [0.0, 0.25, 0.55, 0.85, 1.0]
    top_grid, bot_grid, uv_map = [], [], {}
    for v_f in v_vals:
        t_row, b_row = [], []
        hw = hw_root + (hw_te - hw_root) * v_f
        for idx_s, s_f in enumerate(s_vals):
            x = s_f * hw
            y_local = y_root - t_len * v_f
            pinch = 0.0026 if idx_s in (1, 2, 6, 7) and v_f > 0.05 else 0.0
            z_c = z_tail + 0.022 * v_f + 0.007 * abs(s_f) * v_f
            vt = bm_t.verts.new(Vector((x, y_local, z_c + th * 0.5 - pinch)))
            vb = bm_t.verts.new(Vector((x, y_local, z_c - th * 0.5 + pinch * 0.5)))
            uv_map[vt] = uv_map[vb] = (0.5 + 0.5 * s_f, v_f)
            t_row.append(vt)
            b_row.append(vb)
        top_grid.append(t_row)
        bot_grid.append(b_row)
    n_v, n_s = len(v_vals), len(s_vals)
    for iv in range(n_v - 1):
        for is_ in range(n_s - 1):
            bm_t.faces.new((top_grid[iv][is_], top_grid[iv][is_ + 1], top_grid[iv + 1][is_ + 1], top_grid[iv + 1][is_]))
            bm_t.faces.new((bot_grid[iv][is_], bot_grid[iv + 1][is_], bot_grid[iv + 1][is_ + 1], bot_grid[iv][is_ + 1]))
    for is_ in range(n_s - 1):
        bm_t.faces.new((top_grid[0][is_ + 1], top_grid[0][is_], bot_grid[0][is_], bot_grid[0][is_ + 1]))
        bm_t.faces.new((top_grid[-1][is_], top_grid[-1][is_ + 1], bot_grid[-1][is_ + 1], bot_grid[-1][is_]))
    for iv in range(n_v - 1):
        bm_t.faces.new((top_grid[iv][0], top_grid[iv + 1][0], bot_grid[iv + 1][0], bot_grid[iv][0]))
        bm_t.faces.new((top_grid[iv + 1][-1], top_grid[iv][-1], bot_grid[iv][-1], bot_grid[iv + 1][-1]))
    uv_lt = bm_t.loops.layers.uv.verify()
    for f in bm_t.faces:
        for loop in f.loops:
            loop[uv_lt].uv = uv_map[loop.vert]
    objs.append(_finalize_bmesh_obj(f"{bird_id}_fan_tail", bm_t, tail_foam_mat, smooth=False, bevel_width=0.0018))

    bm_f = bmesh.new()
    fin_h, fin_th = cfg["fin_h"], 0.017
    fin_profile = [
        (y_root - 0.04, z_tail + th * 0.45),
        (y_root - t_len * 0.60, z_tail + fin_h),
        (y_root - t_len * 0.67, z_tail + fin_h),
        (y_root - t_len * 0.84, z_tail + th * 0.45 + 0.016),
    ]
    left_v, right_v, f_uv = [], [], {}
    for fy, fz in fin_profile:
        vl = bm_f.verts.new(Vector((-fin_th * 0.5, fy, fz)))
        vr = bm_f.verts.new(Vector((fin_th * 0.5, fy, fz)))
        f_uv[vl] = f_uv[vr] = ((fy - y_te) / max(1e-4, t_len), (fz - z_tail) / max(1e-4, fin_h))
        left_v.append(vl)
        right_v.append(vr)
    bm_f.faces.new(left_v)
    bm_f.faces.new(list(reversed(right_v)))
    for i in range(len(fin_profile)):
        inext = (i + 1) % len(fin_profile)
        bm_f.faces.new((left_v[inext], left_v[i], right_v[i], right_v[inext]))
    uv_lf = bm_f.loops.layers.uv.verify()
    for f in bm_f.faces:
        for loop in f.loops:
            loop[uv_lf].uv = f_uv[loop.vert]
    objs.append(_finalize_bmesh_obj(f"{bird_id}_vertical_fin", bm_f, pure_foam_mat, smooth=False, bevel_width=0.002))

    for side in (-1, 1):
        objs.append(_make_chamfered_box(f"{bird_id}_horn_{side}", (0.004, 0.026, 0.024), Vector((side * 0.14, y_root - 0.16, z_tail - 0.016)), rot0, anodized_mat, 0.001, False))
        objs.append(_make_cylinder_between(f"{bird_id}_pushrod_{side}", Vector((side * 0.045, y_root + 0.12, 0.014)), Vector((side * 0.14, y_root - 0.15, z_tail - 0.024)), 0.0022, 0.0022, anodized_mat, 8))

    return objs


# ----------------------------------------------------------------------
# Part B: 3D-Modeled Industrial UAV Catapult Launch Port (`launcher_port.glb`)
# ----------------------------------------------------------------------
def build_uav_catapult_launch_port() -> list[bpy.types.Object]:
    """Build an inclined (+12.5 deg), 5.80 m long-rail UAV Catapult Launcher (`発射口レール`) with sliding shuttle.

    Length & Swept-Clearance Invariants:
      - Spans `y_rail = -1.15 m` (rear pneumatic breech) to `y_rail = +4.65 m` (front arrestor muzzle)
        = `5.80 m` total rail length (`3.67 m` of open twin-rail acceleration track ahead of the bird's beak!).
      - All static trough, rail, truss, and front muzzle surfaces stay strictly at `z_rail <= +0.004 m`
        (below the `z_rail = +0.016 m` tail control horns, `z_rail = +0.035 m` horizontal fan tail, and
        `z_rail = +0.230 m` gull-wings) so the entire `4.70 m` shuttle stroke has 100% zero collision.
      - All turntable mounting shoes stay within `r <= 0.76 m` of `(0, 0)` on the `r = 1.12 m` turntable,
        using a triangulated forward cantilever truss yoke to support the long forward boom.
    """
    gunmetal = _make_simple_mat("lp_gunmetal", (0.088, 0.105, 0.128, 1.0), metallic=0.80, roughness=0.32)
    armor_dark = _make_simple_mat("lp_armor_dark", (0.038, 0.045, 0.056, 1.0), metallic=0.60, roughness=0.42)
    steel_rail = _make_simple_mat("lp_steel_rail", (0.74, 0.78, 0.84, 1.0), metallic=0.95, roughness=0.16)
    copper_coil = _make_simple_mat("lp_copper_coil", (0.46, 0.25, 0.12, 1.0), metallic=0.86, roughness=0.28)
    amber_trim = _make_simple_mat("lp_amber", (0.95, 0.57, 0.12, 1.0), metallic=0.24, roughness=0.28)
    amber_led = _make_simple_mat(
        "lp_amber_led",
        (1.0, 0.68, 0.18, 1.0),
        metallic=0.0,
        roughness=0.16,
        emission_rgba=(1.0, 0.64, 0.14, 1.0),
        emission_strength=3.0,
    )
    cyan_led = _make_simple_mat(
        "lp_cyan_led",
        (0.28, 0.86, 1.0, 1.0),
        metallic=0.0,
        roughness=0.14,
        emission_rgba=(0.24, 0.82, 1.0, 1.0),
        emission_strength=2.6,
    )
    rubber_pad = _make_simple_mat("lp_rubber", (0.025, 0.027, 0.032, 1.0), metallic=0.02, roughness=0.78)

    objs: list[bpy.types.Object] = []
    pitch_rad = math.radians(RAIL_PITCH_DEG)
    rot_rail = Euler((pitch_rad, 0.0, 0.0), "XYZ")
    mat_rail = Matrix.Rotation(pitch_rad, 3, "X")
    piv = Vector((0.0, 0.0, RAIL_PIVOT_Z))
    rot0 = Euler((0.0, 0.0, 0.0), "XYZ")

    def _rp(x: float, y: float, z: float) -> Vector:
        return piv + mat_rail @ Vector((x, y, z))

    # 1. Heavy Turntable Azimuth Slewing Base, Anchor Bolts & Triangulated Cantilever Support Rig
    objs.append(_make_cylinder_between("lp_base_ring", Vector((0.0, 0.05, 0.002)), Vector((0.0, 0.05, 0.052)), 0.60, 0.56, armor_dark, 40))
    objs.append(_make_cylinder_between("lp_turret_hub", Vector((0.0, 0.05, 0.052)), Vector((0.0, 0.05, 0.108)), 0.44, 0.40, gunmetal, 36))
    objs.append(_make_chamfered_box("lp_deck_spine", (0.44, 1.32, 0.068), Vector((0.0, 0.10, 0.058)), rot0, armor_dark, 0.008))
    for k in range(12):
        ang = (k / 12.0) * math.tau + math.pi / 12.0
        bx, by = math.cos(ang) * 0.52, 0.05 + math.sin(ang) * 0.52
        objs.append(_make_cylinder_between(f"lp_anchor_bolt_{k}", Vector((bx, by, 0.048)), Vector((bx, by, 0.070)), 0.016, 0.016, steel_rail, 6, False))

    for side in (-1, 1):
        # Rear trunnion hinge pedestals under breech
        rear_foot = Vector((side * 0.17, -0.50, 0.065))
        rear_hinge = _rp(side * 0.17, -0.68, -0.325)
        objs.append(_make_cylinder_between(f"lp_rear_trunnion_{side}", rear_foot, rear_hinge, 0.042, 0.034, gunmetal, 16))
        objs.append(_make_chamfered_box(f"lp_rear_shoe_{side}", (0.078, 0.095, 0.055), rear_foot, rot0, armor_dark, 0.005))

        # Main twin hydraulic elevation actuators
        hyd_foot = Vector((side * 0.215, 0.16, 0.092))
        hyd_top = _rp(side * 0.215, 0.78, -0.325)
        hyd_mid = hyd_foot.lerp(hyd_top, 0.56)
        objs.append(_make_cylinder_between(f"lp_hyd_cyl_{side}", hyd_foot, hyd_mid, 0.038, 0.038, gunmetal, 18))
        objs.append(_make_cylinder_between(f"lp_hyd_rod_{side}", hyd_mid - (hyd_top - hyd_foot).normalized() * 0.04, hyd_top, 0.021, 0.021, steel_rail, 16))
        objs.append(_make_chamfered_box(f"lp_hyd_clevis_{side}", (0.068, 0.080, 0.058), hyd_foot, rot0, armor_dark, 0.005))

        # Forward diagonal cantilever truss outrigger + tension tie-rod supporting the 5.80 m boom at y_rail = +2.32 m
        fwd_foot = Vector((side * 0.175, 0.70, 0.068))
        fwd_yoke = _rp(side * 0.175, 2.32, -0.330)
        tie_anchor = Vector((side * 0.155, 0.22, 0.098))
        mid_brace_a = fwd_foot.lerp(fwd_yoke, 0.52)
        mid_brace_b = tie_anchor.lerp(fwd_yoke, 0.55)
        objs.append(_make_chamfered_box(f"lp_fwd_shoe_{side}", (0.082, 0.11, 0.056), fwd_foot, rot0, armor_dark, 0.005))
        objs.append(_make_cylinder_between(f"lp_cantilever_strut_{side}", fwd_foot, fwd_yoke, 0.036, 0.030, gunmetal, 16))
        objs.append(_make_cylinder_between(f"lp_tension_tie_{side}", tie_anchor, _rp(side * 0.155, 2.18, -0.325), 0.018, 0.018, steel_rail, 14))
        objs.append(_make_cylinder_between(f"lp_truss_web_{side}", mid_brace_a, mid_brace_b, 0.015, 0.015, armor_dark, 12))

    # Cross-beams tying left/right cantilever struts together
    objs.append(_make_cylinder_between("lp_cantilever_crossbar", _rp(-0.18, 2.32, -0.330), _rp(0.18, 2.32, -0.330), 0.026, 0.026, armor_dark, 14))
    objs.append(_make_chamfered_box("lp_mid_yoke_collar", (0.50, 0.16, 0.12), _rp(0.0, 2.32, -0.295), rot_rail, armor_dark, 0.006))

    # 2. 5.80 m Full-Length Open-Top Box-Girder Catapult Boom (`y_rail = -1.15 .. +4.65 m`)
    # Rear breech (`-1.15 .. +0.48`) has higher protective side cheeks (`z_rail = +0.002`);
    # Forward 4.17 m acceleration track (`+0.72 .. +4.65`) tapers down to sleek open-rail flanges (`z_rail = -0.072`)
    # so the bird's fuselage & DJI camera stand proud at the rear breech while 3.67 m of twin-rail ramp stretches ahead!
    bm_trough = bmesh.new()
    y_stations = [
        (-1.15, 0.002, 1.00),
        (-0.55, 0.002, 1.00),
        (0.42, 0.002, 1.00),
        (0.82, -0.074, 0.96),
        (2.32, -0.074, 0.96),
        (4.28, -0.074, 0.96),
        (4.52, -0.024, 1.04),
        (4.65, -0.020, 1.06),
    ]

    def _section_xz(z_top: float, w_scale: float) -> list[tuple[float, float]]:
        z_mid_out = min(z_top - 0.045, -0.055)
        z_mid_in = min(z_top - 0.052, -0.065)
        return [
            (-0.238 * w_scale, z_top),
            (-0.262 * w_scale, z_mid_out),
            (-0.252 * w_scale, -0.225),
            (-0.172 * w_scale, -0.335),
            (0.172 * w_scale, -0.335),
            (0.252 * w_scale, -0.225),
            (0.262 * w_scale, z_mid_out),
            (0.238 * w_scale, z_top),
            (0.196 * w_scale, z_top),
            (0.214 * w_scale, z_mid_in),
            (0.198 * w_scale, -0.210),
            (0.132 * w_scale, -0.272),
            (-0.132 * w_scale, -0.272),
            (-0.198 * w_scale, -0.210),
            (-0.214 * w_scale, z_mid_in),
            (-0.196 * w_scale, z_top),
        ]

    t_rings = []
    for yr, z_top, ws in y_stations:
        pts = _section_xz(z_top, ws)
        t_rings.append([bm_trough.verts.new(_rp(px, yr, pz)) for px, pz in pts])

    n_p = len(t_rings[0])
    for i in range(len(t_rings) - 1):
        r0, r1 = t_rings[i], t_rings[i + 1]
        for j in range(n_p):
            jn = (j + 1) % n_p
            bm_trough.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    for cap_r, rev in ((t_rings[0], True), (t_rings[-1], False)):
        half = n_p // 2
        for k in range(half - 1):
            q = (cap_r[k], cap_r[k + 1], cap_r[n_p - 1 - (k + 1)], cap_r[n_p - 1 - k])
            bm_trough.faces.new(list(reversed(q)) if rev else q)
    objs.append(_finalize_bmesh_obj("lp_armored_trough", bm_trough, gunmetal, smooth=False, bevel_width=0.004, bevel_segments=2))

    # Structural side truss ribs & sequential runway LED chevrons along the full 5.80 m boom
    rib_ys = [-0.96, -0.48, 0.00, 0.48, 0.96, 1.44, 1.92, 2.40, 2.88, 3.36, 3.84, 4.30]
    led_ys = [-0.72, -0.24, 0.24, 0.72, 1.20, 1.68, 2.16, 2.64, 3.12, 3.60, 4.06]
    for side in (-1, 1):
        for idx_r, yr in enumerate(rib_ys):
            rib_h = 0.245 if yr <= 0.50 else 0.195
            rib_zc = -0.145 if yr <= 0.50 else -0.180
            objs.append(
                _make_chamfered_box(
                    f"lp_ext_rib_{side}_{idx_r}",
                    (0.030, 0.044, rib_h),
                    _rp(side * 0.254, yr, rib_zc),
                    rot_rail,
                    armor_dark,
                    bevel=0.003,
                    smooth=False,
                )
            )
        for idx_l, yl in enumerate(led_ys):
            led_z = -0.110 if yl <= 0.50 else -0.155
            objs.append(
                _make_chamfered_box(
                    f"lp_chevron_led_{side}_{idx_l}",
                    (0.011, 0.20, 0.018),
                    _rp(side * 0.258, yl, led_z),
                    rot_rail,
                    amber_led if yl >= 3.0 else cyan_led,
                    bevel=0.002,
                    smooth=False,
                )
            )

        # Front Flared Muzzle Exit Collar (`発射口マズル`, y_rail = +4.54 m) + Hazard Amber Armor
        objs.append(
            _make_chamfered_box(
                f"lp_muzzle_cheek_amber_{side}",
                (0.056, 0.16, 0.235),
                _rp(side * 0.264, 4.56, -0.142),
                rot_rail,
                amber_trim,
                bevel=0.005,
            )
        )
        # Front hydraulic shuttle arrestor shock absorbers at muzzle end
        objs.append(_make_cylinder_between(f"lp_arrestor_cyl_{side}", _rp(side * 0.105, 4.32, -0.224), _rp(side * 0.105, 4.56, -0.224), 0.028, 0.028, armor_dark, 16))
        objs.append(_make_chamfered_box(f"lp_muzzle_stop_{side}", (0.054, 0.055, 0.054), _rp(side * 0.105, 4.30, -0.222), rot_rail, rubber_pad, 0.004))

        # Full-length 5.72 m polished chrome linear guide rails (`y_rail = -1.12 .. +4.60 m`)
        objs.append(_make_cylinder_between(f"lp_guide_rail_{side}", _rp(side * 0.105, -1.12, -0.226), _rp(side * 0.105, 4.60, -0.226), 0.017, 0.017, steel_rail, 16))

        # Rear high-pressure pneumatic accumulator cylinders flanking the breech (`y_rail = -1.30 .. -0.36 m`)
        objs.append(_make_cylinder_between(f"lp_pneumatic_tank_{side}", _rp(side * 0.145, -1.30, -0.220), _rp(side * 0.145, -0.36, -0.220), 0.058, 0.058, armor_dark, 20))
        objs.append(_make_cylinder_between(f"lp_tank_cap_{side}", _rp(side * 0.145, -1.34, -0.220), _rp(side * 0.145, -1.30, -0.220), 0.042, 0.056, gunmetal, 20))

    objs.append(_make_chamfered_box("lp_muzzle_chin_lip", (0.48, 0.16, 0.058), _rp(0.0, 4.57, -0.312), rot_rail, amber_trim, 0.006))
    objs.append(_make_chamfered_box("lp_breech_block", (0.48, 0.15, 0.27), _rp(0.0, -1.18, -0.175), rot_rail, armor_dark, 0.008))
    objs.append(_make_chamfered_box("lp_breech_amber_bumper", (0.38, 0.05, 0.08), _rp(0.0, -1.26, -0.195), rot_rail, amber_trim, 0.005))

    # 30 Linear Electromagnetic Stator Coils spanning the entire 5.5 m acceleration channel
    for idx_c in range(30):
        yc = -0.96 + idx_c * 0.182
        mat_c = copper_coil if idx_c % 2 == 0 else armor_dark
        objs.append(_make_chamfered_box(f"lp_stator_coil_{idx_c}", (0.145, 0.110, 0.024), _rp(0.0, yc, -0.248), rot_rail, mat_c, 0.003, False))

    # 3. Articulated High-Speed Sliding Catapult Shuttle Carriage (`launcher_shuttle` Empty at rail pivot)
    shuttle_piv = bpy.data.objects.new("launcher_shuttle", None)
    shuttle_piv.location = piv
    shuttle_piv.rotation_euler = rot_rail
    bpy.context.collection.objects.link(shuttle_piv)
    objs.append(shuttle_piv)

    sled_body = _make_chamfered_box("lp_shuttle_sled", (0.255, 0.34, 0.044), Vector((0.0, 0.04, -0.212)), rot0, gunmetal, 0.005)
    sled_body.parent = shuttle_piv
    objs.append(sled_body)

    latch_jaw = _make_chamfered_box("lp_shuttle_latch", (0.088, 0.16, 0.038), Vector((0.0, 0.05, -0.183)), rot0, steel_rail, 0.003)
    latch_jaw.parent = shuttle_piv
    objs.append(latch_jaw)

    pusher_fin = _make_chamfered_box("lp_shuttle_heel", (0.12, 0.045, 0.052), Vector((0.0, -0.09, -0.172)), rot0, amber_trim, 0.004)
    pusher_fin.parent = shuttle_piv
    objs.append(pusher_fin)

    for side in (-1, 1):
        pad = _make_chamfered_box(f"lp_shuttle_pad_{side}", (0.040, 0.26, 0.048), Vector((side * 0.084, 0.05, -0.170)), rot0, rubber_pad, 0.004)
        pad.parent = shuttle_piv
        objs.append(pad)

    return objs


def export_all() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Remove all legacy perched/multi-species bird GLBs
    for name in (
        "bird_falcon_flight.glb",
        "bird_falcon_perched.glb",
        "bird_eagle_flight.glb",
        "bird_eagle_perched.glb",
        "bird_swallow_flight.glb",
        "bird_swallow_perched.glb",
        "bird_foam_bird_perched.glb",
    ):
        p = os.path.join(OUT_DIR, name)
        if os.path.isfile(p):
            os.remove(p)

    # 1. Export legless bird_foam_bird_flight.glb
    clear_scene()
    build_legless_foam_bird("foam_bird")
    bird_path = os.path.join(OUT_DIR, "bird_foam_bird_flight.glb")
    bpy.ops.export_scene.gltf(filepath=bird_path, export_format="GLB", export_animations=False, export_yup=True)
    print(f"Exported Legless Foam-Board Camera Bird: {bird_path}")

    # 2. Export 3D UAV Catapult Launch Port launcher_port.glb
    clear_scene()
    build_uav_catapult_launch_port()
    port_path = os.path.join(OUT_DIR, "launcher_port.glb")
    bpy.ops.export_scene.gltf(filepath=port_path, export_format="GLB", export_animations=False, export_yup=True)
    print(f"Exported 3D UAV Catapult Launch Port: {port_path}")


if __name__ == "__main__":
    export_all()
