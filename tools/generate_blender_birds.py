"""Anatomical sculpted mechanical bird GLB generator for Blender 5.3 + Panda3D simplepbr.

Uses asymmetric avian cross sections and layered metal feathers
combined with 512x512 numpy-synthesized painted PBR texture maps (Albedo,
Roughness, Metallic, Tangent-Space Normal) for crisp plumage markings, fine aerospace
mecha panel grooves, rivets, layered scalloped wing feathers, recessed camera optics,
and articulated dual-strut hydraulic mechanical legs.
"""

from __future__ import annotations

import math
import os

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "models")
)


def clear_scene():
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


def _height_to_normal(height: np.ndarray, strength: float = 2.4) -> np.ndarray:
    """Convert a 2D height field [0..1] into a smooth tangent-space RGBA normal map."""
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5 * strength
    nz = np.ones_like(height)
    nx = -gx
    ny = -gy
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((height.shape[0], height.shape[1], 4), dtype=np.float32)
    out[..., 0] = nx * inv * 0.5 + 0.5
    out[..., 1] = ny * inv * 0.5 + 0.5
    out[..., 2] = nz * inv * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def _smoothstep(edge0, edge1, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / np.maximum(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _make_pbr_from_maps(
    name: str,
    albedo_arr: np.ndarray,
    rough_arr: np.ndarray,
    metal_arr: np.ndarray,
    height_arr: np.ndarray,
    normal_strength: float = 2.2,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    img_a = _pack_np_image(f"{name}_albedo", albedo_arr, non_color=False)
    # glTF packs Metallic (B) and Roughness (G) cleanly from separate image inputs
    h, w = rough_arr.shape
    r_rgba = np.ones((h, w, 4), dtype=np.float32)
    r_rgba[..., 0] = rough_arr
    r_rgba[..., 1] = rough_arr
    r_rgba[..., 2] = rough_arr
    img_r = _pack_np_image(f"{name}_rough", r_rgba, non_color=True)

    m_rgba = np.ones((h, w, 4), dtype=np.float32)
    m_rgba[..., 0] = metal_arr
    m_rgba[..., 1] = metal_arr
    m_rgba[..., 2] = metal_arr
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
    nmap.inputs["Strength"].default_value = 0.85
    nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_simple_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.75,
    roughness: float = 0.30,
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


# ----------------------------------------------------------------------
# 1024x1024 Clean Painted Side-Projected Body & Head PBR Atlas
# ----------------------------------------------------------------------
def make_body_pbr_material(bird_id: str, size: int = 512) -> bpy.types.Material:
    """Paint clean anatomical plumage + aerospace mecha armor panel lines onto side-projected UV (u=tail->beak, v=belly->crown)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]  # 0=tail, 1=beak
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]  # 0=belly, 1=crown
    uu = np.broadcast_to(u, (size, size))
    vv = np.broadcast_to(v, (size, size))

    albedo = np.ones((size, size, 4), dtype=np.float32)
    rough = np.full((size, size), 0.36, dtype=np.float32)
    metal = np.full((size, size), 0.28, dtype=np.float32)
    height = np.full((size, size), 0.65, dtype=np.float32)

    if bird_id == "eagle":
        # Golden/Bald Mechanical Eagle: crisp ivory-white head & scalloped mantle, dark charcoal-bronze armored body
        dorsal = np.array([0.10, 0.09, 0.10], dtype=np.float32)
        chest = np.array([0.16, 0.14, 0.14], dtype=np.float32)
        head_ivory = np.array([0.84, 0.80, 0.70], dtype=np.float32)
        gold_trim = np.array([0.86, 0.64, 0.18], dtype=np.float32)

        # Base dark armor body with subtle belly gradient
        top_w = _smoothstep(0.42, 0.58, vv)
        col = chest * (1.0 - top_w[..., None]) + dorsal * top_w[..., None]

        # Crisp scalloped white-ivory eagle hood & neck mantle (u > 0.64)
        scallop = 0.025 * np.sin(vv * math.pi * 8.0)
        hood_w = _smoothstep(0.62 + scallop, 0.66 + scallop, uu)
        col = col * (1.0 - hood_w[..., None]) + head_ivory * hood_w[..., None]

        # Gold accent collar line right at hood edge
        trim_w = np.exp(-((uu - (0.635 + scallop)) / 0.008) ** 2)
        col = col * (1.0 - trim_w[..., None]) + gold_trim * trim_w[..., None]
        metal = np.where(trim_w > 0.4, 0.85, np.where(hood_w > 0.5, 0.22, 0.58))
        rough = np.where(trim_w > 0.4, 0.22, 0.34)

    elif bird_id == "swallow":
        # Supersonic Metallic Swallow: deep cobalt dorsal, crimson-rust throat/forehead, crisp aerodynamic white belly
        cobalt = np.array([0.05, 0.16, 0.48], dtype=np.float32)
        white = np.array([0.86, 0.90, 0.94], dtype=np.float32)
        crimson = np.array([0.66, 0.16, 0.09], dtype=np.float32)
        dark_band = np.array([0.05, 0.08, 0.18], dtype=np.float32)

        dorsal_cut = 0.46 + 0.14 * _smoothstep(0.55, 0.82, uu)
        top_w = _smoothstep(dorsal_cut - 0.03, dorsal_cut + 0.03, vv)
        col = white * (1.0 - top_w[..., None]) + cobalt * top_w[..., None]

        # Crimson throat & forehead bib
        throat_w = _smoothstep(0.68, 0.72, uu) * (1.0 - _smoothstep(0.54, 0.60, vv))
        col = col * (1.0 - throat_w[..., None]) + crimson * throat_w[..., None]

        # Dark blue breast band separating crimson throat from white belly
        band_w = np.exp(-((uu - 0.68) / 0.022) ** 2) * (1.0 - top_w)
        col = col * (1.0 - band_w[..., None]) + dark_band * band_w[..., None]
        metal = np.where(top_w > 0.5, 0.64, 0.26)
        rough = np.where(top_w > 0.5, 0.24, 0.30)

    else:
        # Bronze mantle and light breast. The facial mask is part of the skull.
        chestnut = np.array([0.28, 0.17, 0.11], dtype=np.float32)
        armor_white = np.array([0.82, 0.85, 0.89], dtype=np.float32)

        # Curved dorsal chestnut back -> smoothly transitions up onto crown cap
        back_line = 0.48 + 0.24 * _smoothstep(0.58, 0.86, uu)
        dorsal_w = _smoothstep(back_line - 0.025, back_line + 0.025, vv)
        col = armor_white * (1.0 - dorsal_w[..., None]) + chestnut * dorsal_w[..., None]

        metal = np.where(dorsal_w > 0.5, 0.34, 0.28)
        rough = np.where(dorsal_w > 0.5, 0.40, 0.30)

    # --- Crisp Aerospace Mecha Panel Grooves (ONLY thin 1.5px clean recessed seams, ZERO cardboard noise!) ---
    seams = np.zeros((size, size), dtype=np.float32)

    # 3 subtle curved diagonal chest armor seam lines
    for u_c in (0.28, 0.45, 0.62):
        curve = u_c + 0.08 * np.sin(vv * math.pi)
        line = np.exp(-((uu - curve) / 0.0028) ** 2) * (1.0 - _smoothstep(0.56, 0.62, vv))
        seams = np.maximum(seams, line)

    # 2 clean longitudinal fuselage panel seams
    for v_c in (0.24, 0.42):
        line = np.exp(-((vv - v_c) / 0.0028) ** 2) * _smoothstep(0.14, 0.22, uu) * (1.0 - _smoothstep(0.68, 0.76, uu))
        seams = np.maximum(seams, line)

    # Fine head collar seam
    collar = np.exp(-((uu - 0.70) / 0.0026) ** 2) * _smoothstep(0.42, 0.48, vv)
    seams = np.maximum(seams, collar)

    # Subtle micro-rivets along chest seam intersections
    for u_r in (0.31, 0.48, 0.64):
        for v_r in (0.18, 0.32, 0.46):
            d2 = (uu - u_r) ** 2 + (vv - v_r) ** 2
            seams = np.maximum(seams, np.exp(-d2 / (0.0042 ** 2)) * 0.72)

    # Subtle soft shading from belly AO up to crown + crisp dark panel seams
    ao = 0.84 + 0.16 * _smoothstep(0.05, 0.40, vv)
    col = col * ao[..., None] * (1.0 - 0.58 * seams[..., None])
    height = height - 0.42 * seams

    albedo[..., :3] = col
    return _make_pbr_from_maps(f"{bird_id}_body_pbr", albedo, rough, metal, height, normal_strength=2.4)


# ----------------------------------------------------------------------
# 512x512 Clean Layered Scalloped Wing Feather PBR Atlas
# ----------------------------------------------------------------------
def make_wing_pbr_material(bird_id: str, size: int = 512) -> bpy.types.Material:
    """Paint 4 crisp overlapping feather armor tiers onto the folded wing shell (u=shoulder->tip, v=lower->upper edge)."""
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]  # 0=front/shoulder, 1=rear tip
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]  # 0=lower edge, 1=upper edge
    uu = np.broadcast_to(u, (size, size))
    vv = np.broadcast_to(v, (size, size))

    if bird_id == "eagle":
        cov_c = np.array([0.11, 0.10, 0.11], dtype=np.float32)
        bar_c = np.array([0.84, 0.62, 0.18], dtype=np.float32)
        prim_c = np.array([0.14, 0.14, 0.17], dtype=np.float32)
        edge_c = np.array([0.38, 0.34, 0.28], dtype=np.float32)
    elif bird_id == "swallow":
        cov_c = np.array([0.05, 0.16, 0.48], dtype=np.float32)
        bar_c = np.array([0.86, 0.92, 0.98], dtype=np.float32)
        prim_c = np.array([0.06, 0.09, 0.20], dtype=np.float32)
        edge_c = np.array([0.28, 0.56, 0.88], dtype=np.float32)
    else:
        cov_c = np.array([0.29, 0.18, 0.12], dtype=np.float32)
        bar_c = np.array([0.90, 0.92, 0.95], dtype=np.float32)
        prim_c = np.array([0.16, 0.18, 0.22], dtype=np.float32)
        edge_c = np.array([0.62, 0.66, 0.72], dtype=np.float32)

    albedo = np.ones((size, size, 4), dtype=np.float32)
    rough = np.full((size, size), 0.36, dtype=np.float32)
    metal = np.full((size, size), 0.45, dtype=np.float32)
    height = np.full((size, size), 0.55, dtype=np.float32)

    # Diagonal feather rows running cleanly from shoulder back toward tail
    diag = uu * 0.78 + (1.0 - vv) * 0.32

    # 1. Stepped primary flight feather blades (rear 60% of wing: 8 overlapping diagonal blades!)
    n_prim = 8.0
    blade_coord = (vv * n_prim + uu * 1.4) % 1.0
    blade_step = np.clip(blade_coord, 0.0, 1.0)
    blade_seam = np.exp(-((blade_coord - 0.04) / 0.032) ** 2)
    blade_highlight = np.exp(-((blade_coord - 0.11) / 0.055) ** 2)
    # Fine subtle feather barb sheen along primary blades
    barb_micro = 0.025 * np.sin((uu * 90.0 - vv * 35.0) * math.pi)

    col = prim_c[None, None, :] * (0.85 + 0.28 * blade_step[..., None])
    col = col + edge_c[None, None, :] * (0.35 * blade_highlight[..., None])
    col = col * (1.0 - 0.55 * blade_seam[..., None])
    height = 0.50 + 0.22 * blade_step - 0.35 * blade_seam + barb_micro

    # 2. High-contrast scalloped median wing-bar row (u around 0.26..0.44)
    scallop_bar = 0.038 * np.abs(np.sin(vv * math.pi * 6.0))
    in_bar = _smoothstep(0.24, 0.27, diag) * (1.0 - _smoothstep(0.39 + scallop_bar, 0.42 + scallop_bar, diag))
    bar_edge = np.exp(-((diag - (0.405 + scallop_bar)) / 0.012) ** 2)
    col = col * (1.0 - in_bar[..., None]) + bar_c[None, None, :] * in_bar[..., None]
    col = col * (1.0 - 0.42 * bar_edge[..., None])
    height = height + 0.14 * in_bar - 0.22 * bar_edge
    metal = np.where(in_bar > 0.5, 0.34, 0.62)

    # 3. Upper chestnut/species covert armor plates (front 30% of wing) with scalloped overlap
    scallop_cov = 0.030 * np.abs(np.sin(vv * math.pi * 5.0))
    in_cov = 1.0 - _smoothstep(0.26 + scallop_cov, 0.29 + scallop_cov, diag)
    cov_edge = np.exp(-((diag - (0.275 + scallop_cov)) / 0.012) ** 2)
    # Subtle second covert tier seam inside upper wing
    cov_sub = np.exp(-((diag - (0.14 + scallop_cov * 0.7)) / 0.008) ** 2) * in_cov
    col = col * (1.0 - in_cov[..., None]) + cov_c[None, None, :] * in_cov[..., None]
    col = col * (1.0 - 0.48 * cov_edge[..., None] - 0.32 * cov_sub[..., None])
    height = height + 0.18 * in_cov - 0.25 * cov_edge - 0.16 * cov_sub
    rough = np.where(in_cov > 0.5, 0.38, np.where(in_bar > 0.5, 0.28, 0.30))

    albedo[..., :3] = col
    return _make_pbr_from_maps(f"{bird_id}_wing_pbr", albedo, rough, metal, height, normal_strength=2.8)


def _species_profile(bird_id: str, perched: bool) -> dict:
    """Asymmetric anatomical side-profile stations: (y, z_top, z_bot, half_w) — compact tucked neck & level head!"""
    if bird_id == "eagle":
        scale = 1.14
        stations = [
            (-0.84, 0.02, -0.05, 0.07),
            (-0.62, 0.11, -0.10, 0.17),
            (-0.36, 0.21, -0.18, 0.28),
            (-0.08, 0.28, -0.25, 0.34),
            (0.18, 0.31, -0.23, 0.33),
            (0.36, 0.34, -0.13, 0.26),
            (0.46, 0.40, 0.02, 0.21),  # tucked strong raptor neck
            (0.54, 0.48, 0.14, 0.20),  # rear cranium
            (0.66, 0.44, 0.17, 0.146),
        ]
        head = (0.64, 0.335, 1.07)
        leg_h, hip_x, leg_s = 0.74, 0.15, 1.12
    elif bird_id == "swallow":
        scale = 1.05
        stations = [
            (-0.92, 0.01, -0.04, 0.05),
            (-0.66, 0.08, -0.09, 0.14),
            (-0.36, 0.16, -0.16, 0.22),
            (-0.04, 0.21, -0.20, 0.26),
            (0.24, 0.23, -0.18, 0.25),
            (0.42, 0.26, -0.09, 0.20),
            (0.52, 0.31, 0.02, 0.165),
            (0.62, 0.35, 0.10, 0.155),
            (0.72, 0.31, 0.12, 0.115),
        ]
        head = (0.695, 0.227, 0.84)
        leg_h, hip_x, leg_s = 0.58, 0.11, 0.80
    else:
        scale = 1.04
        stations = [
            (-0.80, 0.01, -0.05, 0.06),
            (-0.58, 0.10, -0.11, 0.16),
            (-0.32, 0.19, -0.205, 0.25),
            (-0.04, 0.25, -0.27, 0.30),
            (0.18, 0.28, -0.258, 0.30),
            (0.34, 0.32, -0.17, 0.26),
            (0.44, 0.38, -0.035, 0.218),
            (0.52, 0.45, 0.13, 0.192),
            (0.63, 0.40, 0.15, 0.142),
        ]
        head = (0.61, 0.315, 1.0)
        leg_h, hip_x, leg_s = 0.64, 0.135, 0.96

    tilt = math.radians(16.0 if perched else 0.0)
    return {
        "scale": scale,
        "stations": stations,
        "head": head,
        "leg_h": leg_h,
        "hip_x": hip_x,
        "leg_s": leg_s,
        "tilt": tilt,
    }


def _apply_subsurf(obj: bpy.types.Object, levels: int = 2):
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def _build_unified_bird_body(bird_id: str, cfg: dict, body_mat: bpy.types.Material) -> bpy.types.Object:
    """Build ONE sleek, seamless anatomical bird torso+neck+head with clean side-projected UV mapping."""
    bm = bmesh.new()
    stations = cfg["stations"]
    tilt = cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")
    seg = 28

    # Compute anatomical bounding range for side-projected UVs (before tilt so patterns align with spine!)
    y_min = stations[0][0]
    y_max = stations[-1][0]
    z_min = min(s[2] for s in stations)
    z_max = max(s[1] for s in stations)

    rv_list = []
    uv_coords = {}
    for y, z_top, z_bot, hw in stations:
        z_mid = (z_top + z_bot) * 0.5
        hz = (z_top - z_bot) * 0.5
        rv = []
        for j in range(seg):
            a = (j / seg) * math.tau
            # Subtle keel shaping: slightly fuller chest below, sleeker arched spine above
            ca = math.cos(a)
            sa = math.sin(a)
            px = ca * hw * (1.0 - 0.08 * sa)
            pz = z_mid + sa * hz
            raw = Vector((px, y, pz))
            v = bm.verts.new(rot @ raw)
            uv_u = (y - y_min) / max(1e-4, y_max - y_min)
            uv_v = (pz - z_min) / max(1e-4, z_max - z_min)
            uv_coords[v] = (uv_u, uv_v)
            rv.append(v)
        rv_list.append(rv)

    for i in range(len(rv_list) - 1):
        r0, r1 = rv_list[i], rv_list[i + 1]
        for j in range(seg):
            jn = (j + 1) % seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))

    # Smooth pole caps at tail root & beak root
    p_tail = bm.verts.new(rot @ Vector((0.0, y_min - 0.04, (stations[0][1] + stations[0][2]) * 0.5)))
    uv_coords[p_tail] = (0.0, 0.45)
    for j in range(seg):
        jn = (j + 1) % seg
        bm.faces.new((p_tail, rv_list[0][jn], rv_list[0][j]))

    p_beak = bm.verts.new(rot @ Vector((0.0, y_max + 0.03, (stations[-1][1] + stations[-1][2]) * 0.5)))
    uv_coords[p_beak] = (1.0, 0.72)
    for j in range(seg):
        jn = (j + 1) % seg
        bm.faces.new((p_beak, rv_list[-1][j], rv_list[-1][jn]))

    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = uv_coords[loop.vert]

    mesh = bpy.data.meshes.new(f"{bird_id}_body")
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(f"{bird_id}_body", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(body_mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    _apply_subsurf(obj, levels=2)
    return obj


def _lens_material(bird_id):
    """A shaded iris and pupil under a specular surface with a skylight reflection."""
    y, z = np.meshgrid(np.linspace(-64, 64, 192), np.linspace(-64, 64, 192))
    r = np.hypot(y, z)
    angle = np.arctan2(z, y)
    rgb = {
        "falcon": (.12, .45, .56),
        "eagle": (.89, .50, .12),
        "swallow": (.18, .37, .57),
    }[bird_id]
    pupil = {"falcon": 20, "eagle": 16, "swallow": 22}[bird_id]
    iris = _smoothstep(pupil - 1, pupil + 1, r) * (1 - _smoothstep(27, 32, r))
    fibres = .87 + .1 * np.cos(63 * angle + r * .2) + .08 * np.sin(112 * angle)
    iris *= fibres * (.29 + .65 * _smoothstep(-12, 21, -z))
    light = np.exp(-((y - 9) / 5) ** 2 - ((z - 6) / 3.8) ** 2)
    glint = np.exp(-((y + 4) / 18) ** 4 - ((z - 11 + .33 * y) / 2.2) ** 2)
    image = np.ones((*r.shape, 4))
    image[..., :3] = (.006, .012, .025) + iris[..., None] * rgb
    image[..., :3] += (1.9 * light + .37 * glint)[..., None] * (.85, .96, 1.)
    mat = _make_simple_mat("optic", (.01, .016, .024, 1.), .08, .18)
    tree = mat.node_tree
    surface = tree.nodes.get("Principled BSDF")
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = _pack_np_image("iris", image)
    tree.links.new(tex.outputs["Color"], surface.inputs["Base Color"])
    tree.links.new(tex.outputs["Color"], surface.inputs["Emission Color"])
    surface.inputs["Emission Strength"].default_value = .43
    return mat


def _smooth_sections(sections, samples=4):
    """Uniform cubic B-spline through a table of cross-section controls."""
    rows = np.asarray([sections[0], *sections, sections[-1]], dtype=float)
    out = []
    for a, b, c, d in zip(rows, rows[1:], rows[2:], rows[3:]):
        for i in range(samples):
            t = i / samples
            out.append(((1-t)**3*a + (4-6*t*t+3*t**3)*b + (1+3*t+3*t*t-3*t**3)*c + t**3*d)/6)
    out.append(rows[-1])
    return np.asarray(out)


def _plating():
    """One side-projected finish shared by the crown, cheek and brow plates."""
    y, z = np.meshgrid(np.linspace(-240, 240, 384), np.linspace(-240, 240, 384))
    rng = np.random.default_rng(37)
    grain = rng.normal(0, .016, y.shape) + rng.normal(0, .008, (len(z), 1))
    forward = y + .66*z - 190
    rear = y - .42*z + 87
    gap = np.minimum(abs(forward), abs(rear))
    cut = np.exp(-(gap / 1.25)**2) * _smoothstep(42, 65, z)
    for py, pz in ((129, 74), (96, 117), (-40, 84), (-52, 52), (-32, -54), (121, -67)):
        r = np.hypot(y-py, z-pz)
        cut += .87*np.exp(-((r-3.3)/1.15)**2) + .7*np.exp(-(r/1.9)**2)
    tint = .89 + grain - .68*cut + .09*np.exp(-((gap-2.5)/1.25)**2)
    color = np.ones((*y.shape, 4))
    color[..., :3] = tint[..., None]
    return _make_pbr_from_maps("satin", color, .41+grain, np.full_like(y, .38), .6+grain-.37*cut)


def _bake_head_shading(bm, layer):
    """Bake short-range occlusion between overlapping plates into vertex colours."""
    tree = BVHTree.FromBMesh(bm)
    rays = []
    for i in range(24):
        angle, z = i*2.39996, (i+.5)/24
        r = math.sqrt(1-z*z)
        rays.append(Vector((r*math.cos(angle), r*math.sin(angle), z)))
    for v in bm.verts:
        normal = v.normal
        orient = normal.to_track_quat("Z", "Y")
        origin = v.co + .0004*normal
        shadow = 0.
        for ray in rays:
            distance = tree.ray_cast(origin, orient @ ray, .048)[3]
            if distance is not None:
                shadow += (1-distance/.048)**2
        value = (1 - .86*shadow/len(rays))**2
        v[layer] = (*[c*value for c in v[layer][:3]], 1.)


def _build_head(bird_id, cfg, beak_mat):
    """Loft the cranium, eyelids and closed bill in a level head frame (mm)."""
    cy, cz, size = cfg["head"]
    center = Matrix.Rotation(cfg["tilt"], 3, "X") @ Vector((0, cy, cz))
    rot = Matrix.Rotation(math.radians(-2 if cfg["tilt"] else -8), 3, "X")
    # Skull: forward, crown, chin, half breadth. Bill: forward, seam height,
    # half breadth, upper and lower depths, downward turn of the cutting edge.
    if bird_id == "falcon":
        skull = [
            (-226, 33, -57, 45), (-163, 133, -178, 167), (-71, 162, -208, 196),
            (24, 156, -180, 190), (109, 132, -136, 161), (166, 92, -96, 119),
            (197, 49, -64, 82), (208, 9, -40, 43),
        ]
        bill = [
            (117, -27, 98, 75, 49, 0), (174, -27, 97, 89, 48, 0),
            (213, -29, 81, 89, 42, 3), (247, -33, 64, 73, 34, 10),
            (266, -36, 47, 57, 24, 26), (277, -46, 30, 41, 10, 45),
            (283, -62, 18, 26, 5, 66), (284, -83, 9, 14, 2, 88),
            (280, -103, 1, 2, 1, 105),
        ]
        cap, cheek, brow = (.077, .062, .058), (.63, .66, .65), (.19, .155, .12)
        eye_y, eye_z, cant = 89, 26, .20
    elif bird_id == "eagle":
        skull = [
            (-241, 52, -85, 60), (-156, 134, -188, 175), (-62, 154, -205, 198),
            (26, 145, -175, 193), (111, 126, -141, 165), (162, 103, -110, 134),
            (198, 55, -67, 86), (203, 12, -42, 50),
        ]
        bill = [
            (99, -29, 106, 70, 54, 0), (152, -25, 110, 93, 56, 0),
            (219, -23, 103, 103, 49, 2), (268, -23, 79, 97, 42, 9),
            (303, -30, 56, 79, 30, 24), (325, -51, 38, 56, 13, 49),
            (332, -83, 22, 35, 6, 76), (325, -109, 10, 18, 3, 93),
            (319, -126, 1, 2, 1, 118),
        ]
        cap, cheek, brow = (.74, .71, .61), (.60, .56, .48), (.84, .81, .72)
        eye_y, eye_z, cant = 90, 28, .29
    else:
        skull = [
            (-242, 18, -54, 34), (-169, 110, -136, 141), (-79, 147, -163, 185),
            (28, 152, -161, 188), (120, 111, -126, 155), (169, 67, -83, 114),
            (196, 21, -52, 79), (200, 3, -26, 51),
        ]
        bill = [
            (77, -33, 115, 41, 28, 0), (134, -30, 133, 50, 36, 0),
            (180, -26, 111, 52, 34, 0), (223, -24, 77, 41, 24, 2),
            (266, -27, 40, 24, 15, 6), (309, -36, 4, 4, 3, 12),
        ]
        cap, cheek, brow = (.023, .047, .105), (.41, .086, .037), (.055, .125, .21)
        eye_y, eye_z, cant = 84, 14, .075

    shell, face, crest = "crown", "cheek", "brow"
    paint = {shell: cap, face: cheek, crest: brow}
    satin = _plating()
    graphite = _make_simple_mat("mask", (.018, .024, .038, 1.), .36, .42)
    gasket = _make_simple_mat("recess", (.003, .005, .008, 1.), .16, .58)
    steel = _make_simple_mat("edge", (.16, .195, .21, 1.), .67, .32)
    ceres = {"falcon": (.52, .28, .044), "eagle": (.77, .39, .043), "swallow": (.045, .058, .09)}
    cere = _make_simple_mat("cere", (*ceres[bird_id], 1.), .32, .35)
    lens = _lens_material(bird_id)
    materials = [satin, graphite, gasket, steel, cere, lens, beak_mat]
    bm = bmesh.new()
    uv = {}
    tints = bm.verts.layers.float_color.new("paint")

    def loft(rings, material):
        """Connect equal-sized section rings and close both ends."""
        prev = None
        for i, points in enumerate(rings):
            ring = []
            for j, (x, y, z) in enumerate(points):
                v = bm.verts.new(center + rot @ (Vector((x, y, z)) * (size * .001)))
                mat = material(i, j) if callable(material) else material
                tint = paint.get(mat, (1., 1., 1.))
                if mat == beak_mat:
                    shade = 1. - .66 * (i / (len(rings)-1))**3
                    tint = (shade, shade, shade)
                v[tints] = (*tint, 1.)
                if mat == lens:
                    uv[v] = (.5 + (y-eye_y)/128, .5 + (z-eye_z)/128)
                else:
                    uv[v] = (.5 + y/480, .5 + z/480)
                ring.append(v)
            for j in range(len(ring)) if prev else ():
                f = bm.faces.new((prev[j-1], prev[j], ring[j], ring[j-1]))
                mat = material(i, j) if callable(material) else material
                f.material_index = materials.index(satin if mat in paint else mat)
            if prev is None:
                first = ring
            prev = ring
        for ring, i in ((first, 0), (prev, len(rings)-1)):
            mat = material(i, 0) if callable(material) else material
            bm.faces.new(ring).material_index = materials.index(satin if mat in paint else mat)

    profile = _smooth_sections(skull, 8)

    def hollow(y, z):
        return 10 * math.exp(-((y-eye_y)/52)**2 - ((z-eye_z)/41)**2)

    def side_x(y, z):
        top, bottom, width = (np.interp(y, profile[:, 0], c) for c in profile.T[1:])
        h = (2*z - top - bottom) / (top - bottom)
        return width * math.sqrt(max(.001, 1 - h*h)) - hollow(y, z)

    sections = []
    for y, top, bottom, width in profile:
        ring = []
        for j in range(64):
            theta = math.tau*j/64
            z = .5 * (top + bottom + (top-bottom)*math.sin(theta))
            x = math.cos(theta)*width
            ring.append((x - math.copysign(hollow(y, z), x), y, z))
        sections.append(ring)
    loft(sections, lambda i, j: face if 35 <= j <= 62 else shell)

    # Both mandibles share the same curved seam, even around the hook.
    mandible = _smooth_sections(bill, 5)

    def bill_point(row, angle):
        y, z, w, upper, lower, pitch = row
        a = math.radians(pitch)
        h = math.sin(angle) * (upper if angle >= 0 else lower)
        return w*math.cos(angle), y + h*math.sin(a), z + h*math.cos(a)

    sections = []
    for row in mandible:
        y, z, w = row[:3]
        gap = min(2, .06*w)
        ring = [bill_point(row, math.pi*j/20) for j in range(21)]
        ring.append((-.93*w, y, z-gap))
        ring.extend((.93*x, py, pz-2*gap) for x, py, pz in (
            bill_point(row, -math.pi*j/12) for j in range(12, -1, -1)))
        ring.append((.93*w, y, z-gap))
        sections.append(ring)

    def beak_colour(i, j):
        if j in (0, 21, 22, 35):
            return gasket
        if j > 22:
            return beak_mat if bird_id == "eagle" else graphite
        if i < 12:
            return cere
        return beak_mat

    loft(sections, beak_colour)

    # Fit thin, beveled plates directly to the skull. The section table gives
    # forward location, upper edge, lower edge and stand-off from the surface.
    def plate(side, material, controls, crown=3):
        rings = []
        for y, top, bottom, offset in _smooth_sections(controls):
            ring = []
            for t, bevel in ((0, -1.5), (.055, 0), (.21, .72), (.48, 1), (.8, .7),
                              (.965, 0), (1, -1.5), (.96, -3), (.04, -3)):
                z = bottom + t * (top-bottom)
                depth = offset + (bevel*crown if bevel >= 0 else bevel)
                ring.append((side * (side_x(y, z) + depth), y, z))
            rings.append(ring)
        loft(rings, material)

    def scute(side, base, controls):
        """Wrap a tapered plate around the head, including the crown and jaw."""
        rings = []
        for y, lo, hi, offset in _smooth_sections(controls):
            top, bottom, radius = (np.interp(y, profile[:, 0], c) for c in profile.T[1:])
            ring = []
            for t, bevel in ((0, -3), (.045, 0), (.22, 1), (.52, 2), (.82, 1), (.955, 0),
                             (1, -3), (.96, -8), (.53, -8), (.04, -8)):
                a = math.radians(lo + (hi-lo)*t)
                h = offset + bevel
                x = math.cos(a) * (radius+h)
                z = .5*(top+bottom) + math.sin(a)*(.5*(top-bottom)+h)
                ring.append((side*x, y, z))
            rings.append(ring)
        loft(rings, lambda i, j: graphite if j in (0, 7) else base)

    for side in (-1, 1):
        # Stagger thin, swept-back crown plates and continue them into the nape.
        for i in range(3):
            d = 16*i
            end = 124 - 27*i
            scute(side, shell if i != 1 else crest, [
                (-189+9*i, 18+d, 21+d, 9), (-146, 20+d, 42+d, 15),
                (-47, 35+d, 54+d, 9), (end-36, 44+d, 60+d, 5),
                (end, 50+d, 53+d, -5),
            ])
        scute(side, shell, [(-185, -7, -5, 5), (-134, -1, 24, 13), (-42, 10, 37, 7),
                             (21, 15, 24, 3), (50, 18, 19, -2)])
        for i in range(3):
            d = 14*i
            scute(side, face, [
                (-126+i*10, -34-d, -32-d, 10), (-74, -35-d, -18-d, 16),
                (17, -21-d, -7-d, 9), (103, -27-d, -9-d, 6),
                (160-i*10, -23-d, -20-d, -4),
            ])

        # Paired inset nostrils follow the bill surface, including its taper.
        for mat, radius, height in ((steel, 1., 1.8), (gasket, .74, 2.8)):
            rings = []
            for i in range(17):
                u = (i-8)/8
                center_index = 12 if bird_id == "swallow" else 9
                section = [np.interp(center_index + 1.5*radius*u, np.arange(len(c)), c) for c in mandible.T]
                spread = radius * .14 * math.sqrt(1.001-u*u)
                ring = []
                for j in range(10):
                    a = math.tau*j/10
                    x, py, pz = bill_point(section, .50 - .10*u + spread*math.cos(a))
                    ring.append((side * (x + height + .9*math.sin(a)), py, pz))
                rings.append(ring)
            loft(rings, mat)

        # Sweep the cheeks back into the neck, with species-specific markings.
        if bird_id == "falcon":
            plate(side, face, [(-137, -62, -65, 3), (-70, 4, -106, 8), (12, -4, -118, 6),
                               (66, -21, -65, 3), (101, -22, -25, 2)])
            plate(side, graphite, [(1, -140, -142, 15), (31, -70, -136, 17),
                                   (61, 9, -102, 16), (98, 7, -47, 13), (120, -7, -20, 9)])
        elif bird_id == "swallow":
            plate(side, graphite, [(-137, -8, -13, 3), (-40, 35, -62, 7),
                                   (95, 16, -43, 6), (157, -12, -21, 3)])
            plate(side, steel, [(-158, -58, -64, 10), (-58, -39, -62, 11),
                                (31, -32, -42, 9), (71, -25, -28, 7)])

        def orbit(material, sections, bulge):
            plate(side, material, [(eye_y+y, eye_z+top-cant*y, eye_z+bottom-cant*y, offset)
                                   for y, top, bottom, offset in sections], bulge)

        orbit(graphite, [(-202, -3, -6, 4), (-102, 12, -41, 7), (-34, 29, -53, 11),
                         (18, 26, -46, 12), (59, 18, -34, 8), (95, 5, -8, -3)], 4)
        orbit(gasket, [(-78, 4, 1, 11), (-39, 24, -34, 17), (0, 25, -45, 18),
                       (46, 19, -27, 15), (64, 10, -1, 12)], 5)
        orbit(lens, [(-44, 4, 1, 19), (-27, 17, -23, 22), (-5, 21, -36, 24),
                     (22, 18, -25, 23), (43, 8, 0, 19)], 7)
        # The brow is the overhanging edge of the crown. Fade the outer
        # surface into the forehead and leave a shadow line above the lens.
        rings = []
        for y, edge, rise, depth in _smooth_sections([
            (-158, -19, .03, 3), (-93, -10, .68, 9), (25, 12, .76, 17),
            (89, 18, .84, 32), (126, 16, .78, 24), (160, 9, .65, 14), (185, 8, .09, 1)
        ]):
            low = eye_z + edge + cant * (eye_y-y)
            high = np.interp(y, profile[:, 0], profile[:, 1])
            ring = []
            for t, w in ((0, .82), (.04, 1), (.16, 1), (.39, .69), (.74, .35), (.96, .19),
                         (1, .06), (.94, -.27), (.48, -.16), (.05, -.21)):
                z = low + t*rise*(high-low)
                ring.append((side*(side_x(y, z) + w*depth), y, z))
            rings.append(ring)
        loft(rings, lambda i, j: graphite if j in (0, 1) else crest)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    _bake_head_shading(bm, tints)
    layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        f.smooth = True
        for loop in f.loops:
            loop[layer].uv = uv[loop.vert]
    mesh = bpy.data.meshes.new(f"{bird_id}_head")
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    for mat in materials:
        mesh.materials.append(mat)
    return obj



def _make_cylinder_between(
    name: str,
    p0: Vector,
    p1: Vector,
    r0: float,
    r1: float,
    mat: bpy.types.Material,
    segs: int = 12,
) -> bpy.types.Object:
    diff = p1 - p0
    quat = Vector((0, 1, 0)).rotation_difference(diff.normalized())
    bm = bmesh.new()
    rv_list = []
    for t, r in ((0.0, r0 * 0.9), (0.08, r0), (0.92, r1), (1.0, r1 * 0.9)):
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
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def _add_plume(bm, uv_map, surface):
    """Sweep a closed, tapered plate over a wing surface, sharing the wing's UV atlas."""
    rings = []
    for t, width in ((0, 0.40), (0.12, 0.90), (0.38, 1.0), (0.72, 0.96),
                     (0.91, 0.81), (0.98, 0.46), (1, 0.07)):
        ring = []
        for cross, ridge in ((-1, 0), (-0.72, 0.56), (0.15, 1), (0.87, 0.36),
                             (1, 0), (0, -0.65)):
            point, uv = surface(t, cross * width, ridge)
            vert = bm.verts.new(point)
            uv_map[vert] = uv
            ring.append(vert)
        if rings:
            prev = rings[-1]
            for j in range(len(ring)):
                bm.faces.new((prev[j - 1], prev[j], ring[j], ring[j - 1]))
        rings.append(ring)
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _build_mantle(bird_id, cfg, frame_mat):
    """Offset successive rows of overlapping plates along the body cross sections."""
    stations = np.array(cfg["stations"])
    transform = Matrix.Rotation(cfg["tilt"], 3, "X")
    palette = {
        "falcon": ((.19, .132, .10), (.62, .66, .68), (.15, .165, .185)),
        "eagle": ((.73, .69, .60), (.23, .195, .16), (.083, .066, .05)),
        "swallow": ((.034, .071, .133), (.68, .76, .80), (.045, .095, .145)),
    }[bird_id]
    materials = [frame_mat]
    for k, rgb in enumerate(palette):
        for variant, value in enumerate((.54, .81, 1.)):
            materials.append(_make_simple_mat(
                f"mantle_{k}_{variant}", (*[v*value for v in rgb], 1.0),
                metallic=.51, roughness=.32+.055*variant,
            ))

    bm = bmesh.new()
    uvmap = {}
    shift = cfg["head"][0] - .61

    # Arc zero faces the side, positive angles point towards the crown.
    def plate_point(t, w, ridge):
        y = start + (end-start)*t + .016*w*t
        _, top, bottom, radius = [np.interp(y, stations[:, 0], c) for c in stations.T]
        phi = angle + span*w + drift*t
        s, c = math.sin(phi), math.cos(phi)
        # Slide each root under the preceding shell. Free tips follow the
        # curvature rather than lifting away from the contour at the neck.
        offset = lift*(.38+.62*t) + .009*ridge - .019*(1.-t)**5
        x = c*(radius*(1.-.08*s)+offset)
        z = (top+bottom)*.5 + s*((top-bottom)*.5+offset)
        return transform @ Vector((side*x, y, z)), (t, w)

    def layer(y0, y1, low, high, count, sweep, base, depth):
        nonlocal start, end, angle, span, drift, lift
        delta = (high-low)/count
        for i in range(count):
            start = y0 - .008*(i%2)
            end = y1 - .014*math.sin(i*2.4) - .036*math.sin(math.pi*i/count)
            angle = low + (i+.5)*delta
            span, drift, lift = delta*.56, sweep, depth
            at = len(bm.faces)
            _add_plume(bm, uvmap, plate_point)
            bm.faces.ensure_lookup_table()
            for j in range(at, len(bm.faces)):
                side_index = (j-at)%6
                bm.faces[j].material_index = (0 if side_index in (0,5) else
                    1+base*3+(i*5+count)%3)

    start = end = angle = span = drift = lift = 0.
    for side in (-1, 1):
        layer(.34, .045, .47, 1.56, 4, .07, 2, .022)
        layer(.45+shift, .215, -.06, 1.55, 6, .04, 0, .023)
        layer(.56+shift, .37+shift, .24, 1.54, 4, .035, 0, .028)
        layer(.31, .052, -1.56, -.24, 4, -.05, 1, .016)
        layer(.412+shift, .19, -1.56, -.14, 4, -.035, 1, .027)
        layer(.525+shift, .322+shift, -1.5, .14, 5, -.12, 2, .027)
        layer(.60+shift, .427+shift, -1.28, -.03, 5, -.04, 1 if bird_id != "eagle" else 0, .021)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(f"{bird_id}_mantle")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.collection.objects.link(obj)
    for mat in materials:
        obj.data.materials.append(mat)
    for face in obj.data.polygons:
        face.use_smooth = True
    _apply_subsurf(obj, 1)
    return obj



def _build_sleek_folded_wings(
    bird_id: str,
    cfg: dict,
    wing_mat: bpy.types.Material,
    led_mat: bpy.types.Material,
    frame_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Fit overlapping coverts and primaries to each curved wing shell."""
    objs = []
    tilt = cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")
    hw_max = max(s[3] for s in cfg["stations"])
    w_len = 1.15 if bird_id == "swallow" else (1.08 if bird_id == "eagle" else 1.00)

    # Folded wing stations: (y, x_inner_offset, x_outer_thick, z_top, z_bot) tapering smoothly at front shoulder
    wing_stations = [
        (0.30, hw_max * 0.68, 0.012, 0.18, 0.09),
        (0.14, hw_max * 0.91, 0.064, 0.23, -0.03),
        (-0.12, hw_max * 0.90, 0.064, 0.20, -0.09),
        (-0.38, hw_max * 0.75, 0.050, 0.14, -0.10),
        (-0.62 * w_len, hw_max * 0.54, 0.035, 0.08, -0.08),
        (-0.86 * w_len, hw_max * 0.30, 0.022, 0.03, -0.05),
        (-1.04 * w_len, hw_max * 0.16, 0.010, 0.00, -0.03),
    ]

    for side in (-1, 1):
        bm = bmesh.new()
        rv_list = []
        uv_map = {}
        n_st = len(wing_stations)
        for i, (y, x_in, x_th, z_t, z_b) in enumerate(wing_stations):
            u_val = i / (n_st - 1)
            z_m = (z_t + z_b) * 0.5
            hz = (z_t - z_b) * 0.5
            # 10-point sleek convex airfoil cross-section conforming cleanly to flank
            pts_local = []
            for j in range(12):
                a = (j / 12.0) * math.tau
                # Outer face protrudes outward (+side * x_th), inner face tucks smoothly inside body flank
                ca = math.cos(a)
                sa = math.sin(a)
                out_w = x_th if ca >= 0 else x_th * 0.45
                px = side * (x_in + ca * out_w)
                pz = z_m + sa * hz
                v = bm.verts.new(rot @ Vector((px, y, pz)))
                uv_map[v] = (u_val, (sa * 0.5 + 0.5))
                pts_local.append(v)
            rv_list.append(pts_local)

        for i in range(n_st - 1):
            r0, r1 = rv_list[i], rv_list[i + 1]
            for j in range(12):
                jn = (j + 1) % 12
                if side > 0:
                    bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
                else:
                    bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
        bm.faces.new(list(reversed(rv_list[0])) if side > 0 else rv_list[0])
        bm.faces.new(rv_list[-1] if side > 0 else list(reversed(rv_list[-1])))

        # Follow the elliptical flank at each station. Embed each feather root
        # and raise the shorter row just above the long feathers beneath it.
        def folded_point(t, cross, ridge):
            u = start + (end - start) * t
            station = u * (n_st - 1)
            k = min(int(station), n_st - 2)
            a, b = wing_stations[k:k + 2]
            y, x_in, depth, top, bottom = (p + (q - p) * (station - k) for p, q in zip(a, b))
            v = 0.07 + 0.86 * (idx + 0.5 + 0.62 * cross) / count - 0.045 * t
            z = bottom + (top - bottom) * v
            x = x_in + depth * math.sqrt(max(0, 4 * v * (1 - v)))
            x += lift * min(1, 4 * t) + ridge * 0.009 - 0.018 * (1 - t) ** 6
            return rot @ Vector((side * x, y, z)), (u, v)

        for count, start, stop, lift in ((8, 0.19, 0.99, 0.006), (6, 0.08, 0.45, 0.016)):
            for idx in range(count):
                end = stop - (0.12 if count == 8 else 0.085) * (1 - idx / count)
                _add_plume(bm, uv_map, folded_point)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            for loop in f.loops:
                loop[uv_layer].uv = uv_map[loop.vert]

        mesh = bpy.data.meshes.new(f"{bird_id}_fold_wing_{side}")
        bm.normal_update()
        bm.to_mesh(mesh)
        bm.free()
        w_obj = bpy.data.objects.new(f"{bird_id}_fold_wing_{side}", mesh)
        bpy.context.collection.objects.link(w_obj)
        w_obj.data.materials.append(wing_mat)
        for p in w_obj.data.polygons:
            p.use_smooth = True
        _apply_subsurf(w_obj, levels=2)
        objs.append(w_obj)

        # Sleek glowing cyan mechanical accent strip neatly nested along lower wing hinge
        p0 = rot @ Vector((side * (hw_max * 0.96), 0.12, -0.02))
        p1 = rot @ Vector((side * (hw_max * 0.84), -0.26, -0.09))
        objs.append(_make_cylinder_between(f"{bird_id}_led_{side}", p0, p1, 0.008, 0.006, led_mat, segs=8))

        # Subtle dark mechanical hinge collar tucked cleanly inside front shoulder recess
        h_loc = rot @ Vector((side * (hw_max * 0.78), 0.22, 0.08))
        bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.024, depth=0.035, location=h_loc)
        hinge = bpy.context.active_object
        hinge.rotation_euler = Euler((tilt, math.radians(90), 0.0), "XYZ")
        hinge.data.materials.append(frame_mat)
        objs.append(hinge)

    return objs


def _make_feather_blade(
    name: str,
    length: float,
    width: float,
    thick: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    bm = bmesh.new()
    rv_list = []
    uv_map = {}
    for i in range(6):
        t = i / 5.0
        x = t * length
        w = width * (1.0 - 0.65 * (t ** 1.6))
        th = thick * (1.0 - 0.55 * t)
        y_sw = -0.10 * length * (t ** 1.3)
        pts = [
            Vector((x, y_sw + w * 0.50, 0.0)),
            Vector((x, y_sw + w * 0.12, th * 0.65)),
            Vector((x, y_sw - w * 0.50, 0.0)),
            Vector((x, y_sw + w * 0.10, -th * 0.40)),
        ]
        rv = []
        for j, p in enumerate(pts):
            v = bm.verts.new(p)
            uv_map[v] = (t, j / 3.0)
            rv.append(v)
        rv_list.append(rv)
    for i in range(5):
        r0, r1 = rv_list[i], rv_list[i + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm.faces.new(list(reversed(rv_list[0])))
    bm.faces.new(rv_list[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = uv_map[loop.vert]
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    _apply_subsurf(obj, levels=1)
    return obj


def _build_tail(bird_id: str, cfg: dict, wing_mat: bpy.types.Material) -> list[bpy.types.Object]:
    objs = []
    tilt = cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")
    y_tail = cfg["stations"][0][0]

    if bird_id == "swallow":
        for side in (-1, 1):
            for layer in range(2):
                tb = _make_feather_blade(f"sw_tail_{side}_{layer}", 0.92 - layer * 0.16, 0.11, 0.016, wing_mat)
                tb.location = rot @ Vector((side * 0.03, y_tail + 0.04, -0.01 + layer * 0.01))
                tb.rotation_euler = Euler((tilt + 0.06, 0.0, math.radians(-90 + side * (22 - layer * 9))), "XYZ")
                objs.append(tb)
    else:
        count = 7 if bird_id == "eagle" else 5
        spread = 20.0 if bird_id == "eagle" else 13.0
        t_len = 0.78 if bird_id == "eagle" else 0.64
        for idx in range(count):
            frac = (idx / (count - 1)) * 2.0 - 1.0
            tb = _make_feather_blade(f"{bird_id}_tail_{idx}", t_len * (1.0 - 0.08 * abs(frac)), 0.125, 0.018, wing_mat)
            tb.location = rot @ Vector((frac * 0.055, y_tail + 0.06, -0.01 + (1.0 - abs(frac)) * 0.008))
            tb.rotation_euler = Euler((tilt + 0.05, 0.0, math.radians(-90 - frac * spread)), "XYZ")
            objs.append(tb)
    return objs


def _build_hydraulic_legs(
    bird_id: str,
    cfg: dict,
    thigh_mat: bpy.types.Material,
    frame_mat: bpy.types.Material,
    chrome_mat: bpy.types.Material,
    claw_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    objs = []
    leg_h, hip_x, s = cfg["leg_h"], cfg["hip_x"], cfg["leg_s"]
    for side in (-1, 1):
        hip = Vector((side * hip_x, -0.02, leg_h * 0.82))
        hock = Vector((side * hip_x * 0.90, -0.18, leg_h * 0.40))
        ankle = Vector((side * hip_x * 0.90, 0.02, 0.038))

        objs.append(_make_cylinder_between(f"thigh_{side}", hip, hip.lerp(hock, 0.68), 0.065 * s, 0.042 * s, thigh_mat, 14))
        objs.append(_make_cylinder_between(f"thigh_c_{side}", hip.lerp(hock, 0.50), hock, 0.032 * s, 0.024 * s, frame_mat, 12))

        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.036 * s, depth=0.055 * s, location=hock)
        drum = bpy.context.active_object
        drum.rotation_euler = Euler((0.0, math.radians(90), 0.0), "XYZ")
        drum.data.materials.append(frame_mat)
        objs.append(drum)

        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.017 * s, depth=0.066 * s, location=hock)
        cap = bpy.context.active_object
        cap.rotation_euler = Euler((0.0, math.radians(90), 0.0), "XYZ")
        cap.data.materials.append(chrome_mat)
        objs.append(cap)

        # Dual hydraulic shin strut + chrome piston
        objs.append(_make_cylinder_between(f"shin_{side}", hock, ankle, 0.023 * s, 0.018 * s, frame_mat, 12))
        p_top = hock + Vector((0.0, -0.022 * s, 0.012 * s))
        p_mid = hock.lerp(ankle, 0.52) + Vector((0.0, -0.020 * s, 0.0))
        p_bot = ankle + Vector((0.0, -0.017 * s, 0.018 * s))
        objs.append(_make_cylinder_between(f"pist_c_{side}", p_top, p_mid, 0.013 * s, 0.012 * s, frame_mat, 10))
        objs.append(_make_cylinder_between(f"pist_r_{side}", p_mid, p_bot, 0.008 * s, 0.008 * s, chrome_mat, 10))

        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.024 * s, location=ankle)
        bpy.context.active_object.data.materials.append(frame_mat)
        objs.append(bpy.context.active_object)

        for ang, t_len in ((-30.0, 0.17 * s), (0.0, 0.20 * s), (30.0, 0.17 * s), (180.0, 0.13 * s)):
            rad = math.radians(ang)
            fwd = Vector((math.sin(rad), math.cos(rad), 0.0))
            j1 = ankle + fwd * (t_len * 0.42) + Vector((0, 0, -0.007))
            j2 = ankle + fwd * (t_len * 0.78) + Vector((0, 0, -0.015))
            tip = ankle + fwd * t_len + Vector((0, 0, -0.036))
            objs.append(_make_cylinder_between(f"t1_{side}_{int(ang)}", ankle, j1, 0.014 * s, 0.012 * s, frame_mat, 10))
            objs.append(_make_cylinder_between(f"t2_{side}_{int(ang)}", j1, j2, 0.012 * s, 0.010 * s, frame_mat, 10))
            objs.append(_make_cylinder_between(f"cl_{side}_{int(ang)}", j2, tip, 0.010 * s, 0.003 * s, claw_mat, 10))
            for jpt in (j1, j2):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.012 * s, location=jpt)
                bpy.context.active_object.data.materials.append(chrome_mat)
                objs.append(bpy.context.active_object)
    return objs


def _make_flight_wing_panel(
    name: str,
    span: float,
    root_chord: float,
    tip_chord: float,
    sweep_y: float,
    dihedral_z: float,
    thickness: float,
    mat: bpy.types.Material,
    side: int,
    outer: bool,
) -> bpy.types.Object:
    bm = bmesh.new()
    rv_list = []
    uv_map = {}
    for i in range(7):
        t = i / 6.0
        x = t * span
        le_y = root_chord * 0.50 - sweep_y * (t ** 1.35)
        chord = root_chord * (1.0 - t) + tip_chord * t
        te_y = le_y - chord
        mid_y = (le_y + te_y) * 0.5
        z_b = dihedral_z * t + 0.04 * math.sin(t * math.pi * 0.8)
        th = thickness * (1.0 - 0.62 * t)
        pts = [
            Vector((x, le_y, z_b)),
            Vector((x, le_y * 0.62 + mid_y * 0.38, z_b + th * 0.65)),
            Vector((x, mid_y, z_b + th * 0.45)),
            Vector((x, te_y, z_b - th * 0.04)),
            Vector((x, te_y * 0.55 + mid_y * 0.45, z_b - th * 0.25)),
            Vector((x, le_y * 0.55 + mid_y * 0.45, z_b - th * 0.35)),
        ]
        rv = []
        for j, p in enumerate(pts):
            v = bm.verts.new(p)
            uv_map[v] = (t, j / 5.0)
            rv.append(v)
        rv_list.append(rv)
    for i in range(6):
        r0, r1 = rv_list[i], rv_list[i + 1]
        for j in range(6):
            jn = (j + 1) % 6
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm.faces.new(list(reversed(rv_list[0])))
    bm.faces.new(rv_list[-1])

    # Construct the skin and feathers together in panel coordinates, then
    # mirror the entire panel so the left roots follow the same arc as the right.
    count = 9 if outer else 7

    def flight_point(t, cross, ridge):
        f = (idx + 0.5) / count
        reach = 0.06 + 0.21 * f if outer else 0.055
        s = (0.02 + f * 0.84 if outer else 0.02 + f * 0.95) + reach * t
        s += cross * 0.64 / count
        station = min(1.0, max(0.0, s))
        chord = root_chord * (1 - station) + tip_chord * station
        leading = 0.5 * root_chord - sweep_y * station ** 1.35
        trailing = leading - chord
        y = trailing + chord * 0.44 * (1 - t) - root_chord * (0.24 - 0.10 * f) * t
        z = dihedral_z * station + 0.04 * math.sin(station * math.pi * 0.8)
        z += (0.14 - 0.21 * t) * thickness * (1 - 0.62 * station) + ridge * 0.013
        return Vector((span * s, y, z)), (0.54 + 0.44 * t, (idx + 0.5 + cross * 0.4) / count)

    for idx in range(count):
        _add_plume(bm, uv_map, flight_point)
    if side < 0:
        for vert in bm.verts:
            vert.co.x *= -1
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        for loop in f.loops:
            loop[uv_layer].uv = uv_map[loop.vert]
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    _apply_subsurf(obj, levels=1)
    return obj


def _build_flight_wings(bird_id: str, wing_mat: bpy.types.Material, led_mat: bpy.types.Material) -> list[bpy.types.Object]:
    if bird_id == "eagle":
        span_in, span_out, chord, sweep, sh_x = 1.48, 1.54, 0.90, 0.32, 0.26
    elif bird_id == "swallow":
        span_in, span_out, chord, sweep, sh_x = 1.36, 1.62, 0.56, 0.82, 0.19
    else:
        span_in, span_out, chord, sweep, sh_x = 1.26, 1.32, 0.74, 0.44, 0.22

    created = []
    for side in (-1, 1):
        sfx = "L" if side == -1 else "R"
        sh_piv = bpy.data.objects.new(f"wing_pivot_{sfx}", None)
        sh_piv.location = Vector((side * sh_x, 0.10, 0.08))
        bpy.context.collection.objects.link(sh_piv)
        created.append(sh_piv)

        w_in = _make_flight_wing_panel(
            f"win_{sfx}", span_in, chord, chord * 0.72, sweep * 0.40, 0.14, 0.10, wing_mat, side, outer=False
        )
        w_in.parent = sh_piv
        created.append(w_in)

        led = _make_cylinder_between(
            f"fled_{sfx}",
            Vector((side * 0.12, chord * 0.42, 0.06)),
            Vector((side * (span_in * 0.82), chord * 0.30 - sweep * 0.32, 0.16)),
            0.012,
            0.008,
            led_mat,
            segs=8,
        )
        led.parent = sh_piv
        created.append(led)

        el_piv = bpy.data.objects.new(f"elbow_pivot_{sfx}", None)
        el_piv.location = Vector((side * (span_in - 0.04), -sweep * 0.36, 0.14))
        el_piv.parent = sh_piv
        bpy.context.collection.objects.link(el_piv)
        created.append(el_piv)

        w_out = _make_flight_wing_panel(
            f"wout_{sfx}", span_out, chord * 0.70, chord * 0.18, sweep * 0.95, 0.10, 0.06, wing_mat, side, outer=True
        )
        w_out.parent = el_piv
        created.append(w_out)
    return created


def export_bird(bird_id: str, perched: bool):
    clear_scene()
    cfg = _species_profile(bird_id, perched=perched)

    body_mat = make_body_pbr_material(bird_id, size=512)
    wing_mat = make_wing_pbr_material(bird_id, size=512)
    frame_mat = _make_simple_mat("frame", (0.10, 0.11, 0.14, 1.0), metallic=0.84, roughness=0.34)
    chrome_mat = _make_simple_mat("chrome", (0.78, 0.82, 0.88, 1.0), metallic=0.95, roughness=0.16)

    if bird_id == "eagle":
        beak_mat = _make_simple_mat("beak", (0.88, 0.43, 0.045, 1.0), metallic=0.31, roughness=0.32)
        led_mat = _make_simple_mat("led", (1.0, 0.74, 0.18, 1.0), 0.0, 0.12, (1.0, 0.74, 0.18, 1.0), 5.0)
        thigh_mat = _make_simple_mat("thigh", (0.16, 0.14, 0.14, 1.0), metallic=0.45, roughness=0.35)
        claw_mat = beak_mat
    elif bird_id == "swallow":
        beak_mat = _make_simple_mat("beak", (0.14, 0.16, 0.22, 1.0), metallic=0.78, roughness=0.22)
        led_mat = _make_simple_mat("led", (0.20, 0.95, 1.0, 1.0), 0.0, 0.12, (0.20, 0.95, 1.0, 1.0), 5.5)
        thigh_mat = _make_simple_mat("thigh", (0.86, 0.90, 0.94, 1.0), metallic=0.28, roughness=0.30)
        claw_mat = frame_mat
    else:
        beak_mat = _make_simple_mat("beak", (0.048, 0.062, 0.082, 1.0), metallic=0.54, roughness=0.32)
        led_mat = _make_simple_mat("led", (0.18, 0.94, 1.0, 1.0), 0.0, 0.12, (0.18, 0.94, 1.0, 1.0), 5.5)
        thigh_mat = _make_simple_mat("thigh", (0.82, 0.85, 0.89, 1.0), metallic=0.30, roughness=0.30)
        claw_mat = frame_mat

    led_mat.node_tree.nodes.get("Principled BSDF").inputs["Emission Strength"].default_value *= 0.5

    body = _build_unified_bird_body(bird_id, cfg, body_mat)
    head = _build_head(bird_id, cfg, beak_mat)
    tail = _build_tail(bird_id, cfg, wing_mat)
    all_body = [body, head, _build_mantle(bird_id, cfg, frame_mat)] + tail

    if perched:
        wings = _build_sleek_folded_wings(bird_id, cfg, wing_mat, led_mat, frame_mat)
        all_body.extend(wings)
        for o in all_body:
            o.location.z += cfg["leg_h"]
        _build_hydraulic_legs(bird_id, cfg, thigh_mat, frame_mat, chrome_mat, claw_mat)
        out_name = f"bird_{bird_id}_perched.glb"
    else:
        _build_flight_wings(bird_id, wing_mat, led_mat)
        out_name = f"bird_{bird_id}_flight.glb"

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_vertex_color="NAME",
        export_vertex_color_name="paint",
        export_all_vertex_colors=False,
        export_animations=False,
        export_yup=True,
    )
    print(f"Exported Clean Anatomical PBR GLB: {out_path}")


def main():
    for bird_id in ("falcon", "eagle", "swallow"):
        export_bird(bird_id, perched=True)
        export_bird(bird_id, perched=False)


if __name__ == "__main__":
    main()
