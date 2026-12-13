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
        # BS-01 Falcon / Armored Mechanical Sparrow (faithful clean plumage matching BS-01 Sparrow!)
        chestnut = np.array([0.28, 0.17, 0.11], dtype=np.float32)
        armor_white = np.array([0.82, 0.85, 0.89], dtype=np.float32)
        cheek_white = np.array([0.88, 0.90, 0.93], dtype=np.float32)
        charcoal = np.array([0.09, 0.10, 0.13], dtype=np.float32)

        # Curved dorsal chestnut back -> smoothly transitions up onto crown cap
        back_line = 0.48 + 0.24 * _smoothstep(0.58, 0.86, uu)
        dorsal_w = _smoothstep(back_line - 0.025, back_line + 0.025, vv)
        col = armor_white * (1.0 - dorsal_w[..., None]) + chestnut * dorsal_w[..., None]

        # Crisp white cheek shield below eye (u: 0.72..0.90, v: 0.54..0.72)
        cheek_u = _smoothstep(0.68, 0.73, uu) * (1.0 - _smoothstep(0.88, 0.92, uu))
        cheek_v = _smoothstep(0.50, 0.55, vv) * (1.0 - _smoothstep(0.71, 0.75, vv))
        cheek_w = cheek_u * cheek_v
        col = col * (1.0 - cheek_w[..., None]) + cheek_white * cheek_w[..., None]

        # Sleek dark charcoal eye-mask stripe running cleanly from beak through eye
        mask_u = _smoothstep(0.76, 0.80, uu)
        mask_v = _smoothstep(0.69, 0.72, vv) * (1.0 - _smoothstep(0.79, 0.82, vv))
        mask_w = mask_u * mask_v
        col = col * (1.0 - mask_w[..., None]) + charcoal * mask_w[..., None]

        # Signature dark charcoal mechanical chin/throat bib (under beak down upper chest)
        bib_u = _smoothstep(0.76, 0.82, uu)
        bib_v = 1.0 - _smoothstep(0.52, 0.58, vv)
        bib_w = bib_u * bib_v
        col = col * (1.0 - bib_w[..., None]) + charcoal * bib_w[..., None]

        # Dark mechanical under-neck joint band (subtle mecha accent)
        metal = np.where((bib_w > 0.5) | (mask_w > 0.5), 0.74, np.where(dorsal_w > 0.5, 0.34, 0.28))
        rough = np.where((bib_w > 0.5) | (mask_w > 0.5), 0.30, np.where(dorsal_w > 0.5, 0.40, 0.30))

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
            (0.64, 0.49, 0.19, 0.185), # crown
            (0.76, 0.43, 0.20, 0.135), # fierce brow / eye
            (0.84, 0.35, 0.22, 0.078), # beak root
        ]
        beak = (0.83, 0.285, 0.28, -0.105, 0.066)
        eye = (0.140, 0.72, 0.345, 0.036)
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
            (0.72, 0.34, 0.13, 0.142),
            (0.82, 0.29, 0.14, 0.102),
            (0.89, 0.24, 0.15, 0.058),
        ]
        beak = (0.88, 0.195, 0.23, -0.028, 0.050)
        eye = (0.114, 0.78, 0.235, 0.030)
        leg_h, hip_x, leg_s = 0.58, 0.11, 0.80
    else:
        scale = 1.04
        # BS-01 Sparrow/Falcon: plump compact tucked neck & level alert head looking straight ahead!
        stations = [
            (-0.80, 0.01, -0.05, 0.06),
            (-0.58, 0.10, -0.11, 0.16),
            (-0.32, 0.19, -0.205, 0.25),
            (-0.04, 0.25, -0.27, 0.30),
            (0.18, 0.28, -0.258, 0.30),
            (0.34, 0.32, -0.17, 0.26),
            (0.44, 0.38, -0.035, 0.218),   # compact tucked sparrow neck
            (0.52, 0.45, 0.13, 0.192),  # rear cranium
            (0.62, 0.46, 0.18, 0.180),  # flat-arched crown peak
            (0.73, 0.40, 0.19, 0.132),  # brow / eye
            (0.80, 0.33, 0.21, 0.072),  # beak root
        ]
        beak = (0.79, 0.270, 0.22, -0.094, 0.056)
        eye = (0.134, 0.69, 0.325, 0.044)
        leg_h, hip_x, leg_s = 0.64, 0.135, 0.96

    tilt = math.radians(16.0 if perched else 0.0)
    return {
        "scale": scale,
        "stations": stations,
        "beak": beak,
        "eye": eye,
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


def _build_beak_and_optics(
    bird_id: str,
    cfg: dict,
    beak_mat: bpy.types.Material,
    frame_mat: bpy.types.Material,
    glass_mat: bpy.types.Material,
    eye_mat: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Build sharp sculpted 2-piece beak + crisp recessed circular camera optic eyes."""
    objs = []
    tilt = cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")
    y0, z0, bl, bd, r0 = cfg["beak"]

    # Upper mandible (sleek closed aerodynamic cone)
    bm_u = bmesh.new()
    if bird_id == "eagle":
        u_rings = [
            (Vector((0.0, y0 - 0.02, z0 + 0.008)), r0, r0 * 0.80),
            (Vector((0.0, y0 + bl * 0.45, z0 + 0.002)), r0 * 0.74, r0 * 0.68),
            (Vector((0.0, y0 + bl * 0.80, z0 - 0.036)), r0 * 0.36, r0 * 0.44),
            (Vector((0.0, y0 + bl, z0 + bd)), 0.004, 0.006),
        ]
    else:
        u_rings = [
            (Vector((0.0, y0 - 0.02, z0 + 0.004)), r0, r0 * 0.72),
            (Vector((0.0, y0 + bl * 0.52, z0 - 0.004)), r0 * 0.54, r0 * 0.42),
            (Vector((0.0, y0 + bl, z0 + bd)), 0.004, 0.004),
        ]
    rv_list = []
    for c, rx, rz in u_rings:
        rv = []
        for j in range(16):
            a = (j / 16.0) * math.tau
            rv.append(bm_u.verts.new(rot @ (c + Vector((math.cos(a) * rx, 0.0, math.sin(a) * rz)))))
        rv_list.append(rv)
    for i in range(len(rv_list) - 1):
        for j in range(16):
            jn = (j + 1) % 16
            bm_u.faces.new((rv_list[i][j], rv_list[i + 1][j], rv_list[i + 1][jn], rv_list[i][jn]))
    bm_u.faces.new(list(reversed(rv_list[0])))
    bm_u.faces.new(rv_list[-1])
    mesh_u = bpy.data.meshes.new(f"{bird_id}_beak_u")
    bm_u.normal_update()
    bm_u.to_mesh(mesh_u)
    bm_u.free()
    beak_u = bpy.data.objects.new(f"{bird_id}_beak_u", mesh_u)
    bpy.context.collection.objects.link(beak_u)
    beak_u.data.materials.append(beak_mat)
    for p in beak_u.data.polygons:
        p.use_smooth = True
    _apply_subsurf(beak_u, levels=1)
    objs.append(beak_u)

    # Lower mandible
    bm_l = bmesh.new()
    l_rings = [
        (Vector((0.0, y0 - 0.02, z0 - 0.022)), r0 * 0.82, r0 * 0.44),
        (Vector((0.0, y0 + bl * 0.48, z0 - 0.024)), r0 * 0.44, r0 * 0.28),
        (Vector((0.0, y0 + bl * 0.82, z0 + bd * 0.82 - 0.012)), 0.004, 0.004),
    ]
    rv_list = []
    for c, rx, rz in l_rings:
        rv = []
        for j in range(14):
            a = (j / 14.0) * math.tau
            rv.append(bm_l.verts.new(rot @ (c + Vector((math.cos(a) * rx, 0.0, math.sin(a) * rz)))))
        rv_list.append(rv)
    for i in range(len(rv_list) - 1):
        for j in range(14):
            jn = (j + 1) % 14
            bm_l.faces.new((rv_list[i][j], rv_list[i + 1][j], rv_list[i + 1][jn], rv_list[i][jn]))
    bm_l.faces.new(list(reversed(rv_list[0])))
    bm_l.faces.new(rv_list[-1])
    mesh_l = bpy.data.meshes.new(f"{bird_id}_beak_l")
    bm_l.normal_update()
    bm_l.to_mesh(mesh_l)
    bm_l.free()
    beak_l = bpy.data.objects.new(f"{bird_id}_beak_l", mesh_l)
    bpy.context.collection.objects.link(beak_l)
    beak_l.data.materials.append(frame_mat)
    for p in beak_l.data.polygons:
        p.use_smooth = True
    objs.append(beak_l)

    # Recessed Camera Optic Eyes (sitting flush on the side-front of head!)
    ex, ey, ez, er = cfg["eye"]
    for side in (-1, 1):
        loc = rot @ Vector((side * ex, ey, ez))
        yaw = math.radians(side * -62.0)
        out_n = (rot @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix()) @ Vector((0.0, 1.0, 0.0))

        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=er * 1.18, depth=0.028, location=loc)
        bezel = bpy.context.active_object
        bezel.rotation_euler = Euler((math.radians(90) + tilt, 0.0, yaw), "XYZ")
        bezel.data.materials.append(frame_mat)
        for p in bezel.data.polygons:
            p.use_smooth = True
        objs.append(bezel)

        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=er * 0.92, depth=0.008, location=loc + out_n * 0.013)
        lens = bpy.context.active_object
        lens.rotation_euler = Euler((math.radians(90) + tilt, 0.0, yaw), "XYZ")
        lens.data.materials.append(glass_mat)
        objs.append(lens)

        bpy.ops.mesh.primitive_torus_add(
            major_segments=24,
            minor_segments=10,
            major_radius=er * 0.61,
            minor_radius=er * 0.078,
            location=loc + out_n * 0.017,
        )
        iris = bpy.context.active_object
        iris.rotation_euler = Euler((math.radians(90) + tilt, 0.0, yaw), "XYZ")
        iris.data.materials.append(eye_mat)
        objs.append(iris)
        # Polished convex glass over a dark recessed optic.
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12,
            radius=er*.53, location=loc + out_n*.018)
        dome = bpy.context.active_object
        dome.rotation_euler = iris.rotation_euler
        dome.scale.z = .54
        dome.data.materials.append(glass_mat)
        for face in dome.data.polygons:
            face.use_smooth = True
        objs.append(dome)

    return objs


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
    shift = cfg["eye"][1] - .69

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
        layer(.684+shift, .48+shift, .61, 1.57, 4, -.05, 0, .031)
        layer(.31, .052, -1.56, -.24, 4, -.05, 1, .016)
        layer(.412+shift, .19, -1.56, -.14, 4, -.035, 1, .027)
        layer(.525+shift, .322+shift, -1.5, .14, 5, -.12, 2, .027)
        layer(.625+shift, .427+shift, -1.28, -.03, 4, -.04, 1 if bird_id != "eagle" else 0, .032)
        layer(.706+shift, .549+shift, -1.03, -.25, 2, .035, 1 if bird_id != "swallow" else 2, .027)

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
    glass_mat = _make_simple_mat("glass", (0.01, 0.02, 0.03, 1.0), metallic=0.05, roughness=0.04)

    if bird_id == "eagle":
        beak_mat = _make_simple_mat("beak", (0.90, 0.66, 0.16, 1.0), metallic=0.55, roughness=0.22)
        eye_mat = _make_simple_mat("eye", (1.0, 0.76, 0.16, 1.0), 0.0, 0.10, (1.0, 0.76, 0.16, 1.0), 6.0)
        led_mat = _make_simple_mat("led", (1.0, 0.74, 0.18, 1.0), 0.0, 0.12, (1.0, 0.74, 0.18, 1.0), 5.0)
        thigh_mat = _make_simple_mat("thigh", (0.16, 0.14, 0.14, 1.0), metallic=0.45, roughness=0.35)
        claw_mat = beak_mat
    elif bird_id == "swallow":
        beak_mat = _make_simple_mat("beak", (0.14, 0.16, 0.22, 1.0), metallic=0.78, roughness=0.22)
        eye_mat = _make_simple_mat("eye", (0.18, 0.94, 1.0, 1.0), 0.0, 0.10, (0.18, 0.94, 1.0, 1.0), 6.5)
        led_mat = _make_simple_mat("led", (0.20, 0.95, 1.0, 1.0), 0.0, 0.12, (0.20, 0.95, 1.0, 1.0), 5.5)
        thigh_mat = _make_simple_mat("thigh", (0.86, 0.90, 0.94, 1.0), metallic=0.28, roughness=0.30)
        claw_mat = frame_mat
    else:
        beak_mat = _make_simple_mat("beak", (0.16, 0.19, 0.24, 1.0), metallic=0.76, roughness=0.22)
        eye_mat = _make_simple_mat("eye", (0.16, 0.92, 1.0, 1.0), 0.0, 0.10, (0.16, 0.92, 1.0, 1.0), 6.5)
        led_mat = _make_simple_mat("led", (0.18, 0.94, 1.0, 1.0), 0.0, 0.12, (0.18, 0.94, 1.0, 1.0), 5.5)
        thigh_mat = _make_simple_mat("thigh", (0.82, 0.85, 0.89, 1.0), metallic=0.30, roughness=0.30)
        claw_mat = frame_mat

    for material in (eye_mat, led_mat):
        material.node_tree.nodes.get("Principled BSDF").inputs["Emission Strength"].default_value *= 0.5

    body = _build_unified_bird_body(bird_id, cfg, body_mat)
    head_parts = _build_beak_and_optics(bird_id, cfg, beak_mat, frame_mat, glass_mat, eye_mat)
    tail = _build_tail(bird_id, cfg, wing_mat)
    all_body = [body, _build_mantle(bird_id, cfg, frame_mat)] + head_parts + tail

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
