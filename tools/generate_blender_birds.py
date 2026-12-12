"""Generate the six mechanical bird GLBs used by Bard-Stryker.

The models use smooth, species-shaped body shells, sculpted heads and beaks, folded side wings
for the hangar, articulated airfoil wings for flight, and compact mechanical feet. Subtle packed
PBR maps keep the shapes readable at the game's camera distance.
"""

from __future__ import annotations

import math
import os
import random

import bpy
import bmesh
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


# ----------------------------------------------------------------------
# Procedural PBR Image Generators (subtle finish for painted mechanical plumage)
# ----------------------------------------------------------------------
def _make_brushed_armor_textures(
    prefix: str,
    base_rgb: tuple[float, float, float],
    grain_amp: float = 0.055,
    seam_lines: int = 4,
    size: int = 256,
) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Generate restrained grain and shallow panel seams for painted armor."""
    seed = sum((i + 1) * ord(char) for i, char in enumerate(prefix))
    rng = random.Random(seed)
    albedo = bpy.data.images.new(f"{prefix}_albedo", width=size, height=size, alpha=True)
    rough = bpy.data.images.new(f"{prefix}_rough", width=size, height=size, alpha=True)
    normal = bpy.data.images.new(f"{prefix}_normal", width=size, height=size, alpha=True)
    rough.colorspace_settings.name = "Non-Color"
    normal.colorspace_settings.name = "Non-Color"

    # Keep the surface quiet at game-camera distance; geometry carries the large details.
    row_noise = [rng.uniform(-1.0, 1.0) for _ in range(size)]
    hfield = [[0.0] * size for _ in range(size)]
    for y in range(size):
        streak = row_noise[y] * 0.55 + row_noise[(y - 1) % size] * 0.45
        is_h_seam = (y % max(16, size // seam_lines)) in (0, 1)
        for x in range(size):
            fine = math.sin(x * 0.055 + y * 0.017) * 0.045 + rng.uniform(-0.07, 0.07)
            v = 0.5 + streak * 0.08 + fine * 0.12
            is_v_seam = (x % max(32, size // 2)) in (0, 1)
            if is_h_seam or is_v_seam:
                v -= 0.12
            # Subtle rivet dimples near seams
            if (y % max(16, size // seam_lines)) == 6 and (x % 24) in (6, 7):
                v -= 0.06
            hfield[y][x] = max(0.0, min(1.0, v))

    a_px = [0.0] * (size * size * 4)
    r_px = [0.0] * (size * size * 4)
    n_px = [0.0] * (size * size * 4)
    br, bg, bb = base_rgb

    for y in range(size):
        ym = (y - 1) % size
        yp = (y + 1) % size
        for x in range(size):
            xm = (x - 1) % size
            xp = (x + 1) % size
            h = hfield[y][x]
            dx = (hfield[y][xp] - hfield[y][xm]) * 1.1
            dy = (hfield[yp][x] - hfield[ym][x]) * 1.1
            nx, ny, nz = -dx, -dy, 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx * inv, ny * inv, nz * inv

            # Darken panel seams (micro-AO) + subtle edge highlight
            mod = 1.0 + (h - 0.5) * grain_amp * 2.0
            if h < 0.32:
                mod *= 0.86
            idx = (y * size + x) * 4
            a_px[idx] = max(0.0, min(1.0, br * mod))
            a_px[idx + 1] = max(0.0, min(1.0, bg * mod))
            a_px[idx + 2] = max(0.0, min(1.0, bb * mod))
            a_px[idx + 3] = 1.0

            rv = max(0.22, min(0.72, 0.36 + (0.5 - h) * 0.18))
            r_px[idx] = rv
            r_px[idx + 1] = rv
            r_px[idx + 2] = rv
            r_px[idx + 3] = 1.0

            n_px[idx] = nx * 0.5 + 0.5
            n_px[idx + 1] = ny * 0.5 + 0.5
            n_px[idx + 2] = nz * 0.5 + 0.5
            n_px[idx + 3] = 1.0

    albedo.pixels.foreach_set(a_px)
    rough.pixels.foreach_set(r_px)
    normal.pixels.foreach_set(n_px)
    albedo.pack()
    rough.pack()
    normal.pack()
    return albedo, rough, normal


def _make_feather_textures(
    prefix: str,
    base_rgb: tuple[float, float, float],
    tip_rgb: tuple[float, float, float],
    size: int = 256,
) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Generate crisp diagonal feather barb striations + central rachis ridge normal/albedo maps."""
    albedo = bpy.data.images.new(f"{prefix}_f_albedo", width=size, height=size, alpha=True)
    rough = bpy.data.images.new(f"{prefix}_f_rough", width=size, height=size, alpha=True)
    normal = bpy.data.images.new(f"{prefix}_f_normal", width=size, height=size, alpha=True)
    rough.colorspace_settings.name = "Non-Color"
    normal.colorspace_settings.name = "Non-Color"

    hfield = [[0.5] * size for _ in range(size)]
    for y in range(size):
        v = y / (size - 1)
        for x in range(size):
            u = x / (size - 1)
            dist_mid = abs(v - 0.5)
            # Central metallic quill (rachis) + crisp chevron feather barb ridges
            quill = max(0.0, 1.0 - dist_mid * 22.0) * 0.16
            barbs = math.sin((u * 28.0 - dist_mid * 18.0) * math.pi) * 0.045
            edge_dark = -0.08 if dist_mid > 0.46 else 0.0
            hfield[y][x] = max(0.0, min(1.0, 0.52 + quill + barbs + edge_dark))

    a_px = [0.0] * (size * size * 4)
    r_px = [0.0] * (size * size * 4)
    n_px = [0.0] * (size * size * 4)

    for y in range(size):
        ym, yp = (y - 1) % size, (y + 1) % size
        v = y / (size - 1)
        for x in range(size):
            xm, xp = (x - 1) % size, (x + 1) % size
            u = x / (size - 1)
            h = hfield[y][x]
            dx = (hfield[y][xp] - hfield[y][xm]) * 1.1
            dy = (hfield[yp][x] - hfield[ym][x]) * 1.1
            nx, ny, nz = -dx, -dy, 1.0
            inv = 1.0 / math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx * inv, ny * inv, nz * inv

            # Subtle tip gradient + silver barb sheen
            t = min(1.0, max(0.0, (u - 0.55) / 0.45))
            c0 = base_rgb[0] * (1.0 - t) + tip_rgb[0] * t
            c1 = base_rgb[1] * (1.0 - t) + tip_rgb[1] * t
            c2 = base_rgb[2] * (1.0 - t) + tip_rgb[2] * t
            shade = 0.88 + h * 0.24
            idx = (y * size + x) * 4
            a_px[idx] = max(0.0, min(1.0, c0 * shade))
            a_px[idx + 1] = max(0.0, min(1.0, c1 * shade))
            a_px[idx + 2] = max(0.0, min(1.0, c2 * shade))
            a_px[idx + 3] = 1.0

            rv = max(0.24, min(0.68, 0.42 - (h - 0.5) * 0.16))
            r_px[idx] = rv
            r_px[idx + 1] = rv
            r_px[idx + 2] = rv
            r_px[idx + 3] = 1.0

            n_px[idx] = nx * 0.5 + 0.5
            n_px[idx + 1] = ny * 0.5 + 0.5
            n_px[idx + 2] = nz * 0.5 + 0.5
            n_px[idx + 3] = 1.0

    albedo.pixels.foreach_set(a_px)
    rough.pixels.foreach_set(r_px)
    normal.pixels.foreach_set(n_px)
    albedo.pack()
    rough.pack()
    normal.pack()
    return albedo, rough, normal


def make_pbr_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.45,
    roughness: float = 0.34,
    emission_rgba: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    textures: tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image] | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness

    if textures is not None:
        albedo_img, rough_img, norm_img = textures
        tex_a = nt.nodes.new("ShaderNodeTexImage")
        tex_a.image = albedo_img
        nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

        tex_r = nt.nodes.new("ShaderNodeTexImage")
        tex_r.image = rough_img
        nt.links.new(tex_r.outputs["Color"], bsdf.inputs["Roughness"])

        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = norm_img
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.18
        nt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emission_rgba is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def auto_uv_box(obj: bpy.types.Object, scale: float = 2.0):
    """Assign clean box-projected UVs in bmesh so PBR textures & normal maps never stretch."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * scale, co.y * scale
            elif ax >= ay and ax >= az:
                u, v = co.y * scale, co.z * scale
            else:
                u, v = co.x * scale, co.z * scale
            loop[uv_layer].uv = (u, v)
    bm.to_mesh(me)
    bm.free()


def create_mesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    materials: list[bpy.types.Material],
    smooth: bool = True,
    uv_scale: float = 2.4,
) -> bpy.types.Object:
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
    auto_uv_box(obj, scale=uv_scale)
    return obj


def apply_modifiers(obj: bpy.types.Object):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def palette_for_bird(bird_id: str) -> dict[str, bpy.types.Material]:
    dark_tex = _make_brushed_armor_textures(f"{bird_id}_frame", (0.11, 0.13, 0.16), grain_amp=0.04, seam_lines=6)
    chrome_tex = _make_brushed_armor_textures(f"{bird_id}_chrome", (0.72, 0.76, 0.82), grain_amp=0.03, seam_lines=4)

    if bird_id == "eagle":
        dorsal_tex = _make_feather_textures("eagle_d", (0.14, 0.12, 0.12), (0.28, 0.24, 0.20))
        chest_tex = _make_brushed_armor_textures("eagle_c", (0.86, 0.80, 0.66), grain_amp=0.05, seam_lines=4)
        wing_bar_tex = _make_brushed_armor_textures("eagle_wb", (0.86, 0.64, 0.22), grain_amp=0.04, seam_lines=4)
        prim_tex = _make_feather_textures("eagle_p", (0.14, 0.14, 0.17), (0.06, 0.07, 0.09))
        return {
            "dorsal": make_pbr_mat("dorsal", (0.14, 0.12, 0.12, 1.0), metallic=0.45, roughness=0.36, textures=dorsal_tex),
            "chest": make_pbr_mat("chest", (0.86, 0.80, 0.66, 1.0), metallic=0.32, roughness=0.30, textures=chest_tex),
            "cheek": make_pbr_mat("cheek", (0.90, 0.86, 0.76, 1.0), metallic=0.28, roughness=0.28, textures=chest_tex),
            "wingbar": make_pbr_mat("wingbar", (0.88, 0.64, 0.22, 1.0), metallic=0.72, roughness=0.24, textures=wing_bar_tex),
            "primary": make_pbr_mat("primary", (0.13, 0.14, 0.17, 1.0), metallic=0.68, roughness=0.28, textures=prim_tex),
            "frame": make_pbr_mat("frame", (0.10, 0.11, 0.14, 1.0), metallic=0.88, roughness=0.32, textures=dark_tex),
            "chrome": make_pbr_mat("chrome", (0.76, 0.80, 0.85, 1.0), metallic=0.94, roughness=0.16, textures=chrome_tex),
            "beak": make_pbr_mat("beak", (0.92, 0.68, 0.16, 1.0), metallic=0.58, roughness=0.22),
            "glass": make_pbr_mat("glass", (0.02, 0.03, 0.05, 1.0), metallic=0.10, roughness=0.05),
            "eye": make_pbr_mat("eye", (1.0, 0.76, 0.16, 1.0), 0.0, 0.10, (1.0, 0.76, 0.16, 1.0), 3.0),
            "led": make_pbr_mat("led", (1.0, 0.74, 0.18, 1.0), 0.0, 0.12, (1.0, 0.74, 0.18, 1.0), 2.6),
        }

    if bird_id == "swallow":
        dorsal_tex = _make_feather_textures("swallow_d", (0.06, 0.20, 0.56), (0.04, 0.12, 0.34))
        chest_tex = _make_brushed_armor_textures("swallow_c", (0.90, 0.94, 0.98), grain_amp=0.04, seam_lines=4)
        throat_tex = _make_brushed_armor_textures("swallow_t", (0.76, 0.22, 0.12), grain_amp=0.05, seam_lines=4)
        prim_tex = _make_feather_textures("swallow_p", (0.08, 0.14, 0.28), (0.04, 0.06, 0.12))
        return {
            "dorsal": make_pbr_mat("dorsal", (0.06, 0.20, 0.56, 1.0), metallic=0.62, roughness=0.24, textures=dorsal_tex),
            "chest": make_pbr_mat("chest", (0.90, 0.94, 0.98, 1.0), metallic=0.35, roughness=0.26, textures=chest_tex),
            "cheek": make_pbr_mat("cheek", (0.76, 0.22, 0.12, 1.0), metallic=0.35, roughness=0.30, textures=throat_tex),
            "wingbar": make_pbr_mat("wingbar", (0.88, 0.94, 1.00, 1.0), metallic=0.45, roughness=0.24, textures=chest_tex),
            "primary": make_pbr_mat("primary", (0.08, 0.12, 0.24, 1.0), metallic=0.72, roughness=0.24, textures=prim_tex),
            "frame": make_pbr_mat("frame", (0.09, 0.11, 0.16, 1.0), metallic=0.88, roughness=0.30, textures=dark_tex),
            "chrome": make_pbr_mat("chrome", (0.78, 0.82, 0.88, 1.0), metallic=0.95, roughness=0.15, textures=chrome_tex),
            "beak": make_pbr_mat("beak", (0.14, 0.17, 0.22, 1.0), metallic=0.78, roughness=0.22),
            "glass": make_pbr_mat("glass", (0.02, 0.03, 0.05, 1.0), metallic=0.10, roughness=0.05),
            "eye": make_pbr_mat("eye", (0.18, 0.94, 1.0, 1.0), 0.0, 0.10, (0.18, 0.94, 1.0, 1.0), 3.0),
            "led": make_pbr_mat("led", (0.20, 0.95, 1.0, 1.0), 0.0, 0.12, (0.20, 0.95, 1.0, 1.0), 2.6),
        }

    # BS-01 Falcon / Armored Mechanical Sparrow (modeled faithfully on BS-01 Sparrow reference!)
    dorsal_tex = _make_feather_textures("falcon_d", (0.34, 0.23, 0.16), (0.20, 0.14, 0.10))
    chest_tex = _make_brushed_armor_textures("falcon_c", (0.84, 0.87, 0.91), grain_amp=0.055, seam_lines=5)
    prim_tex = _make_feather_textures("falcon_p", (0.20, 0.22, 0.26), (0.10, 0.12, 0.15))
    return {
        "dorsal": make_pbr_mat("dorsal", (0.34, 0.23, 0.16, 1.0), metallic=0.38, roughness=0.36, textures=dorsal_tex),
        "chest": make_pbr_mat("chest", (0.84, 0.87, 0.91, 1.0), metallic=0.36, roughness=0.28, textures=chest_tex),
        "cheek": make_pbr_mat("cheek", (0.90, 0.92, 0.95, 1.0), metallic=0.30, roughness=0.28, textures=chest_tex),
        "wingbar": make_pbr_mat("wingbar", (0.92, 0.94, 0.97, 1.0), metallic=0.32, roughness=0.26, textures=chest_tex),
        "primary": make_pbr_mat("primary", (0.20, 0.22, 0.26, 1.0), metallic=0.68, roughness=0.28, textures=prim_tex),
        "frame": make_pbr_mat("frame", (0.11, 0.13, 0.16, 1.0), metallic=0.88, roughness=0.32, textures=dark_tex),
        "chrome": make_pbr_mat("chrome", (0.76, 0.80, 0.86, 1.0), metallic=0.95, roughness=0.16, textures=chrome_tex),
        "beak": make_pbr_mat("beak", (0.15, 0.18, 0.22, 1.0), metallic=0.78, roughness=0.24),
        "glass": make_pbr_mat("glass", (0.02, 0.03, 0.05, 1.0), metallic=0.10, roughness=0.04),
        "eye": make_pbr_mat("eye", (0.16, 0.92, 1.0, 1.0), 0.0, 0.10, (0.16, 0.92, 1.0, 1.0), 3.2),
        "led": make_pbr_mat("led", (0.18, 0.94, 1.0, 1.0), 0.0, 0.12, (0.18, 0.94, 1.0, 1.0), 2.8),
    }


def _loft_rings(
    bm: bmesh.types.BMesh,
    rings: list[tuple[Vector, float, float, float]],
    seg: int = 20,
    arc_start: float = 0.0,
    arc_end: float = math.tau,
    closed: bool = True,
    cap_start: bool = True,
    cap_end: bool = True,
) -> list[list[bmesh.types.BMVert]]:
    rv_list = []
    n_pts = seg if closed else seg + 1
    for center, rx, rz, pitch in rings:
        rot = Matrix.Rotation(pitch, 3, "X")
        rv = []
        for j in range(n_pts):
            t = j / seg
            a = arc_start + (arc_end - arc_start) * t
            local = Vector((math.cos(a) * rx, 0.0, math.sin(a) * rz))
            rv.append(bm.verts.new(center + rot @ local))
        rv_list.append(rv)

    for i in range(len(rv_list) - 1):
        r0, r1 = rv_list[i], rv_list[i + 1]
        count = seg if closed else seg
        for j in range(count):
            jn = (j + 1) % seg if closed else j + 1
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))

    if closed and cap_start:
        bm.faces.new(list(reversed(rv_list[0])))
    if closed and cap_end:
        bm.faces.new(rv_list[-1])
    return rv_list


def _make_armor_shell_segment(
    name: str,
    rings: list[tuple[Vector, float, float, float]],
    arc_start: float,
    arc_end: float,
    thickness: float,
    mat: bpy.types.Material,
    seg: int = 16,
    bevel_w: float = 0.008,
) -> bpy.types.Object:
    """Create a curved, solidified, beveled hard-surface armor plate hugging the inner chassis."""
    bm = bmesh.new()
    _loft_rings(bm, rings, seg=seg, arc_start=arc_start, arc_end=arc_end, closed=False, cap_start=False, cap_end=False)
    obj = create_mesh_object(name, bm, [mat], smooth=True, uv_scale=2.2)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 1.0
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = bevel_w
    bev.segments = 2
    apply_modifiers(obj)
    auto_uv_box(obj, scale=2.2)
    return obj


def _make_beveled_feather_plate(
    name: str,
    length: float,
    width: float,
    thick: float,
    camber: float,
    mat: bpy.types.Material,
    tip_taper: float = 0.22,
) -> bpy.types.Object:
    """Sculpted hard-surface metallic feather blade along +X with raised central spine & beveled edges."""
    bm = bmesh.new()
    stations = 6
    rv_list = []
    for i in range(stations):
        t = i / (stations - 1)
        x = t * length
        # Slightly curved scalloped airfoil blade
        w = width * (1.0 - (1.0 - tip_taper) * (t ** 1.7))
        th = thick * (1.0 - 0.55 * t)
        z_c = camber * math.sin(t * math.pi * 0.85)
        y_sw = -0.14 * length * (t ** 1.35)
        pts = [
            Vector((x, y_sw + w * 0.50, z_c)),
            Vector((x, y_sw + w * 0.14, z_c + th * 0.72)),
            Vector((x, y_sw - w * 0.50, z_c - th * 0.05)),
            Vector((x, y_sw + w * 0.10, z_c - th * 0.40)),
        ]
        rv_list.append([bm.verts.new(p) for p in pts])

    for i in range(stations - 1):
        r0, r1 = rv_list[i], rv_list[i + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bm.faces.new(list(reversed(rv_list[0])))
    bm.faces.new(rv_list[-1])
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    obj = create_mesh_object(name, bm, [mat], smooth=True, uv_scale=2.5)
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifiers(obj)
    auto_uv_box(obj, scale=2.5)
    return obj


def _species_params(bird_id: str, perched: bool) -> dict:
    if bird_id == "eagle":
        return {
            "len_s": 1.16,
            "rx_s": 1.00,
            "rz_s": 0.86,
            "tilt": math.radians(26.0 if perched else 0.0),
            "head_pos": Vector((0.0, 0.62, 0.19)),
            "head_r": 0.205,
            "beak_len": 0.30,
            "beak_drop": -0.10,
            "leg_h": 0.66,
            "hip_x": 0.16,
            "leg_s": 1.14,
        }
    if bird_id == "swallow":
        return {
            "len_s": 1.28,
            "rx_s": 0.64,
            "rz_s": 0.66,
            "tilt": math.radians(20.0 if perched else 0.0),
            "head_pos": Vector((0.0, 0.66, 0.15)),
            "head_r": 0.148,
            "beak_len": 0.19,
            "beak_drop": -0.018,
            "leg_h": 0.52,
            "hip_x": 0.105,
            "leg_s": 0.88,
        }
    return {
        "len_s": 1.08,
        "rx_s": 0.78,
        "rz_s": 0.74,
        "tilt": math.radians(28.0 if perched else 0.0),
        "head_pos": Vector((0.0, 0.54, 0.18)),
        "head_r": 0.170,
        "beak_len": 0.22,
        "beak_drop": -0.038,
        "leg_h": 0.58,
        "hip_x": 0.14,
        "leg_s": 1.02,
    }


def _build_armored_torso(bird_id: str, mats: dict[str, bpy.types.Material], cfg: dict) -> list[bpy.types.Object]:
    """Build a continuous feather-shaped body shell with small visible shoulder mechanisms."""
    objs = []
    len_s, rx_s, rz_s, tilt = cfg["len_s"], cfg["rx_s"], cfg["rz_s"], cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")

    def _r_at(y_norm: float) -> tuple[float, float, float]:
        # Avian teardrop chest profile: y_norm in [-0.82 .. +0.62]
        t = (y_norm + 0.82) / 1.44
        r = math.sin(max(0.015, min(0.985, t)) * math.pi) ** 1.08
        rx = (0.022 + 0.34 * r) * rx_s
        rz = (0.022 + 0.30 * r) * rz_s
        zc = -0.035 * math.sin(t * math.pi) + 0.10 * (t ** 2.2)
        return rx, rz, zc

    # A single loft avoids the ribbed, segmented look of stacked crosswise plates.
    bm_body = bmesh.new()
    body_rings = []
    ring_count = 17
    for k in range(ring_count):
        yn = -0.82 + (k / (ring_count - 1)) * 1.44
        rx, rz, zc = _r_at(yn)
        body_rings.append((rot @ Vector((0.0, yn * len_s, zc)), rx, rz, tilt))
    _loft_rings(bm_body, body_rings, seg=32)
    bm_body.normal_update()
    for face in bm_body.faces:
        # Top half carries the dorsal color; the lower half reads as a natural breast.
        face.material_index = 0 if face.normal.z >= 0.0 else 1
    body = create_mesh_object(
        f"{bird_id}_body_shell", bm_body, [mats["dorsal"], mats["chest"]], smooth=True, uv_scale=1.6
    )
    sub = body.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifiers(body)
    objs.append(body)

    # Keep the wing hinges visible, but small enough to sit inside the shoulder silhouette.
    for side in (-1, 1):
        sh_loc = rot @ Vector((side * 0.29 * rx_s, 0.17 * len_s, 0.045))
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.052 * rx_s, depth=0.075, location=sh_loc)
        drum = bpy.context.active_object
        drum.name = f"{bird_id}_shoulder_servo_{side}"
        drum.rotation_euler = Euler((tilt, math.radians(90), 0.0), "XYZ")
        drum.data.materials.append(mats["frame"])
        auto_uv_box(drum, 3.0)
        bevel = drum.modifiers.new("Soft hinge edge", "BEVEL")
        bevel.width = 0.008
        bevel.segments = 3
        apply_modifiers(drum)
        objs.append(drum)

        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.014, depth=0.086, location=sh_loc)
        pin = bpy.context.active_object
        pin.rotation_euler = Euler((tilt, math.radians(90), 0.0), "XYZ")
        pin.data.materials.append(mats["chrome"])
        objs.append(pin)

    return objs


def _build_armored_head(bird_id: str, mats: dict[str, bpy.types.Material], cfg: dict) -> list[bpy.types.Object]:
    """Build aerodynamic sculpted mecha bird head: crown plates, cheek shields, throat bib, optic camera eye & 2-part beak."""
    objs = []
    tilt = cfg["tilt"]
    rot_b = Matrix.Rotation(tilt, 3, "X")
    # Head stays level (horizontal) even when torso tilts up — authentic alert bird posture!
    h_world = rot_b @ cfg["head_pos"]
    hr = cfg["head_r"]

    # 1. Continuous painted cranium. The optics sit on this shell instead of a black face mask.
    bm_sk = bmesh.new()
    sk_rings = [
        (h_world + Vector((0.0, -hr * 1.02, -hr * 0.08)), hr * 0.42, hr * 0.36, 0.0),
        (h_world + Vector((0.0, -hr * 0.65, 0.0)), hr * 0.80, hr * 0.72, 0.0),
        (h_world + Vector((0.0, -hr * 0.12, hr * 0.06)), hr * 0.86, hr * 0.76, 0.0),
        (h_world + Vector((0.0, hr * 0.42, hr * 0.02)), hr * 0.74, hr * 0.64, 0.0),
        (h_world + Vector((0.0, hr * 0.82, -hr * 0.06)), hr * 0.44, hr * 0.38, 0.0),
    ]
    _loft_rings(bm_sk, sk_rings, seg=20)
    head_shell = mats["chest"] if bird_id == "eagle" else mats["dorsal"]
    sk_obj = create_mesh_object(f"{bird_id}_head_shell", bm_sk, [head_shell], smooth=True)
    sub = sk_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifiers(sk_obj)
    objs.append(sk_obj)

    # 2. One low crown plate keeps a clean forehead without a stack of helmet seams.
    crown_mat = mats["chest"] if bird_id == "eagle" else mats["dorsal"]
    crown_slices = [(-0.58, 0.52)]
    for c_i, (y0, y1) in enumerate(crown_slices):
        ym = (y0 + y1) * 0.5
        rings = []
        for yy in (y0, ym, y1):
            t = max(0.05, min(0.95, (yy + 1.02) / 1.88))
            rad = math.sin(t * math.pi) ** 0.65
            rings.append((h_world + Vector((0.0, yy * hr, 0.03 * hr)), hr * (0.16 + 0.82 * rad), hr * (0.14 + 0.74 * rad), 0.0))
        c_plate = _make_armor_shell_segment(
            f"{bird_id}_crown_{c_i}",
            rings=rings,
            arc_start=math.radians(22.0),
            arc_end=math.radians(158.0),
            thickness=0.016,
            mat=crown_mat,
            seg=14,
            bevel_w=0.005,
        )
        objs.append(c_plate)

    # 3. Sculpted Cheek Armor Shields (crisp white-silver cheeks on BS-01 Falcon/Sparrow!)
    cheek_mat = mats["cheek"]
    for side in (-1, 1):
        if side > 0:
            a0, a1 = math.radians(-58.0), math.radians(6.0)
        else:
            a0, a1 = math.radians(174.0), math.radians(238.0)
        rings = [
            (h_world + Vector((0.0, -0.58 * hr, -0.05 * hr)), hr * 0.88, hr * 0.78, 0.0),
            (h_world + Vector((0.0, -0.05 * hr, -0.06 * hr)), hr * 0.96, hr * 0.84, 0.0),
            (h_world + Vector((0.0, 0.48 * hr, -0.08 * hr)), hr * 0.76, hr * 0.64, 0.0),
        ]
        chk = _make_armor_shell_segment(
            f"{bird_id}_cheek_{side}",
            rings=rings,
            arc_start=a0,
            arc_end=a1,
            thickness=0.015,
            mat=cheek_mat,
            seg=10,
            bevel_w=0.004,
        )
        objs.append(chk)

    # 4. Dark Mechanical Throat Bib / Chin Collar (signature sparrow/mecha detail!)
    bib_rings = [
        (h_world + Vector((0.0, -0.50 * hr, -0.10 * hr)), hr * 0.74, hr * 0.70, 0.0),
        (h_world + Vector((0.0, 0.05 * hr, -0.12 * hr)), hr * 0.84, hr * 0.76, 0.0),
        (h_world + Vector((0.0, 0.56 * hr, -0.10 * hr)), hr * 0.56, hr * 0.48, 0.0),
    ]
    bib_mat = mats["chest"] if bird_id != "swallow" else mats["cheek"]
    objs.append(
        _make_armor_shell_segment(
            f"{bird_id}_throat_bib",
            rings=bib_rings,
            arc_start=math.radians(-128.0),
            arc_end=math.radians(-52.0),
            thickness=0.014,
            mat=bib_mat,
            seg=10,
            bevel_w=0.004,
        )
    )

    # 5. Recessed Mechanical Camera Optic Eye Assembly (beveled housing + dark lens + glowing LED ring!)
    for side in (-1, 1):
        eye_loc = h_world + Vector((side * hr * 0.82, hr * 0.31, hr * 0.15))
        yaw = math.radians(side * -56.0)
        eye_rot = Euler((0.0, 0.0, yaw), "XYZ").to_matrix()
        out_n = eye_rot @ Vector((0.0, 1.0, 0.0))

        # Outer dark anodized optic housing barrel
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.027, depth=0.025, location=eye_loc)
        barrel = bpy.context.active_object
        barrel.rotation_euler = Euler((math.radians(90), 0.0, yaw), "XYZ")
        barrel.data.materials.append(mats["frame"])
        bev = barrel.modifiers.new("Bevel", "BEVEL")
        bev.width = 0.004
        bev.segments = 2
        apply_modifiers(barrel)
        objs.append(barrel)

        # Recessed dark black camera lens glass
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.019, depth=0.008, location=eye_loc + out_n * 0.012)
        lens = bpy.context.active_object
        lens.rotation_euler = Euler((math.radians(90), 0.0, yaw), "XYZ")
        lens.data.materials.append(mats["glass"])
        objs.append(lens)

        # Crisp thin glowing LED aperture ring inside the dark lens!
        bpy.ops.mesh.primitive_torus_add(
            major_segments=24,
            minor_segments=10,
            major_radius=0.013,
            minor_radius=0.0030,
            location=eye_loc + out_n * 0.017,
        )
        ring = bpy.context.active_object
        ring.rotation_euler = Euler((math.radians(90), 0.0, yaw), "XYZ")
        ring.data.materials.append(mats["eye"])
        objs.append(ring)

        # Subtle metallic brow ridge hood over camera housing
        brow_loc = eye_loc + Vector((0.0, 0.005, 0.040))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=brow_loc)
        brow = bpy.context.active_object
        brow.scale = (0.030, 0.070 if bird_id == "eagle" else 0.054, 0.012)
        brow.rotation_euler = Euler((-0.18, side * -0.25, yaw), "XYZ")
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        bv = brow.modifiers.new("Bevel", "BEVEL")
        bv.width = 0.004
        bv.segments = 2
        apply_modifiers(brow)
        brow.data.materials.append(mats["frame"])
        objs.append(brow)

    # 6. Sharp Two-Piece Sculpted Metallic Beak (Upper Culmen + Lower Mandible separated by crisp seam!)
    y0 = hr * 0.72
    bl = cfg["beak_len"]
    bd = cfg["beak_drop"]

    # Upper mandible (solid closed sculpted beak cone)
    bm_u = bmesh.new()
    if bird_id == "eagle":
        u_rings = [
            (h_world + Vector((0.0, y0, -0.005)), 0.072, 0.056, 0.0),
            (h_world + Vector((0.0, y0 + bl * 0.45, -0.015)), 0.052, 0.048, -0.18),
            (h_world + Vector((0.0, y0 + bl * 0.80, -0.048)), 0.026, 0.032, -0.45),
            (h_world + Vector((0.0, y0 + bl, bd)), 0.004, 0.006, -0.78),
        ]
    elif bird_id == "swallow":
        u_rings = [
            (h_world + Vector((0.0, y0, -0.008)), 0.040, 0.030, 0.0),
            (h_world + Vector((0.0, y0 + bl * 0.56, -0.014)), 0.023, 0.017, -0.04),
            (h_world + Vector((0.0, y0 + bl, bd)), 0.0025, 0.003, -0.09),
        ]
    else:
        u_rings = [
            (h_world + Vector((0.0, y0, -0.010)), 0.062, 0.044, 0.0),
            (h_world + Vector((0.0, y0 + bl * 0.55, -0.018)), 0.032, 0.024, -0.08),
            (h_world + Vector((0.0, y0 + bl, bd)), 0.004, 0.004, -0.14),
        ]
    _loft_rings(bm_u, u_rings, seg=16, closed=True)
    u_beak = create_mesh_object(f"{bird_id}_beak_upper", bm_u, [mats["beak"]], smooth=True)
    sub = u_beak.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifiers(u_beak)
    objs.append(u_beak)

    # Lower mandible (slightly recessed under upper beak creating a crisp mechanical mouth seam!)
    bm_l = bmesh.new()
    l_rings = [
        (h_world + Vector((0.0, y0 - 0.01, -0.042)), 0.044, 0.024, 0.0),
        (h_world + Vector((0.0, y0 + bl * 0.48, -0.044)), 0.022, 0.013, 0.05),
        (h_world + Vector((0.0, y0 + bl * 0.84, bd * 0.82 - 0.016)), 0.004, 0.004, 0.08),
    ]
    _loft_rings(bm_l, l_rings, seg=14)
    l_beak = create_mesh_object(f"{bird_id}_beak_lower", bm_l, [mats["frame"]], smooth=True)
    objs.append(l_beak)

    return objs


def _build_perched_layered_wings(bird_id: str, mats: dict[str, bpy.types.Material], cfg: dict) -> list[bpy.types.Object]:
    """Build compact folded wings from overlapping feather-shaped armor plates."""
    objs = []
    len_s, rx_s, tilt = cfg["len_s"], cfg["rx_s"], cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")
    wing_end = 0.78 if bird_id == "swallow" else (0.70 if bird_id == "eagle" else 0.66)
    wing_height = 0.105 if bird_id == "swallow" else (0.145 if bird_id == "eagle" else 0.12)

    for side in (-1, 1):
        bm = bmesh.new()
        stations = 13
        sections = []
        for i in range(stations):
            t = i / (stations - 1)
            y_norm = 0.30 - wing_end * t
            body_t = (y_norm + 0.82) / 1.44
            body_r = math.sin(max(0.015, min(0.985, body_t)) * math.pi) ** 1.08
            body_rx = (0.022 + 0.34 * body_r) * rx_s
            body_zc = -0.035 * math.sin(body_t * math.pi) + 0.10 * (body_t ** 2.2)
            half_h = 0.012 + wing_height * (math.sin(math.pi * t) ** 0.78)
            center_z = body_zc + 0.065 - 0.018 * t
            y = y_norm * len_s
            # Cross section follows the torso, then stands proud just enough to read as a wing.
            x_outer = side * (body_rx + 0.034)
            x_inner = side * (body_rx + 0.006)
            points = (
                Vector((x_outer, y, center_z + half_h)),
                Vector((x_outer, y, center_z - half_h)),
                Vector((x_inner, y, center_z - half_h)),
                Vector((x_inner, y, center_z + half_h)),
            )
            sections.append([bm.verts.new(rot @ point) for point in points])

        for i in range(stations - 1):
            a, b = sections[i], sections[i + 1]
            for j in range(4):
                face = bm.faces.new((a[j], b[j], b[(j + 1) % 4], a[(j + 1) % 4]))
                if j == 0 and 0.25 <= i / (stations - 1) <= 0.34:
                    face.material_index = 2
                elif j == 0 and i >= 11:
                    face.material_index = 1
        bm.faces.new(list(reversed(sections[0])))
        bm.faces.new(sections[-1])
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        wing = create_mesh_object(
            f"{bird_id}_folded_wing_{side}",
            bm,
            [mats["dorsal"], mats["primary"], mats["wingbar"]],
            smooth=True,
            uv_scale=1.8,
        )
        sub = wing.modifiers.new("Soft wing contour", "SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        apply_modifiers(wing)
        objs.append(wing)

        # Remiges run from the shoulder toward the tail. Individual beveled
        # plates break up the former smooth, bean-shaped side wing silhouette.
        plate_basis = Matrix((
            (0.0, 0.0, float(side)),
            (-1.0, 0.0, 0.0),
            (0.0, -float(side), 0.0),
        ))
        y_norm = 0.20
        body_t = (y_norm + 0.82) / 1.44
        body_r = math.sin(max(0.015, min(0.985, body_t)) * math.pi) ** 1.08
        body_rx = (0.022 + 0.34 * body_r) * rx_s
        body_zc = -0.035 * math.sin(body_t * math.pi) + 0.10 * (body_t ** 2.2)
        wing_cover = _make_beveled_feather_plate(
            f"{bird_id}_folded_wing_cover_{side}",
            length=0.72 if bird_id != "swallow" else 0.78,
            width=0.38 if bird_id != "eagle" else 0.41,
            thick=0.036,
            camber=0.026,
            mat=mats["primary"],
            tip_taper=0.32,
        )
        wing_cover.location = rot @ Vector((
            side * (body_rx + 0.040),
            y_norm * len_s,
            body_zc + 0.060,
        ))
        wing_cover.rotation_euler = (rot @ plate_basis).to_euler()
        objs.append(wing_cover)

        for idx in range(6):
            y_norm = 0.25 - idx * 0.075
            body_t = (y_norm + 0.82) / 1.44
            body_r = math.sin(max(0.015, min(0.985, body_t)) * math.pi) ** 1.08
            body_rx = (0.022 + 0.34 * body_r) * rx_s
            body_zc = -0.035 * math.sin(body_t * math.pi) + 0.10 * (body_t ** 2.2)
            feather = _make_beveled_feather_plate(
                f"{bird_id}_folded_remex_{side}_{idx}",
                length=0.54 - idx * 0.018,
                width=0.19 if bird_id != "eagle" else 0.21,
                thick=0.030,
                camber=0.020,
                mat=mats["primary"] if idx in (1, 3, 5) else mats["dorsal"],
                tip_taper=0.30,
            )
            feather.location = rot @ Vector((
                side * (body_rx + 0.050),
                y_norm * len_s,
                body_zc + 0.065,
            ))
            fan = Matrix.Rotation(math.radians((idx - 2.5) * 1.4), 3, "Z")
            feather.rotation_euler = (rot @ plate_basis @ fan).to_euler()
            objs.append(feather)

        # Smaller coverts overlap the roots of the long feathers, like a
        # short row of individually serviced armor tiles.
        for idx in range(4):
            y_norm = 0.19 - idx * 0.105
            body_t = (y_norm + 0.82) / 1.44
            body_r = math.sin(max(0.015, min(0.985, body_t)) * math.pi) ** 1.08
            body_rx = (0.022 + 0.34 * body_r) * rx_s
            body_zc = -0.035 * math.sin(body_t * math.pi) + 0.10 * (body_t ** 2.2)
            covert = _make_beveled_feather_plate(
                f"{bird_id}_folded_covert_{side}_{idx}",
                length=0.40,
                width=0.18,
                thick=0.028,
                camber=0.018,
                mat=mats["wingbar"] if idx in (1, 3) else mats["dorsal"],
                tip_taper=0.32,
            )
            covert.location = rot @ Vector((
                side * (body_rx + 0.067),
                y_norm * len_s,
                body_zc + 0.082,
            ))
            fan = Matrix.Rotation(math.radians((idx - 1.5) * 1.8), 3, "Z")
            covert.rotation_euler = (rot @ plate_basis @ fan).to_euler()
            objs.append(covert)

        # A short muted status light marks the fold hinge.
        led_p0 = rot @ Vector((side * (0.34 * rx_s + 0.05), 0.15 * len_s, 0.045))
        led_p1 = rot @ Vector((side * (0.34 * rx_s + 0.05), -0.05 * len_s, 0.01))
        objs.append(_make_cylinder_between(f"{bird_id}_wing_led_{side}", led_p0, led_p1, 0.009, 0.007, mats["led"], segs=8))

    return objs


def _build_layered_tail(bird_id: str, mats: dict[str, bpy.types.Material], cfg: dict) -> list[bpy.types.Object]:
    """Build stepped metallic overlapping tail feathers (deep V-forked twin blades for Swallow!)."""
    objs = []
    len_s, tilt = cfg["len_s"], cfg["tilt"]
    rot = Matrix.Rotation(tilt, 3, "X")

    if bird_id == "swallow":
        for side in (-1, 1):
            for layer in range(2):
                blade = _make_beveled_feather_plate(
                    f"swallow_tail_{side}_{layer}",
                    length=1.00 - layer * 0.20,
                    width=0.17,
                    thick=0.022,
                    camber=0.018,
                    mat=mats["dorsal"] if layer == 0 else mats["primary"],
                    tip_taper=0.10,
                )
                blade.location = rot @ Vector((side * (0.04 + layer * 0.02), -0.76 * len_s, 0.02 + layer * 0.012))
                blade.rotation_euler = Euler((tilt + 0.08, 0.0, math.radians(-90 + side * (30 - layer * 8))), "XYZ")
                objs.append(blade)
    else:
        count = 9 if bird_id == "eagle" else 7
        spread = 26.0 if bird_id == "eagle" else 20.0
        t_len = 0.82 if bird_id == "eagle" else 0.68
        for idx in range(count):
            frac = (idx / (count - 1)) * 2.0 - 1.0
            mat = mats["dorsal"] if (idx % 2 == 0) else mats["primary"]
            tb = _make_beveled_feather_plate(
                f"{bird_id}_tail_{idx}",
                length=t_len * (1.0 - 0.10 * abs(frac)),
                width=0.16,
                thick=0.022,
                camber=0.016,
                mat=mat,
                tip_taper=0.25,
            )
            tb.location = rot @ Vector((frac * 0.07, -0.75 * len_s, 0.02 + (1.0 - abs(frac)) * 0.012))
            tb.rotation_euler = Euler((tilt + 0.06, 0.0, math.radians(-90 - frac * spread)), "XYZ")
            objs.append(tb)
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
    return create_mesh_object(name, bm, [mat], smooth=True, uv_scale=4.0)


def _build_hydraulic_legs(bird_id: str, mats: dict[str, bpy.types.Material], cfg: dict) -> list[bpy.types.Object]:
    """Build detailed mechanical bird legs: armored thigh cuff, rotary hock servo, dual hydraulic struts & 3-segment talons."""
    objs = []
    leg_h, hip_x, s = cfg["leg_h"], cfg["hip_x"], cfg["leg_s"]
    claw_mat = mats["beak"] if bird_id == "eagle" else mats["frame"]

    for side in (-1, 1):
        hip = Vector((side * hip_x, 0.04, leg_h * 0.78))
        hock = Vector((side * hip_x * 0.90, -0.11, leg_h * 0.36))
        ankle = Vector((side * hip_x * 0.90, 0.06, 0.042))

        # 1. Armored White/Species Thigh Cuff + Dark Inner Piston Core
        objs.append(_make_cylinder_between(f"{bird_id}_thigh_armor_{side}", hip, hip.lerp(hock, 0.72), 0.072 * s, 0.048 * s, mats["chest"], segs=14))
        objs.append(_make_cylinder_between(f"{bird_id}_thigh_core_{side}", hip.lerp(hock, 0.55), hock, 0.036 * s, 0.028 * s, mats["frame"], segs=12))

        # 2. Bolted Mechanical Hock (Knee/Ankle) Rotary Servo Drum + Chrome End Caps
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.042 * s, depth=0.065 * s, location=hock)
        drum = bpy.context.active_object
        drum.rotation_euler = Euler((0.0, math.radians(90), 0.0), "XYZ")
        drum.data.materials.append(mats["frame"])
        objs.append(drum)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.020 * s, depth=0.078 * s, location=hock)
        cap = bpy.context.active_object
        cap.rotation_euler = Euler((0.0, math.radians(90), 0.0), "XYZ")
        cap.data.materials.append(mats["chrome"])
        objs.append(cap)

        # 3. Dual-Strut Mechanical Shin (Main dark gunmetal strut + parallel chrome rear hydraulic piston!)
        objs.append(_make_cylinder_between(f"{bird_id}_shin_main_{side}", hock, ankle, 0.031 * s, 0.024 * s, mats["frame"], segs=12))
        p_top = hock + Vector((0.0, -0.026 * s, 0.015 * s))
        p_mid = hock.lerp(ankle, 0.52) + Vector((0.0, -0.024 * s, 0.0))
        p_bot = ankle + Vector((0.0, -0.020 * s, 0.02 * s))
        objs.append(_make_cylinder_between(f"{bird_id}_piston_cyl_{side}", p_top, p_mid, 0.013 * s, 0.012 * s, mats["frame"], segs=10))
        objs.append(_make_cylinder_between(f"{bird_id}_piston_rod_{side}", p_mid, p_bot, 0.010 * s, 0.010 * s, mats["chrome"], segs=10))

        # Ankle knuckle ring
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.028 * s, location=ankle)
        ak = bpy.context.active_object
        ak.data.materials.append(mats["frame"])
        objs.append(ak)

        # 4. 3-Segment Articulated Mechanical Toes + Curved Metallic Talons resting on Z=0
        for ang, t_len in ((-32.0, 0.16 * s), (0.0, 0.19 * s), (32.0, 0.16 * s), (180.0, 0.12 * s)):
            rad = math.radians(ang)
            fwd = Vector((math.sin(rad), math.cos(rad), 0.0))
            j1 = ankle + fwd * (t_len * 0.42) + Vector((0, 0, -0.008))
            j2 = ankle + fwd * (t_len * 0.78) + Vector((0, 0, -0.016))
            tip = ankle + fwd * t_len + Vector((0, 0, -0.038))
            objs.append(_make_cylinder_between(f"{bird_id}_toe1_{side}_{int(ang)}", ankle, j1, 0.018 * s, 0.015 * s, mats["frame"], segs=10))
            objs.append(_make_cylinder_between(f"{bird_id}_toe2_{side}_{int(ang)}", j1, j2, 0.015 * s, 0.012 * s, mats["frame"], segs=10))
            objs.append(_make_cylinder_between(f"{bird_id}_claw_{side}_{int(ang)}", j2, tip, 0.012 * s, 0.004 * s, claw_mat, segs=10))
            # Tiny chrome joint rivets at toe knuckles
            for jpt in (j1, j2):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.014 * s, location=jpt)
                kn = bpy.context.active_object
                kn.data.materials.append(mats["chrome"])
                objs.append(kn)

    return objs


def _make_flight_wing_panel(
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
) -> bpy.types.Object:
    bm = bmesh.new()
    stations = 7
    rv_list = []
    for i in range(stations):
        t = i / (stations - 1)
        x = t * span
        le_y = root_chord * 0.50 - sweep_y * (t ** 1.35)
        chord = root_chord * (1.0 - t) + tip_chord * t
        te_y = le_y - chord
        mid_y = (le_y + te_y) * 0.5
        z_b = dihedral_z * t + camber * math.sin(t * math.pi * 0.8)
        th = thickness * (1.0 - 0.62 * t)
        pts = [
            Vector((x, le_y, z_b)),
            Vector((x, le_y * 0.62 + mid_y * 0.38, z_b + th * 0.65)),
            Vector((x, mid_y, z_b + th * 0.45)),
            Vector((x, te_y, z_b - th * 0.04)),
            Vector((x, te_y * 0.55 + mid_y * 0.45, z_b - th * 0.25)),
            Vector((x, le_y * 0.55 + mid_y * 0.45, z_b - th * 0.35)),
        ]
        rv_list.append([bm.verts.new(p) for p in pts])

    for i in range(stations - 1):
        r0, r1 = rv_list[i], rv_list[i + 1]
        for j in range(6):
            jn = (j + 1) % 6
            f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            f.material_index = 0 if j < 3 else 1
    bm.faces.new(list(reversed(rv_list[0])))
    bm.faces.new(rv_list[-1])

    obj = create_mesh_object(name, bm, [mat_top, mat_bot], smooth=True, uv_scale=1.8)
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    apply_modifiers(obj)
    auto_uv_box(obj, 1.8)
    return obj


def _build_articulated_flight_wings(bird_id: str, mats: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    """Two-joint (shoulder + elbow) mechanical spread wings with cyan LED trim & primary tip blades."""
    if bird_id == "eagle":
        span_in, span_out, chord, sweep, sh_x = 1.50, 1.55, 0.94, 0.34, 0.28
    elif bird_id == "swallow":
        span_in, span_out, chord, sweep, sh_x = 1.38, 1.65, 0.58, 0.85, 0.20
    else:
        span_in, span_out, chord, sweep, sh_x = 1.28, 1.34, 0.76, 0.46, 0.24

    created = []
    for side in (-1, 1):
        sfx = "L" if side == -1 else "R"
        sh_piv = bpy.data.objects.new(f"wing_pivot_{sfx}", None)
        sh_piv.location = Vector((side * sh_x, 0.14, 0.08))
        bpy.context.collection.objects.link(sh_piv)
        created.append(sh_piv)

        w_in = _make_flight_wing_panel(
            f"{bird_id}_wing_in_{sfx}",
            span_in, chord, chord * 0.72, sweep * 0.40, 0.14, 0.11, 0.05, mats["dorsal"], mats["chest"]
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

        # Glowing cyan leading-edge energy strip along inner wing
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=Vector((side * span_in * 0.50, chord * 0.36 - sweep * 0.18, 0.11)))
        led = bpy.context.active_object
        led.scale = (span_in * 0.72, 0.032, 0.024)
        led.rotation_euler = Euler((0.0, side * -0.09, side * -0.14), "XYZ")
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        led.data.materials.append(mats["led"])
        led.parent = sh_piv
        created.append(led)

        # Short secondary feathers soften the trailing edge of the inner wing.
        in_sweep = sweep * 0.40
        in_tip_chord = chord * 0.72
        for feather_idx in range(5):
            t = (feather_idx + 0.8) / 6.5
            x = span_in * t
            le_y = chord * 0.50 - in_sweep * (t ** 1.35)
            local_chord = chord * (1.0 - t) + in_tip_chord * t
            te_y = le_y - local_chord
            panel_z = 0.14 * t + 0.05 * math.sin(t * math.pi * 0.8)
            panel_thick = 0.11 * (1.0 - 0.62 * t)
            feather = _make_beveled_feather_plate(
                f"{bird_id}_flight_secondary_{sfx}_{feather_idx}",
                length=span_in * (0.23 - 0.04 * t),
                width=0.22 if bird_id != "eagle" else 0.25,
                thick=0.028,
                camber=0.020,
                mat=mats["primary"] if feather_idx % 2 == 0 else mats["dorsal"],
                tip_taper=0.32,
            )
            feather.location = Vector((x, te_y + 0.10, panel_z + panel_thick * 0.65 + 0.022))
            feather.rotation_euler = Euler((0.0, 0.0, -side * (0.03 + t * 0.10)), "XYZ")
            if side < 0:
                feather.scale = (-1.0, 1.0, 1.0)
                bpy.context.view_layer.objects.active = feather
                feather.select_set(True)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.flip_normals()
                bpy.ops.object.mode_set(mode="OBJECT")
                feather.select_set(False)
            feather.parent = sh_piv
            created.append(feather)

        el_piv = bpy.data.objects.new(f"elbow_pivot_{sfx}", None)
        el_piv.location = Vector((side * (span_in - 0.04), -sweep * 0.36, 0.14))
        el_piv.parent = sh_piv
        bpy.context.collection.objects.link(el_piv)
        created.append(el_piv)

        w_out = _make_flight_wing_panel(
            f"{bird_id}_wing_out_{sfx}",
            span_out, chord * 0.70, chord * 0.18, sweep * 0.95, 0.10, 0.065, 0.04, mats["wingbar"], mats["primary"]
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

        # Layer primary feather plates over the trailing edge of the outer
        # wing. They share the elbow pivot, so they follow the flight wing.
        out_root_chord = chord * 0.70
        out_tip_chord = chord * 0.18
        out_sweep = sweep * 0.95
        for feather_idx in range(7):
            t = (feather_idx + 0.65) / 8.0
            x = span_out * t
            le_y = out_root_chord * 0.50 - out_sweep * (t ** 1.35)
            local_chord = out_root_chord * (1.0 - t) + out_tip_chord * t
            te_y = le_y - local_chord
            panel_z = 0.10 * t + 0.04 * math.sin(t * math.pi * 0.8)
            panel_thick = 0.065 * (1.0 - 0.62 * t)
            feather = _make_beveled_feather_plate(
                f"{bird_id}_flight_primary_{sfx}_{feather_idx}",
                length=span_out * (0.32 - 0.08 * t),
                width=0.22 if bird_id != "eagle" else 0.25,
                thick=0.026,
                camber=0.018,
                mat=mats["primary"] if feather_idx % 2 == 0 else mats["dorsal"],
                tip_taper=0.30,
            )
            feather.location = Vector((x, te_y + 0.045, panel_z + panel_thick * 0.65 + 0.022))
            feather.rotation_euler = Euler((0.0, 0.0, -side * (0.04 + t * 0.16)), "XYZ")
            if side < 0:
                feather.scale = (-1.0, 1.0, 1.0)
                bpy.context.view_layer.objects.active = feather
                feather.select_set(True)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.flip_normals()
                bpy.ops.object.mode_set(mode="OBJECT")
                feather.select_set(False)
            feather.parent = el_piv
            created.append(feather)

        # 4 sculpted dark metallic wingtip primary feathers
        for t_i in range(4):
            tip_b = _make_beveled_feather_plate(
                f"{bird_id}_tip_{sfx}_{t_i}",
                length=span_out * (0.28 - t_i * 0.04),
                width=0.085,
                thick=0.022,
                camber=0.02,
                mat=mats["primary"],
                tip_taper=0.14,
            )
            tip_b.location = Vector((side * (span_out * 0.85), -sweep * (0.76 + t_i * 0.13), 0.10 - t_i * 0.01))
            tip_b.rotation_euler = Euler((0.0, 0.0, side * (-0.10 - t_i * 0.12)), "XYZ")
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
    cfg = _species_params(bird_id, perched=perched)

    torso = _build_armored_torso(bird_id, mats, cfg)
    head = _build_armored_head(bird_id, mats, cfg)
    tail = _build_layered_tail(bird_id, mats, cfg)
    body_objs = torso + head + tail

    if perched:
        wings = _build_perched_layered_wings(bird_id, mats, cfg)
        body_objs.extend(wings)
        for o in body_objs:
            o.location.z += cfg["leg_h"]
        _build_hydraulic_legs(bird_id, mats, cfg)
        out_name = f"bird_{bird_id}_perched.glb"
    else:
        _build_articulated_flight_wings(bird_id, mats)
        out_name = f"bird_{bird_id}_flight.glb"

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_animations=False,
        export_yup=True,
    )
    print(f"Exported High-Detail PBR Blender GLB: {out_path}")


def main():
    for bird_id in ("falcon", "eagle", "swallow"):
        export_bird(bird_id, perched=True)
        export_bird(bird_id, perched=False)


if __name__ == "__main__":
    main()
