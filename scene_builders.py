"""High-detail procedural 3D models, Control Room, and GTA-style maps for Bird Striker."""

from __future__ import annotations

import math
import os
import random
from direct.actor.Actor import Actor
from panda3d.core import (
    CardMaker,
    ColorBlendAttrib,
    Fog,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    NodePath,
    PNMImage,
    SamplerState,
    Texture,
    TransparencyAttrib,
    Vec3,
)

try:
    import gltf
except ImportError:  # pragma: no cover - optional fallback
    gltf = None

from game_logic import BIRD_SPECS, BirdSpec, PlaneSizeSpec, TerrainId, WeatherSpec

_ASSETS_MODELS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "assets", "models")
)
_GLB_CACHE: dict[str, NodePath] = {}


def _load_blender_glb(filename: str, as_actor: bool = False) -> NodePath | Actor | None:
    """Load a Blender-exported PBR .glb model via panda3d-gltf (cached for instant swaps)."""
    if gltf is None:
        return None
    full_path = os.path.join(_ASSETS_MODELS_DIR, filename)
    if not os.path.isfile(full_path):
        return None
    if not as_actor and filename in _GLB_CACHE:
        clone = NodePath(f"glb_{filename}")
        _GLB_CACHE[filename].copy_to(clone)
        return clone
    settings = gltf.GltfSettings(legacy_materials=False)
    model_root = gltf.load_model(full_path, gltf_settings=settings)
    np = NodePath(model_root)
    np.set_two_sided(False)
    if as_actor:
        return Actor(np)
    _GLB_CACHE[filename] = np
    clone = NodePath(f"glb_{filename}")
    np.copy_to(clone)
    return clone


# ----------------------------------------------------------------------
# Procedural Mesh Primitives
# ----------------------------------------------------------------------
def make_box(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    color: tuple[float, float, float, float],
) -> NodePath:
    """Create a centered shaded 3D box GeomNode."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz)]),
    ]

    tris = GeomTriangles(Geom.UH_static)
    idx = 0
    for nrm, corners in faces:
        shade = 1.0 if nrm[2] > 0 else (0.74 if nrm[2] < 0 else 0.90)
        fc = (color[0] * shade, color[1] * shade, color[2] * shade, color[3])
        for c in corners:
            vertex.add_data3(*c)
            normal.add_data3(*nrm)
            col.add_data4(*fc)
        tris.add_vertices(idx, idx + 1, idx + 2)
        tris.add_vertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


def make_lathe(
    name: str,
    profile: list[tuple[float, float, float]],
    color: tuple[float, float, float, float],
    segments: int = 16,
    scale_x: float = 1.0,
    scale_z: float = 1.0,
) -> NodePath:
    """Revolve a profile of (y, radius, z_offset) around the Y axis for sleek fuselages/cones."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    rings = len(profile)
    stride = segments + 1
    for i, (y, r, z_off) in enumerate(profile):
        # Estimate axial normal slope
        if i == 0:
            dy = profile[1][0] - y
            dr = profile[1][1] - r
        elif i == rings - 1:
            dy = y - profile[i - 1][0]
            dr = r - profile[i - 1][1]
        else:
            dy = profile[i + 1][0] - profile[i - 1][0]
            dr = profile[i + 1][1] - profile[i - 1][1]
        ny = -dr / max(1e-4, math.hypot(dy, dr))
        nr = dy / max(1e-4, math.hypot(dy, dr))

        for j in range(stride):
            theta = (j / segments) * math.tau
            ct = math.cos(theta)
            st = math.sin(theta)
            vx = r * scale_x * ct
            vz = z_off + r * scale_z * st
            n_vec = Vec3(nr * ct / max(0.2, scale_x), ny, nr * st / max(0.2, scale_z))
            if n_vec.length() > 1e-5:
                n_vec.normalize()
            else:
                n_vec = Vec3(0, 1, 0)
            shade = 0.88 + 0.12 * n_vec.get_z()
            vertex.add_data3(vx, y, vz)
            normal.add_data3(n_vec.get_x(), n_vec.get_y(), n_vec.get_z())
            col.add_data4(color[0] * shade, color[1] * shade, color[2] * shade, color[3])

    tris = GeomTriangles(Geom.UH_static)
    for i in range(rings - 1):
        for j in range(segments):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            tris.add_vertices(a, b, c)
            tris.add_vertices(a, c, d)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


def make_swept_wing(
    name: str,
    side: int,
    span: float,
    root_chord: float,
    tip_chord: float,
    sweep: float,
    dihedral: float,
    thickness: float,
    color: tuple[float, float, float, float],
) -> NodePath:
    """Create a tapered, swept 3D airfoil-style wing extending toward `side` (-1 left, +1 right)."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    # Root section at x = 0, tip section at x = side * span
    r_le = root_chord * 0.5
    r_te = -root_chord * 0.5
    t_le = r_le - sweep
    t_te = t_le - tip_chord
    tx = side * span
    tz = dihedral
    t_thick = thickness * 0.45

    # Corners: (lead_top, lead_bot, trail_top, trail_bot)
    rl_t = (0.0, r_le, thickness * 0.55)
    rl_b = (0.0, r_le, -thickness * 0.35)
    rt_t = (0.0, r_te, thickness * 0.25)
    rt_b = (0.0, r_te, -thickness * 0.25)

    tl_t = (tx, t_le, tz + t_thick * 0.55)
    tl_b = (tx, t_le, tz - t_thick * 0.35)
    tt_t = (tx, t_te, tz + t_thick * 0.25)
    tt_b = (tx, t_te, tz - t_thick * 0.25)

    def add_quad(p0, p1, p2, p3, shade=1.0):
        # Ensure consistent outward normal via cross product
        v0 = Vec3(*p0)
        v1 = Vec3(*p1)
        v2 = Vec3(*p2)
        n = (v1 - v0).cross(v2 - v0)
        if n.length() > 1e-5:
            n.normalize()
        else:
            n = Vec3(0, 0, 1)
        pts = [p0, p1, p2, p3]
        base = vertex.getWriteRow()
        for p in pts:
            vertex.add_data3(*p)
            normal.add_data3(n.get_x(), n.get_y(), n.get_z())
            col.add_data4(color[0] * shade, color[1] * shade, color[2] * shade, color[3])
        tris.add_vertices(base, base + 1, base + 2)
        tris.add_vertices(base, base + 2, base + 3)

    tris = GeomTriangles(Geom.UH_static)
    if side > 0:
        add_quad(rl_t, tl_t, tt_t, rt_t, 1.02)  # Top
        add_quad(rl_b, rt_b, tt_b, tl_b, 0.72)  # Bottom
        add_quad(rl_t, rl_b, tl_b, tl_t, 0.92)  # Leading edge
        add_quad(rt_t, tt_t, tt_b, rt_b, 0.80)  # Trailing edge
        add_quad(tl_t, tl_b, tt_b, tt_t, 0.86)  # Tip
    else:
        add_quad(rl_t, rt_t, tt_t, tl_t, 1.02)  # Top
        add_quad(rl_b, tl_b, tt_b, rt_b, 0.72)  # Bottom
        add_quad(rl_t, tl_t, tl_b, rl_b, 0.92)  # Leading edge
        add_quad(rt_t, rt_b, tt_b, tt_t, 0.80)  # Trailing edge
        add_quad(tl_t, tt_t, tt_b, tl_b, 0.86)  # Tip

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


# ----------------------------------------------------------------------
# Mechanical Bird & First-Person Cockpit Rig
# ----------------------------------------------------------------------
def _bird_palette(
    bird_id: str,
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]:
    """Return (back_col, chest_col, eye_glow, accent_col) for each mechanical species."""
    if bird_id == "eagle":
        return (
            (0.20, 0.17, 0.16, 1.0),  # Dark charcoal-bronze armor
            (0.84, 0.78, 0.66, 1.0),  # Warm ivory-gold breast/head plates
            (1.00, 0.74, 0.16, 1.0),  # Fierce amber raptor optics
            (0.92, 0.62, 0.18, 1.0),  # Gold trim
        )
    if bird_id == "swallow":
        return (
            (0.10, 0.28, 0.62, 1.0),  # Deep metallic cobalt blue
            (0.93, 0.96, 1.00, 1.0),  # Crisp white belly
            (0.22, 0.96, 1.00, 1.0),  # Cyan visor optics
            (0.82, 0.34, 0.18, 1.0),  # Throat rust-orange accent
        )
    # falcon / sparrow default (inspired by armored sparrow-falcon drone)
    return (
        (0.42, 0.28, 0.20, 1.0),  # Chestnut-slate dorsal armor
        (0.90, 0.92, 0.95, 1.0),  # Armored white-silver breast
        (0.20, 0.92, 1.00, 1.0),  # Glowing cyan optic eyes
        (0.22, 0.88, 1.00, 1.0),  # Cyan LED seam
    )


def _make_split_lathe(
    name: str,
    profile: list[tuple[float, float, float]],
    top_col: tuple[float, float, float, float],
    bot_col: tuple[float, float, float, float],
    segments: int = 22,
    scale_x: float = 1.0,
    scale_z: float = 1.0,
    split_sin: float = 0.08,
    blend_band: float = 0.14,
) -> NodePath:
    """Single seamless lathe mesh with smooth dorsal/ventral armor coloring (zero z-fighting)."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    rings = len(profile)
    stride = segments + 1
    for i, (y, r, z_off) in enumerate(profile):
        if i == 0:
            dy = profile[1][0] - y
            dr = profile[1][1] - r
        elif i == rings - 1:
            dy = y - profile[i - 1][0]
            dr = r - profile[i - 1][1]
        else:
            dy = profile[i + 1][0] - profile[i - 1][0]
            dr = profile[i + 1][1] - profile[i - 1][1]
        ny = -dr / max(1e-4, math.hypot(dy, dr))
        nr = dy / max(1e-4, math.hypot(dy, dr))

        for j in range(stride):
            theta = (j / segments) * math.tau
            ct = math.cos(theta)
            st = math.sin(theta)
            vx = r * scale_x * ct
            vz = z_off + r * scale_z * st
            n_vec = Vec3(nr * ct / max(0.2, scale_x), ny, nr * st / max(0.2, scale_z))
            if n_vec.length() > 1e-5:
                n_vec.normalize()
            else:
                n_vec = Vec3(0, 1, 0)

            w = max(0.0, min(1.0, (st - (split_sin - blend_band * 0.5)) / max(1e-3, blend_band)))
            base_c = (
                bot_col[0] + (top_col[0] - bot_col[0]) * w,
                bot_col[1] + (top_col[1] - bot_col[1]) * w,
                bot_col[2] + (top_col[2] - bot_col[2]) * w,
                1.0,
            )
            shade = 0.86 + 0.14 * n_vec.get_z()
            vertex.add_data3(vx, y, vz)
            normal.add_data3(n_vec.get_x(), n_vec.get_y(), n_vec.get_z())
            col.add_data4(base_c[0] * shade, base_c[1] * shade, base_c[2] * shade, 1.0)

    tris = GeomTriangles(Geom.UH_static)
    for i in range(rings - 1):
        for j in range(segments):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            tris.add_vertices(a, b, c)
            tris.add_vertices(a, c, d)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


def _make_limb_segment(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    color: tuple[float, float, float, float],
) -> NodePath:
    """Create a tapered limb cylinder spanning exact 3D points p0 -> p1."""
    v0 = Vec3(*p0)
    v1 = Vec3(*p1)
    diff = v1 - v0
    length = max(0.02, diff.length())
    seg = make_lathe(
        name,
        [(0.0, r0 * 0.7, 0.0), (0.04 * length, r0, 0.0), (0.96 * length, r1, 0.0), (length, r1 * 0.65, 0.0)],
        color,
        segments=10,
    )
    seg.set_pos(v0)
    seg.look_at(v1)
    return seg


def _make_folded_wing_shell(
    name: str,
    side: int,
    length: float,
    width: float,
    back_col: tuple[float, float, float, float],
    chest_col: tuple[float, float, float, float],
    dark_col: tuple[float, float, float, float],
    led_col: tuple[float, float, float, float],
) -> NodePath:
    """Create a smooth contoured teardrop folded wing shell (replaces boxy feather planks)."""
    shell = NodePath(name)

    # Upper sculpted covert airfoil (hugs curved bird flank without sticking out)
    profile = [
        (-length * 0.62, 0.015, -0.09),
        (-length * 0.36, 0.075, -0.05),
        (-length * 0.05, 0.135, 0.01),
        (length * 0.24, 0.120, 0.04),
        (length * 0.42, 0.035, 0.03),
    ]
    cover = _make_split_lathe(
        f"{name}_shell",
        profile,
        top_col=back_col,
        bot_col=dark_col,
        segments=14,
        scale_x=width,
        scale_z=1.35,
        split_sin=-0.10,
        blend_band=0.16,
    )
    cover.set_pos(side * 0.03, 0.0, 0.0)
    cover.set_r(side * -18)
    cover.set_p(-10)
    cover.reparent_to(shell)

    # Crisp primary feather accent ribs drawn cleanly with LineSegs (zero blocky geometry)
    ls = LineSegs(f"{name}_feathers")
    ls.set_thickness(2.0)
    ls.set_color(*chest_col)
    for k in range(5):
        frac = k / 4.0
        y0 = 0.10 * length - frac * 0.28 * length
        z0 = 0.06 - frac * 0.05
        y1 = -0.34 * length - frac * 0.24 * length
        z1 = -0.03 - frac * 0.06
        ls.move_to(side * (width * 0.11), y0, z0)
        ls.draw_to(side * (width * 0.06), y1, z1)
    shell.attach_new_node(ls.create())

    # Glowing shoulder LED seam
    led_ls = LineSegs(f"{name}_led")
    led_ls.set_thickness(2.6)
    led_ls.set_color(*led_col)
    led_ls.move_to(side * (width * 0.09), length * 0.28, 0.06)
    led_ls.draw_to(side * (width * 0.11), 0.0, 0.04)
    shell.attach_new_node(led_ls.create())

    return shell


def _make_flight_wing(
    bird: BirdSpec,
    side: int,
    back_col: tuple[float, float, float, float],
    chest_col: tuple[float, float, float, float],
    dark_col: tuple[float, float, float, float],
) -> NodePath:
    """Create one articulated spread wing hinged at the shoulder for flapping flight."""
    pivot = NodePath(f"wing_pivot_{side}")
    if bird.id == "eagle":
        in_span, out_span, chord, sweep = 1.48, 1.48, 0.92, 0.30
    elif bird.id == "swallow":
        in_span, out_span, chord, sweep = 1.42, 1.56, 0.56, 0.72
    else:
        in_span, out_span, chord, sweep = 1.28, 1.24, 0.74, 0.42

    inner = make_swept_wing(
        f"wing_in_{side}",
        side=side,
        span=in_span,
        root_chord=chord,
        tip_chord=chord * 0.64,
        sweep=sweep * 0.48,
        dihedral=0.14,
        thickness=0.095,
        color=back_col,
    )
    inner.reparent_to(pivot)

    outer = make_swept_wing(
        f"wing_out_{side}",
        side=side,
        span=out_span,
        root_chord=chord * 0.62,
        tip_chord=chord * 0.18,
        sweep=sweep,
        dihedral=0.10,
        thickness=0.055,
        color=chest_col,
    )
    outer.set_pos(side * (in_span - 0.04), -sweep * 0.48, 0.14)
    outer.reparent_to(pivot)

    # Crisp primary feather lines along wing top (instead of thick rectangular boxes)
    ls = LineSegs(f"wing_ribs_{side}")
    ls.set_thickness(1.6)
    ls.set_color(*dark_col)
    for k in range(5):
        frac = k / 4.0
        x_in = side * (in_span * (0.45 + 0.45 * frac))
        ls.move_to(x_in, chord * 0.25 - frac * sweep * 0.35, 0.08 + 0.08 * frac)
        ls.draw_to(x_in + side * 0.26, -chord * 0.36 - frac * sweep * 0.55, 0.06 + 0.08 * frac)
    pivot.attach_new_node(ls.create())
    return pivot


def build_mechanical_bird(bird: BirdSpec, bomb_count: int, perched: bool = False) -> NodePath:
    """Build a species-distinct mechanical bird using Blender .glb models (with procedural fallback)."""
    _ = bomb_count  # Bombs are intentionally hidden externally per user request

    flight_mesh = _load_blender_glb(f"bird_{bird.id}_flight.glb", as_actor=False)
    perched_mesh = _load_blender_glb(f"bird_{bird.id}_perched.glb", as_actor=False) if perched else None

    if flight_mesh is not None and (not perched or perched_mesh is not None):
        root = NodePath(f"bird_{bird.id}")
        flight_mesh.reparent_to(root)
        flight_mesh.set_name("flight_mesh")
        root.set_python_tag("flight_mesh", flight_mesh)
        if perched and perched_mesh is not None:
            perched_mesh.reparent_to(root)
            perched_mesh.set_name("perched_mesh")
            perched_mesh.show()
            flight_mesh.hide()
            root.set_python_tag("perched_mesh", perched_mesh)
        else:
            flight_mesh.show()
        return root

    root = NodePath(f"bird_{bird.id}")
    back_col, chest_col, eye_glow, accent_col = _bird_palette(bird.id)
    dark_metal = (0.14, 0.16, 0.20, 1.0)
    beak_col = (0.18, 0.21, 0.26, 1.0) if bird.id != "eagle" else (0.86, 0.64, 0.20, 1.0)

    # Species-specific structural proportions so Falcon, Eagle, and Swallow look genuinely distinct
    if bird.id == "eagle":
        len_s, rad_x, rad_z = 1.10, 1.08, 1.06
        head_y, head_z, head_r = 0.72, 0.22, 0.23
        beak_len, beak_drop = 0.34, -0.095
        leg_h = 0.76
    elif bird.id == "swallow":
        len_s, rad_x, rad_z = 1.18, 0.76, 0.80
        head_y, head_z, head_r = 0.76, 0.15, 0.175
        beak_len, beak_drop = 0.26, -0.025
        leg_h = 0.62
    else:  # falcon / sparrow
        len_s, rad_x, rad_z = 1.00, 0.94, 0.95
        head_y, head_z, head_r = 0.64, 0.19, 0.205
        beak_len, beak_drop = 0.24, -0.04
        leg_h = 0.70

    body = root.attach_new_node("bird_body")
    if perched:
        body.set_pos(0.0, 0.0, leg_h)
        body.set_p(24 if bird.id != "swallow" else 16)
    else:
        body.set_pos(0.0, 0.0, 0.0)

    # 1. Single seamless bi-color torso (eliminates chest/dorsal clipping seams)
    torso_profile = [
        (-0.82 * len_s, 0.030, 0.02),
        (-0.52 * len_s, 0.195, 0.01),
        (-0.18 * len_s, 0.335, 0.00),
        (0.18 * len_s, 0.365, 0.00),
        (0.48 * len_s, 0.285, 0.04),
        (0.70 * len_s, 0.155, 0.09),
    ]
    torso = _make_split_lathe(
        "bird_torso",
        torso_profile,
        top_col=back_col,
        bot_col=chest_col,
        segments=24,
        scale_x=rad_x,
        scale_z=rad_z,
        split_sin=0.14 if bird.id != "eagle" else -0.05,
        blend_band=0.12,
    )
    torso.reparent_to(body)

    # Eagle gets an armored golden-trim neck mantle collar
    if bird.id == "eagle":
        collar = make_lathe(
            "eagle_collar",
            [(0.44, 0.29, 0.05), (0.58, 0.25, 0.09), (0.70, 0.17, 0.12)],
            chest_col,
            segments=18,
            scale_x=1.06,
            scale_z=0.98,
        )
        collar.reparent_to(body)
    elif bird.id == "swallow":
        # Crimson-orange throat bib unique to Swallow
        bib = make_lathe(
            "swallow_bib",
            [(0.46, 0.15, -0.02), (0.62, 0.17, 0.03), (0.74, 0.10, 0.08)],
            accent_col,
            segments=14,
            scale_x=0.72,
            scale_z=0.80,
        )
        bib.reparent_to(body)

    # 2. Seamless bi-color head (single lathe mesh -> zero oval z-fighting patch!)
    head = body.attach_new_node("bird_head")
    head.set_pos(0.0, head_y, head_z)
    if perched:
        head.set_p(-20 if bird.id != "swallow" else -14)

    skull_profile = [
        (-head_r * math.cos(a), max(0.004, head_r * math.sin(a)), 0.0)
        for a in [i * math.pi / 10.0 for i in range(11)]
    ]
    head_top = chest_col if bird.id == "eagle" else back_col
    head_bot = back_col if bird.id == "eagle" else chest_col
    skull = _make_split_lathe(
        "bird_skull",
        skull_profile,
        top_col=head_top,
        bot_col=head_bot,
        segments=22,
        scale_x=0.90 if bird.id == "swallow" else 0.96,
        scale_z=0.92,
        split_sin=0.06,
        blend_band=0.10,
    )
    skull.reparent_to(head)

    # Dual glowing circular camera optics (+ fierce brow shields for Eagle)
    for side in (-1, 1):
        socket = make_lathe(
            f"eye_socket_{side}",
            [(-0.025, 0.052, 0.0), (0.025, 0.052, 0.0)],
            dark_metal,
            segments=14,
        )
        socket.set_pos(side * (head_r * 0.78), head_r * 0.42, head_r * 0.14)
        socket.set_h(side * -52)
        socket.reparent_to(head)

        iris = make_lathe(
            f"eye_iris_{side}",
            [(0.016, 0.036, 0.0), (0.036, 0.024, 0.0)],
            eye_glow,
            segments=14,
        )
        iris.set_pos(side * (head_r * 0.78), head_r * 0.42, head_r * 0.14)
        iris.set_h(side * -52)
        iris.reparent_to(head)

        if bird.id == "eagle":
            brow = make_box(f"eagle_brow_{side}", 0.03, 0.10, 0.022, dark_metal)
            brow.set_pos(side * (head_r * 0.68), head_r * 0.42, head_r * 0.28)
            brow.set_hpr(side * -52, -16, side * -14)
            brow.reparent_to(head)

    # Sculpted species-specific beak (hooked for Eagle, sleek needle for Swallow, stout cone for Falcon)
    if bird.id == "eagle":
        beak_profile = [
            (head_r * 0.65, 0.095, -0.01),
            (head_r * 0.65 + beak_len * 0.48, 0.068, -0.025),
            (head_r * 0.65 + beak_len * 0.82, 0.034, -0.055),
            (head_r * 0.65 + beak_len, 0.005, beak_drop),
        ]
    else:
        beak_profile = [
            (head_r * 0.70, 0.075, -0.01),
            (head_r * 0.70 + beak_len * 0.55, 0.042, beak_drop * 0.55),
            (head_r * 0.70 + beak_len, 0.005, beak_drop),
        ]
    beak = make_lathe("bird_beak", beak_profile, beak_col, segments=12, scale_x=0.84, scale_z=0.78)
    beak.reparent_to(head)

    # 3. Wings: clean folded teardrop shells (for perched hangar idle) + articulated flight wings (for launch flap & flight)
    folded_root = body.attach_new_node("folded_wings")
    flight_root = body.attach_new_node("flight_wings")
    wing_len = 1.05 if bird.id == "swallow" else (0.98 if bird.id == "eagle" else 0.86)
    wing_w = 0.62 if bird.id == "swallow" else (0.92 if bird.id == "eagle" else 0.76)

    for side in (-1, 1):
        fshell = _make_folded_wing_shell(
            f"fold_shell_{side}",
            side=side,
            length=wing_len,
            width=wing_w,
            back_col=back_col,
            chest_col=chest_col,
            dark_col=dark_metal,
            led_col=accent_col,
        )
        fshell.set_pos(side * (0.28 * rad_x), 0.05, 0.05)
        fshell.reparent_to(folded_root)

        fwing = _make_flight_wing(bird, side, back_col, chest_col, dark_metal)
        fwing.set_pos(side * (0.22 * rad_x), 0.14, 0.08)
        fwing.reparent_to(flight_root)

    if perched:
        folded_root.show()
        flight_root.hide()
    else:
        folded_root.hide()
        flight_root.show()

    # 4. Tail geometry: Swallow gets deep V-forked tail; Falcon/Eagle get clean tapered fan tail
    tail_root = body.attach_new_node("bird_tail")
    if bird.id == "swallow":
        for side in (-1, 1):
            streamer = make_swept_wing(
                f"tail_fork_{side}",
                side=side,
                span=0.38,
                root_chord=0.22,
                tip_chord=0.05,
                sweep=0.86,
                dihedral=0.04,
                thickness=0.025,
                color=back_col,
            )
            streamer.set_pos(side * 0.02, -0.82 * len_s, 0.02)
            streamer.set_p(6)
            streamer.reparent_to(tail_root)
    else:
        tail_span = 0.42 if bird.id == "eagle" else 0.30
        tail_len = 0.78 if bird.id == "eagle" else 0.64
        for side in (-1, 1):
            lobe = make_swept_wing(
                f"tail_lobe_{side}",
                side=side,
                span=tail_span,
                root_chord=tail_len,
                tip_chord=tail_len * 0.42,
                sweep=0.38,
                dihedral=0.03,
                thickness=0.028,
                color=back_col,
            )
            lobe.set_pos(0.0, -0.80 * len_s - 0.18, 0.02)
            lobe.reparent_to(tail_root)

    # 5. Authentic bent digitigrade bird legs (thigh -> backward hock joint -> tarsus -> tapered toes)
    if perched:
        legs_root = root.attach_new_node("bird_legs")
        hip_x = 0.15 * rad_x
        hock_y = -0.14
        hock_z = leg_h * 0.38
        foot_y = 0.05
        for side in (-1, 1):
            hip = (side * hip_x, 0.04, leg_h * 0.76)
            hock = (side * hip_x * 0.92, hock_y, hock_z)
            ankle = (side * hip_x * 0.92, foot_y, 0.03)

            thigh = _make_limb_segment(f"thigh_{side}", hip, hock, 0.068 * rad_x, 0.042, chest_col)
            thigh.reparent_to(legs_root)

            shin = _make_limb_segment(f"tarsus_{side}", hock, ankle, 0.032, 0.024, dark_metal)
            shin.reparent_to(legs_root)

            for toe_ang in (-28, 0, 28):
                rad = math.radians(toe_ang)
                tip = (
                    ankle[0] + math.sin(rad) * 0.16,
                    ankle[1] + math.cos(rad) * 0.17,
                    0.015,
                )
                toe = _make_limb_segment(f"toe_{side}_{toe_ang}", ankle, tip, 0.020, 0.008, dark_metal)
                toe.reparent_to(legs_root)
            rear_tip = (ankle[0], ankle[1] - 0.12, 0.015)
            rear = _make_limb_segment(f"rear_toe_{side}", ankle, rear_tip, 0.020, 0.007, dark_metal)
            rear.reparent_to(legs_root)

    return root


def animate_bird_wing_flap(bird_np: NodePath, t_sec: float, spread: float = 1.0, flap_hz: float = 4.2) -> None:
    """Unfold wings and drive rhythmic flapping animation during launch and flight."""
    if bird_np.is_empty():
        return

    flight_mesh = bird_np.get_python_tag("flight_mesh")
    perched_mesh = bird_np.get_python_tag("perched_mesh")
    if flight_mesh is not None:
        if spread > 0.06:
            if perched_mesh is not None and not perched_mesh.is_empty():
                perched_mesh.hide()
            flight_mesh.show()
            phase = t_sec * flap_hz * math.tau
            # Organic two-joint avian flapping: shoulder sweep/roll + elbow wrist lag
            sh_flap = math.sin(phase) * 34.0 * spread
            sh_sweep = math.cos(phase) * 9.0 * spread
            el_lag = math.sin(phase - 0.85) * 24.0 * spread
            flight_mesh.set_z((0.68 if perched_mesh is not None else 0.0) + math.sin(phase - 0.7) * 0.08 * spread)
            for side, sfx in ((-1, "L"), (1, "R")):
                sh = flight_mesh.find(f"**/wing_pivot_{sfx}")
                if not sh.is_empty():
                    sh.set_r(-side * sh_flap)
                    sh.set_h(side * sh_sweep)
                el = flight_mesh.find(f"**/elbow_pivot_{sfx}")
                if not el.is_empty():
                    el.set_r(-side * el_lag)
        else:
            if perched_mesh is not None and not perched_mesh.is_empty():
                perched_mesh.show()
                flight_mesh.hide()
            else:
                flight_mesh.show()
        return

    folded = bird_np.find("**/folded_wings")
    flight = bird_np.find("**/flight_wings")
    legs = bird_np.find("**/bird_legs")
    body = bird_np.find("**/bird_body")

    if spread > 0.06:
        if not folded.is_empty():
            folded.hide()
        if not flight.is_empty():
            flight.show()
        if not legs.is_empty():
            legs.hide()
        if not body.is_empty():
            # Tuck smoothly into horizontal streamlined posture during airborne launch
            body.set_p(max(0.0, 22.0 * (1.0 - min(1.0, spread * 1.4))))

        phase = t_sec * flap_hz * math.tau
        flap_deg = math.sin(phase) * 34.0 * spread
        sweep_deg = math.cos(phase) * 9.0 * spread
        if not body.is_empty():
            body.set_z(0.68 * (1.0 - min(1.0, spread)) + math.sin(phase - 0.8) * 0.09 * spread)
        for side in (-1, 1):
            piv = bird_np.find(f"**/wing_pivot_{side}")
            if not piv.is_empty():
                piv.set_r(side * flap_deg)
                piv.set_h(side * sweep_deg)
                piv.set_scale(max(0.25, spread), 1.0, 1.0)
    else:
        if not folded.is_empty():
            folded.show()
        if not flight.is_empty():
            flight.hide()
        if not legs.is_empty():
            legs.show()


def build_cockpit_bird_frame(bird: BirdSpec) -> NodePath:
    """Sleek first-person beak & swept wingtips visible in the VR goggle periphery."""
    rig = NodePath("cockpit_rig")
    beak = make_lathe(
        "fp_beak",
        [(0.95, 0.08, -0.58), (1.35, 0.045, -0.60), (1.62, 0.005, -0.62)],
        (0.95, 0.76, 0.20, 1.0),
        segments=10,
    )
    beak.reparent_to(rig)

    for side in (-1, 1):
        wing = make_swept_wing(
            f"fp_wing_{side}",
            side=side,
            span=1.05,
            root_chord=0.38,
            tip_chord=0.14,
            sweep=0.35,
            dihedral=0.06,
            thickness=0.045,
            color=bird.color_rgba,
        )
        wing.set_pos(side * 0.36, 1.08, -0.52)
        wing.reparent_to(rig)

    return rig


# ----------------------------------------------------------------------
# Sleek 3D Passenger Airliner
# ----------------------------------------------------------------------
def build_passenger_plane(size: PlaneSizeSpec) -> NodePath:
    """Build a realistic PA-320L-style passenger airliner (Blender .glb preferred with wake vortices)."""
    root = NodePath(f"plane_{size.id}")
    s = size.scale

    glb_name = "airliner_quad.glb" if size.id in ("wide", "jumbo") else "airliner_twin.glb"
    glb_np = _load_blender_glb(glb_name, as_actor=False)
    if glb_np is not None:
        glb_np.reparent_to(root)
        glb_np.set_scale(s)

        wake = NodePath("wake_vortices")
        ls = LineSegs("wake_rings")
        ls.set_thickness(1.8)
        ls.set_color(0.92, 0.96, 1.0, 0.34)
        for sx in (-13.5 * s, 13.5 * s, -5.2 * s, 5.2 * s):
            for k in range(6):
                wy = -8.0 * s - k * 7.0 * s
                rad = (0.75 + k * 0.45) * s
                for seg in range(13):
                    ang = (seg / 12.0) * math.tau
                    px = sx + math.cos(ang) * rad
                    pz = -0.3 * s + math.sin(ang) * rad
                    if seg == 0:
                        ls.move_to(px, wy, pz)
                    else:
                        ls.draw_to(px, wy, pz)
        wake_np = wake.attach_new_node(ls.create())
        wake_np.set_transparency(TransparencyAttrib.M_alpha)
        wake.reparent_to(root)
        return root

    white = (0.94, 0.96, 0.99, 1.0)
    belly = (0.76, 0.80, 0.86, 1.0)
    navy = (0.10, 0.26, 0.56, 1.0)
    stripe = (0.16, 0.48, 0.86, 1.0)
    wing_col = (0.84, 0.87, 0.92, 1.0)
    nacelle_col = (0.86, 0.89, 0.93, 1.0)
    silver_lip = (0.76, 0.80, 0.86, 1.0)
    dark_core = (0.10, 0.12, 0.16, 1.0)
    glass_col = (0.08, 0.16, 0.26, 1.0)

    # Smooth cylindrical fuselage with realistic uplifted tail cone & sleek nose
    fuse_profile = [
        (-14.2 * s, 0.12 * s, 0.45 * s),
        (-11.0 * s, 1.05 * s, 0.22 * s),
        (-7.0 * s, 1.92 * s, 0.02 * s),
        (7.4 * s, 1.98 * s, 0.0),
        (10.6 * s, 1.68 * s, -0.12 * s),
        (12.6 * s, 1.05 * s, -0.32 * s),
        (14.0 * s, 0.16 * s, -0.48 * s),
    ]
    fuselage = make_lathe("fuselage", fuse_profile, white, segments=22, scale_x=0.95, scale_z=1.06)
    fuselage.reparent_to(root)

    # Curved sweeping airline livery stripe along fuselage
    cheatline = make_lathe(
        "cheatline",
        [(-9.2 * s, 1.68 * s, 0.14 * s), (0.0, 2.01 * s, -0.04 * s), (9.6 * s, 1.88 * s, 0.02 * s)],
        stripe,
        segments=20,
        scale_x=1.0,
        scale_z=0.22,
    )
    cheatline.reparent_to(root)

    # 4-pane dark glass cockpit windshield wrap
    windshield = make_lathe(
        "cockpit_windshield",
        [(10.4 * s, 1.70 * s, 0.58 * s), (11.8 * s, 1.38 * s, 0.46 * s)],
        glass_col,
        segments=18,
        scale_x=1.01,
        scale_z=0.52,
    )
    windshield.reparent_to(root)

    # Row of passenger cabin windows along both left and right sides
    for side in (-1, 1):
        for w_i in range(15):
            wy = (-6.2 + w_i * 1.05) * s
            win = make_box(f"win_{side}_{w_i}", 0.12 * s, 0.44 * s, 0.52 * s, glass_col)
            win.set_pos(side * 1.84 * s, wy, 0.48 * s)
            win.reparent_to(root)

    # Swept airfoil main wings + sculpted blended winglets + turbofan engines w/ radial blades
    for side in (-1, 1):
        wing = make_swept_wing(
            f"main_wing_{side}",
            side=side,
            span=13.4 * s,
            root_chord=6.2 * s,
            tip_chord=1.7 * s,
            sweep=5.4 * s,
            dihedral=1.05 * s,
            thickness=0.68 * s,
            color=wing_col,
        )
        wing.set_pos(side * 1.4 * s, 0.5 * s, -0.45 * s)
        wing.reparent_to(root)

        # Swept blended winglet
        winglet = make_swept_wing(
            f"winglet_{side}",
            side=side,
            span=1.6 * s,
            root_chord=1.55 * s,
            tip_chord=0.65 * s,
            sweep=0.95 * s,
            dihedral=0.0,
            thickness=0.18 * s,
            color=navy,
        )
        winglet.set_pos(side * 14.6 * s, -3.9 * s, 0.62 * s)
        winglet.set_r(-side * 72)
        winglet.reparent_to(root)

        # Wingtip navigation strobe light (Left=Red, Right=Green)
        tip_col = (0.98, 0.20, 0.20, 1.0) if side == -1 else (0.18, 0.96, 0.34, 1.0)
        tip_light = make_box(f"tip_light_{side}", 0.45 * s, 0.65 * s, 0.35 * s, tip_col)
        tip_light.set_pos(side * 14.7 * s, -3.9 * s, 0.60 * s)
        tip_light.reparent_to(root)

        # Inboard & optional outboard turbofan engines with polished silver lip + dark fan blades
        eng_positions = [(5.2 * s, 0.6 * s, -1.45 * s, 1.0)]
        if size.id in ("wide", "jumbo"):
            eng_positions.append((9.6 * s, -1.3 * s, -1.15 * s, 0.86))

        for idx_e, (ex, ey, ez, es) in enumerate(eng_positions):
            er = 0.96 * s * es
            # Engine mounting pylon
            pylon = make_box(f"pylon_{side}_{idx_e}", 0.38 * s * es, 2.6 * s * es, 1.1 * s * es, belly)
            pylon.set_pos(side * ex, ey - 0.1 * s * es, ez + 0.85 * s * es)
            pylon.reparent_to(root)

            nacelle = make_lathe(
                f"eng_{side}_{idx_e}",
                [(-1.95 * s * es, er * 0.68, 0.0), (0.0, er, 0.0), (1.75 * s * es, er * 0.96, 0.0)],
                nacelle_col,
                segments=16,
            )
            nacelle.set_pos(side * ex, ey, ez)
            nacelle.reparent_to(root)

            # Metallic silver intake lip + dark fan core
            lip = make_lathe(
                f"lip_{side}_{idx_e}",
                [(1.70 * s * es, er * 0.98, 0.0), (1.92 * s * es, er * 0.86, 0.0)],
                silver_lip,
                segments=16,
            )
            lip.set_pos(side * ex, ey, ez)
            lip.reparent_to(root)

            fan_face = make_lathe(
                f"fan_{side}_{idx_e}",
                [(1.40 * s * es, er * 0.82, 0.0), (1.50 * s * es, 0.05 * s, 0.0)],
                dark_core,
                segments=16,
            )
            fan_face.set_pos(side * ex, ey, ez)
            fan_face.reparent_to(root)

            # Radial turbine fan blades + central spinner cone
            blade_ls = LineSegs(f"blades_{side}_{idx_e}")
            blade_ls.set_thickness(1.6)
            blade_ls.set_color(0.72, 0.76, 0.82, 0.90)
            for b_i in range(12):
                ang = (b_i / 12.0) * math.tau
                blade_ls.move_to(0.0, 1.56 * s * es, 0.0)
                blade_ls.draw_to(math.cos(ang) * er * 0.80, 1.56 * s * es, math.sin(ang) * er * 0.80)
            bnp = root.attach_new_node(blade_ls.create())
            bnp.set_pos(side * ex, ey, ez)

            spinner = make_lathe(
                f"spinner_{side}_{idx_e}",
                [(1.52 * s * es, er * 0.26, 0.0), (2.08 * s * es, 0.02 * s, 0.0)],
                white,
                segments=12,
            )
            spinner.set_pos(side * ex, ey, ez)
            spinner.reparent_to(root)

        # Horizontal tail stabilizer
        h_stab = make_swept_wing(
            f"h_stab_{side}",
            side=side,
            span=4.6 * s,
            root_chord=2.8 * s,
            tip_chord=1.1 * s,
            sweep=1.8 * s,
            dihedral=0.25 * s,
            thickness=0.28 * s,
            color=belly,
        )
        h_stab.set_pos(side * 0.4 * s, -11.4 * s, 0.55 * s)
        h_stab.reparent_to(root)

    # Sculpted swept vertical tail fin in deep navy with white wing emblem
    v_tail = make_swept_wing(
        "v_tail",
        side=1,
        span=5.6 * s,
        root_chord=4.6 * s,
        tip_chord=1.8 * s,
        sweep=2.8 * s,
        dihedral=0.0,
        thickness=0.34 * s,
        color=navy,
    )
    v_tail.set_pos(0, -11.4 * s, 1.0 * s)
    v_tail.set_r(-90)
    v_tail.reparent_to(root)

    # Wake turbulence vortex rings trailing behind wings/engines
    wake = NodePath("wake_vortices")
    ls = LineSegs("wake_rings")
    ls.set_thickness(1.8)
    ls.set_color(0.75, 0.90, 1.0, 0.48)
    for ring_i in range(4):
        wy = -16.0 * s - ring_i * 10.5 * s
        rad = (2.8 + ring_i * 1.45) * s
        for side in (-1, 1):
            cx = side * 6.2 * s
            for seg in range(17):
                ang = (seg / 16.0) * math.tau
                px = cx + math.cos(ang) * rad
                pz = math.sin(ang) * rad
                if seg == 0:
                    ls.move_to(px, wy, pz)
                else:
                    ls.draw_to(px, wy, pz)
    wake_np = wake.attach_new_node(ls.create())
    wake_np.set_transparency(TransparencyAttrib.M_alpha)
    wake.reparent_to(root)

    return root


# ----------------------------------------------------------------------
# Start Room / Hangar Bay (Circular Launch Tunnel, Drone Bays & Console)
# ----------------------------------------------------------------------
def _make_ring_arch(name: str, radius: float, thickness: float, depth: float, color, segments: int = 28) -> NodePath:
    """Create an illuminated circular tunnel arch ring around the Y axis."""
    return make_lathe(
        name,
        [(-depth * 0.5, radius, 0.0), (depth * 0.5, radius - thickness * 0.1, 0.0)],
        color,
        segments=segments,
    )


_HANGAR_SKY_TEX: Texture | None = None


def _get_hangar_sky_backdrop_texture() -> Texture:
    """Generate a smooth atmospheric twilight sky & soft cumulus cloud texture outside the launch tunnel."""
    global _HANGAR_SKY_TEX
    if _HANGAR_SKY_TEX is not None:
        return _HANGAR_SKY_TEX

    w, h = 512, 256
    img = PNMImage(w, h, 3)
    # Soft cumulus puffs (cx, cy, rx, ry, brightness)
    puffs = [
        (0.24, 0.56, 0.14, 0.08, 0.75),
        (0.32, 0.52, 0.11, 0.07, 0.88),
        (0.42, 0.58, 0.16, 0.09, 0.80),
        (0.54, 0.54, 0.14, 0.08, 0.96),
        (0.62, 0.50, 0.12, 0.07, 0.92),
        (0.74, 0.56, 0.16, 0.09, 0.78),
        (0.48, 0.65, 0.28, 0.10, 0.65),
        (0.68, 0.66, 0.24, 0.11, 0.60),
    ]
    for py in range(h):
        v = 1.0 - (py / (h - 1))  # 0=bottom, 1=top
        # Deep cobalt zenith -> atmospheric steel-blue mid -> crisp bright horizon mist
        r_sky = 0.05 + 0.34 * ((1.0 - v) ** 1.8)
        g_sky = 0.14 + 0.44 * ((1.0 - v) ** 1.5)
        b_sky = 0.32 + 0.50 * ((1.0 - v) ** 1.2)
        for px in range(w):
            u = px / (w - 1)
            # Subtle warm-white sunlit glow near center-right horizon
            sd = math.hypot((u - 0.58) * 1.4, (v - 0.46) * 2.1)
            sun_g = math.exp(-sd * sd * 6.5) * 0.48

            cloud = 0.0
            for cx, cy, rx, ry, br in puffs:
                dx = (u - cx) / rx
                dy = (v - cy) / ry
                d2 = dx * dx + dy * dy
                if d2 < 2.5:
                    cloud = max(cloud, math.exp(-d2 * 1.65) * br)
            # Gentle multi-frequency wisp modulation
            wisp = 0.5 + 0.5 * math.sin(u * 19.0 + math.cos(v * 14.0)) * math.cos(v * 23.0)
            c_mix = min(0.92, cloud * (0.78 + 0.28 * wisp))

            # Cloud tint: cool blue shadow underneath, warm silver-white lit tops
            c_r = 0.76 + 0.22 * v + sun_g * 0.45
            c_g = 0.84 + 0.14 * v + sun_g * 0.35
            c_b = 0.93 + 0.06 * v + sun_g * 0.18

            rr = min(1.0, r_sky * (1.0 - c_mix) + c_r * c_mix + sun_g * 0.35)
            gg = min(1.0, g_sky * (1.0 - c_mix) + c_g * c_mix + sun_g * 0.30)
            bb = min(1.0, b_sky * (1.0 - c_mix) + c_b * c_mix + sun_g * 0.18)
            img.set_xel(px, py, rr, gg, bb)

    tex = Texture("hangar_sky_backdrop")
    tex.load(img)
    tex.set_minfilter(SamplerState.FT_linear)
    tex.set_magfilter(SamplerState.FT_linear)
    tex.set_wrap_u(Texture.WM_clamp)
    tex.set_wrap_v(Texture.WM_clamp)
    _HANGAR_SKY_TEX = tex
    return tex


def build_control_room(bird: BirdSpec, bomb_count: int) -> tuple[NodePath, NodePath, NodePath]:
    """Build the sci-fi Start Room / Hangar Bay (Blender .glb hangar + sky airliner + perched bird)."""
    room = NodePath("control_room")

    hangar_glb = _load_blender_glb("hangar.glb", as_actor=False)
    if hangar_glb is not None:
        hangar_glb.reparent_to(room)

        head_np = room.attach_new_node("operator_head")
        head_np.set_pos(0.25, 3.15, 1.12)
        head_np.set_h(-10)

        # Soft painted atmospheric sky & sunlit cumulus cloud backdrop outside launch tunnel (no blocky cloud meshes!)
        sky_tex = _get_hangar_sky_backdrop_texture()
        cm_sky = CardMaker("hangar_sky_backdrop")
        cm_sky.set_frame(-34.0, 34.0, -8.0, 26.0)
        sky_card = room.attach_new_node(cm_sky.generate())
        sky_card.set_pos(0.8, 46.0, 3.0)
        sky_card.set_texture(sky_tex)
        sky_card.set_light_off(1)
        sky_card.set_shader_off(1)

        sky_plane = build_passenger_plane(
            PlaneSizeSpec(
                id="sky_bg",
                name_jp="",
                scale=0.18,
                min_passengers=100,
                max_passengers=100,
                crash_threshold=100,
                turbulence_strength=1.0,
                score_multiplier=1.0,
                speed=20.0,
            )
        )
        sky_plane.reparent_to(room)
        sky_plane.set_pos(1.6, 36.0, 3.6)
        sky_plane.set_hpr(-54, 14, -18)

        room_bird_np = build_mechanical_bird(bird, bomb_count, perched=True)
        room_bird_np.reparent_to(room)
        room_bird_np.set_pos(0.8, 6.2, 1.21)
        room_bird_np.set_h(102)
        room_bird_np.set_scale(1.12)

        # Populate left illuminated Drone Display Bays with the 3 mechanical birds (matching reference Hangar)
        for bay_idx, bay_y in enumerate((4.6, 7.6, 10.6)):
            bay_bird = build_mechanical_bird(BIRD_SPECS[bay_idx], 0, perched=True)
            bay_bird.reparent_to(room)
            bay_bird.set_pos(-6.75, bay_y, 0.74)
            bay_bird.set_h(265)
            bay_bird.set_scale(0.92)

        # Crisp cyan hologram & telemetry grid lines on the 3 curved desk monitors
        for mx, mh in ((-1.36, 22), (-0.20, 0), (0.96, -22)):
            m_ls = LineSegs(f"desk_mon_gfx_{mx}")
            m_ls.set_thickness(1.4)
            m_ls.set_color(0.32, 0.94, 1.0, 0.90)
            for gz in (-0.16, 0.0, 0.16):
                m_ls.move_to(-0.40, -0.032, gz)
                m_ls.draw_to(0.40, -0.032, gz)
            for gx in (-0.25, 0.0, 0.25):
                m_ls.move_to(gx, -0.032, -0.20)
                m_ls.draw_to(gx, -0.032, 0.20)
            # Small radar ring on each monitor
            for seg in range(17):
                a = (seg / 16.0) * math.tau
                px = math.cos(a) * 0.14
                pz = math.sin(a) * 0.14
                if seg == 0:
                    m_ls.move_to(px, -0.034, pz)
                else:
                    m_ls.draw_to(px, -0.034, pz)
            mnp = room.attach_new_node(m_ls.create())
            mnp.set_pos(mx, 3.55, 1.22)
            mnp.set_h(mh)

        return room, head_np, room_bird_np

    floor_col = (0.09, 0.12, 0.16, 1.0)
    wall_col = (0.12, 0.15, 0.20, 1.0)
    trim_col = (0.22, 0.27, 0.34, 1.0)
    desk_col = (0.10, 0.12, 0.16, 1.0)
    cyan_glow = (0.26, 0.90, 1.0, 1.0)
    amber_glow = (0.98, 0.68, 0.24, 1.0)

    # Hangar Deck Floor & Structural Ceiling
    floor = make_box("room_floor", 18.0, 24.0, 0.2, floor_col)
    floor.set_pos(0, 8.0, -0.1)
    floor.reparent_to(room)

    ls = LineSegs("floor_grid")
    ls.set_color(0.20, 0.42, 0.56, 0.42)
    for gx in range(-8, 9, 2):
        ls.move_to(gx, -2.0, 0.02)
        ls.draw_to(gx, 18.0, 0.02)
    for gy in range(-2, 19, 2):
        ls.move_to(-8.0, gy, 0.02)
        ls.draw_to(8.0, gy, 0.02)
    room.attach_new_node(ls.create()).set_transparency(TransparencyAttrib.M_alpha)

    ceiling = make_box("room_ceiling", 18.0, 18.0, 0.25, wall_col)
    ceiling.set_pos(0, 6.0, 6.4)
    ceiling.reparent_to(room)

    for side in (-1, 1):
        side_wall = make_box(f"wall_{side}", 0.3, 24.0, 6.6, wall_col)
        side_wall.set_pos(side * 8.8, 8.0, 3.2)
        side_wall.reparent_to(room)
        # Industrial wall ribs & warm amber deck trim
        for ry in range(0, 17, 4):
            rib = make_box(f"rib_{side}_{ry}", 0.45, 0.45, 6.2, trim_col)
            rib.set_pos(side * 8.5, ry, 3.1)
            rib.reparent_to(room)
        edge_light = make_box(f"amber_{side}", 0.12, 16.0, 0.08, amber_glow)
        edge_light.set_pos(side * 8.4, 7.0, 0.06)
        edge_light.reparent_to(room)

    # Overhead ceiling light panels
    for ly in (1.5, 4.5, 7.5):
        for lx in (-3.2, 3.2):
            bar = make_box(f"ceil_lt_{lx}_{ly}", 2.2, 0.35, 0.08, (0.82, 0.96, 1.0, 1.0))
            bar.set_pos(lx, ly, 6.22)
            bar.reparent_to(room)

    # Circular Illuminated Launch Tunnel ahead (y = 10.5 .. 18.5) looking out to sky!
    tunnel_cx, tunnel_cz = 0.8, 2.7
    for idx_r, ty in enumerate((10.5, 12.3, 14.1, 15.9, 17.7)):
        rad = 3.85 - idx_r * 0.08
        # Outer dark structural tunnel frame ring (LineSegs ring + glowing inner cyan LEDs)
        t_ls = LineSegs(f"tunnel_ring_{idx_r}")
        t_ls.set_thickness(4.0)
        t_ls.set_color(0.16, 0.20, 0.26, 1.0)
        l_ls = LineSegs(f"tunnel_led_{idx_r}")
        l_ls.set_thickness(2.4)
        l_ls.set_color(0.45, 0.95, 1.0, 0.96)
        for seg in range(37):
            a = (seg / 36.0) * math.tau
            px = tunnel_cx + math.cos(a) * rad
            pz = tunnel_cz + math.sin(a) * rad
            lx = tunnel_cx + math.cos(a) * (rad - 0.14)
            lz = tunnel_cz + math.sin(a) * (rad - 0.14)
            if seg == 0:
                t_ls.move_to(px, ty, pz)
                l_ls.move_to(lx, ty, lz)
            else:
                t_ls.draw_to(px, ty, pz)
                l_ls.draw_to(lx, ty, lz)
        room.attach_new_node(t_ls.create())
        room.attach_new_node(l_ls.create())

    # Long illuminated catapult runway stretching from turntable straight out through tunnel
    runway = make_box("catapult_runway", 1.8, 13.5, 0.18, trim_col)
    runway.set_pos(0.8, 12.2, 0.92)
    runway.reparent_to(room)
    for side in (-1, 1):
        rail_led = make_box(f"runway_led_{side}", 0.08, 13.5, 0.06, cyan_glow)
        rail_led.set_pos(0.8 + side * 0.72, 12.2, 1.03)
        rail_led.reparent_to(room)

    # Left Wall: 3 Illuminated Drone Display Alcoves ("HANGAR A") showcasing all 3 birds!
    for b_idx, b_spec in enumerate(BIRD_SPECS):
        ay = 4.2 + b_idx * 2.4
        alcove = make_box(f"alcove_{b_idx}", 1.3, 1.9, 2.6, (0.08, 0.12, 0.18, 1.0))
        alcove.set_pos(-7.8, ay, 1.4)
        alcove.reparent_to(room)
        alc_led = make_box(f"alc_led_{b_idx}", 1.2, 1.7, 0.12, cyan_glow)
        alc_led.set_pos(-7.6, ay, 0.55)
        alc_led.reparent_to(room)
        mini = build_mechanical_bird(b_spec, 0, perched=True)
        mini.reparent_to(room)
        mini.set_pos(-7.5, ay, 0.62)
        mini.set_h(-68)
        mini.set_scale(0.68)

    # Left-upper translucent hologram display screen ("BS-01")
    holo = make_box("holo_screen", 0.08, 3.2, 1.9, (0.08, 0.36, 0.58, 0.62))
    holo.set_pos(-5.6, 8.2, 3.6)
    holo.set_h(-26)
    holo.set_transparency(TransparencyAttrib.M_alpha)
    holo.reparent_to(room)

    # Right Wall: Hanging Deep-Navy "BIRD STRIKER" Banner with White Bird Emblem
    banner = make_box("right_banner", 0.10, 2.2, 3.8, (0.08, 0.16, 0.32, 1.0))
    banner.set_pos(6.8, 9.2, 3.6)
    banner.set_h(16)
    banner.reparent_to(room)
    b_ls = LineSegs("banner_emblem")
    b_ls.set_thickness(2.4)
    b_ls.set_color(0.92, 0.96, 1.0, 0.95)
    b_ls.move_to(-0.08, -0.75, 0.35)
    b_ls.draw_to(-0.08, 0.0, -0.15)
    b_ls.draw_to(-0.08, 0.75, 0.35)
    b_ls.move_to(-0.08, -0.45, 0.05)
    b_ls.draw_to(-0.08, 0.0, 0.45)
    b_ls.draw_to(-0.08, 0.45, 0.05)
    banner.attach_new_node(b_ls.create())

    # Foreground Operator Command Station (circular glowing floor ring + chair + 3 monitors + VR goggles)
    chair_ring = make_lathe(
        "chair_floor_ring",
        [(0.02, 1.45, 0.0), (0.05, 1.38, 0.0)],
        cyan_glow,
        segments=28,
    )
    chair_ring.set_pos(-0.3, 2.2, 0.02)
    chair_ring.set_p(90)
    chair_ring.reparent_to(room)

    chair_base = make_box("op_chair_seat", 0.75, 0.70, 0.14, desk_col)
    chair_base.set_pos(-0.3, 2.1, 0.62)
    chair_base.reparent_to(room)
    chair_back = make_box("op_chair_back", 0.70, 0.16, 1.05, (0.14, 0.17, 0.22, 1.0))
    chair_back.set_pos(-0.3, 1.80, 1.15)
    chair_back.reparent_to(room)

    desk = make_box("command_desk", 3.4, 1.0, 0.14, desk_col)
    desk.set_pos(-0.2, 3.25, 0.92)
    desk.reparent_to(room)

    # 3 Curved Telemetry Monitors on Command Desk
    for mx, mh in ((-1.35, 22), (-0.20, 0), (0.95, -22)):
        mon = make_box("monitor", 1.02, 0.06, 0.62, (0.04, 0.18, 0.32, 1.0))
        mon.set_pos(mx, 3.55, 1.36)
        mon.set_h(mh)
        mon.reparent_to(room)
        mon_trim = make_box("mon_trim", 1.06, 0.04, 0.66, cyan_glow)
        mon_trim.set_pos(mx, 3.56, 1.36)
        mon_trim.set_h(mh)
        mon_trim.reparent_to(room)
        m_ls = LineSegs("mon_grid")
        m_ls.set_color(0.35, 0.96, 1.0, 0.92)
        for gz in (-0.18, 0.0, 0.18):
            m_ls.move_to(-0.42, -0.04, gz)
            m_ls.draw_to(0.42, -0.04, gz)
        for gx in (-0.26, 0.0, 0.26):
            m_ls.move_to(gx, -0.04, -0.22)
            m_ls.draw_to(gx, -0.04, 0.22)
        mon.attach_new_node(m_ls.create())

    # VR Goggle Headset resting cleanly on center-right of command desk
    head_np = room.attach_new_node("operator_head")
    head_np.set_pos(0.25, 3.15, 1.12)
    head_np.set_h(-10)
    vr_strap = make_box("vr_strap", 0.30, 0.26, 0.05, (0.10, 0.12, 0.16, 1.0))
    vr_strap.set_pos(0, 0.0, 0.02)
    vr_strap.reparent_to(head_np)
    vr_visor = make_box("vr_visor", 0.32, 0.16, 0.14, (0.12, 0.15, 0.20, 1.0))
    vr_visor.set_pos(0, 0.10, 0.02)
    vr_visor.reparent_to(head_np)
    vr_lens = make_box("vr_lens_glow", 0.28, 0.04, 0.06, cyan_glow)
    vr_lens.set_pos(0, 0.18, 0.02)
    vr_lens.reparent_to(head_np)

    # Distant clouds & passenger airliner visible through the circular launch tunnel!
    for cx, cy, cz in ((-4.5, 40, 5.0), (3.5, 44, 5.8), (11, 38, 4.2)):
        puff = make_lathe(
            "room_sky_cloud",
            [(-3.4, 0.04, 0.0), (-2.2, 1.4, 0.0), (0.0, 2.2, 0.0), (2.2, 1.4, 0.0), (3.4, 0.04, 0.0)],
            (0.95, 0.97, 1.0, 0.92),
            segments=12,
            scale_x=1.5,
            scale_z=0.55,
        )
        puff.set_pos(cx, cy, cz)
        puff.reparent_to(room)

    sky_plane = build_passenger_plane(
        PlaneSizeSpec(
            id="sky_bg",
            name_jp="",
            scale=0.18,
            min_passengers=100,
            max_passengers=100,
            crash_threshold=100,
            turbulence_strength=1.0,
            score_multiplier=1.0,
            speed=20.0,
        )
    )
    sky_plane.reparent_to(room)
    sky_plane.set_pos(1.6, 36.0, 3.6)
    sky_plane.set_hpr(-54, 14, -18)

    # Glowing Circular Cyber-Turntable Pedestal + Perched Mechanical Bird in Center of Hangar
    ped_root = room.attach_new_node("turntable_pedestal")
    ped_root.set_pos(0.8, 6.2, 1.05)
    disc_base = make_lathe(
        "turntable_base",
        [(-0.24, 1.65, 0.0), (0.0, 1.56, 0.0), (0.14, 1.38, 0.0), (0.16, 0.02, 0.0)],
        (0.14, 0.17, 0.22, 1.0),
        segments=32,
    )
    disc_base.set_p(90)
    disc_base.reparent_to(ped_root)

    glow_ring = make_lathe(
        "turntable_glow",
        [(0.06, 1.46, 0.0), (0.12, 1.44, 0.0)],
        cyan_glow,
        segments=32,
    )
    glow_ring.set_p(90)
    glow_ring.reparent_to(ped_root)

    room_bird_np = build_mechanical_bird(bird, bomb_count, perched=True)
    room_bird_np.reparent_to(room)
    room_bird_np.set_pos(0.8, 6.2, 1.21)
    room_bird_np.set_h(132)
    room_bird_np.set_scale(1.12)

    return room, head_np, room_bird_np


# ----------------------------------------------------------------------
# GTA-Style Readable Map & 3D Cloud Layers
# ----------------------------------------------------------------------
def _add_road_grid(root: NodePath, extent: float, spacing: float, road_w: float, asphalt_col, line_col):
    """Build crisp asphalt road corridors with white dashed lane dividers."""
    for pos in range(int(-extent + spacing), int(extent), int(spacing)):
        # East-West & North-South roads
        ns = make_box("road_ns", road_w, extent * 2.0, 0.35, asphalt_col)
        ns.set_pos(pos, 0, 0.18)
        ns.reparent_to(root)

        ew = make_box("road_ew", extent * 2.0, road_w, 0.35, asphalt_col)
        ew.set_pos(0, pos, 0.18)
        ew.reparent_to(root)

    # Dashed center lane markings (using LineSegs for ultra-crisp rendering from altitude)
    ls = LineSegs("road_markings")
    ls.set_thickness(2.0)
    ls.set_color(*line_col)
    for pos in range(int(-extent + spacing), int(extent), int(spacing)):
        for seg in range(int(-extent), int(extent), 36):
            ls.move_to(pos, seg, 0.45)
            ls.draw_to(pos, seg + 18, 0.45)
            ls.move_to(seg, pos, 0.45)
            ls.draw_to(seg + 18, pos, 0.45)
    root.attach_new_node(ls.create())


def _make_height_terrain(
    name: str,
    size: float,
    divisions: int,
    height_fn,
    color_fn,
) -> NodePath:
    """Build a vertex-colored continuous 3D heightmap mesh for readable mountain/valley topography."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    step = size / divisions
    half = size * 0.5
    heights = [[0.0] * (divisions + 1) for _ in range(divisions + 1)]
    for iy in range(divisions + 1):
        y = -half + iy * step
        for ix in range(divisions + 1):
            x = -half + ix * step
            heights[iy][ix] = height_fn(x, y)

    for iy in range(divisions + 1):
        y = -half + iy * step
        for ix in range(divisions + 1):
            x = -half + ix * step
            h = heights[iy][ix]
            hl = heights[iy][max(0, ix - 1)]
            hr = heights[iy][min(divisions, ix + 1)]
            hd = heights[max(0, iy - 1)][ix]
            hu = heights[min(divisions, iy + 1)][ix]
            n = Vec3(hl - hr, hd - hu, step * 2.0)
            n.normalize()
            c = color_fn(x, y, h)
            vertex.add_data3(x, y, h)
            normal.add_data3(n.get_x(), n.get_y(), n.get_z())
            col.add_data4(*c)

    tris = GeomTriangles(Geom.UH_static)
    stride = divisions + 1
    for iy in range(divisions):
        for ix in range(divisions):
            a = iy * stride + ix
            b = a + 1
            c = (iy + 1) * stride + (ix + 1)
            d = (iy + 1) * stride + ix
            tris.add_vertices(a, b, c)
            tris.add_vertices(a, c, d)

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


def build_terrain_patch(terrain_id: TerrainId, ground_color: tuple[float, float, float, float], seed: int) -> NodePath:
    """Build a crisp, GTA-readable 3D map with roads, districts, landmarks, and topography."""
    root = NodePath(f"terrain_{terrain_id}")
    rng = random.Random(seed)
    extent = 1100.0

    # Base ground plane
    cm = CardMaker("ground_card")
    cm.set_frame(-extent, extent, -extent, extent)
    ground = root.attach_new_node(cm.generate())
    ground.set_p(-90)
    ground.set_z(0)
    ground.set_color(*ground_color)

    if terrain_id == "CITY":
        # Concrete blocks, crisp street grid, central green park, river channel, skyscrapers w/ rooftops
        _add_road_grid(
            root,
            extent=900.0,
            spacing=180.0,
            road_w=26.0,
            asphalt_col=(0.15, 0.16, 0.19, 1.0),
            line_col=(0.95, 0.88, 0.45, 0.85),
        )
        # River channel cutting across city with bridges
        river = make_box("city_river", extent * 2.0, 95.0, 0.6, (0.10, 0.34, 0.56, 1.0))
        river.set_pos(0, 90.0, 0.35)
        river.reparent_to(root)

        # Green city park block
        park = make_box("central_park", 135.0, 135.0, 0.5, (0.20, 0.55, 0.24, 1.0))
        park.set_pos(-90.0, -90.0, 0.3)
        park.reparent_to(root)

        # Skyscrapers neatly organized inside city blocks!
        for bx_c in range(-720, 721, 180):
            for by_c in range(-720, 721, 180):
                cx = bx_c + 90.0
                cy = by_c + 90.0
                if abs(cy - 90.0) < 55.0 or (abs(cx + 90.0) < 60.0 and abs(cy + 90.0) < 60.0):
                    continue
                for sub_x in (-34.0, 34.0):
                    for sub_y in (-34.0, 34.0):
                        if rng.random() < 0.18:
                            continue
                        w = rng.uniform(34.0, 52.0)
                        d = rng.uniform(34.0, 52.0)
                        h = rng.uniform(28.0, 128.0) if (abs(cx) < 350 and abs(cy) < 350) else rng.uniform(18.0, 62.0)
                        tone = rng.uniform(0.38, 0.64)
                        bldg_col = (tone * 0.92, tone * 0.98, tone * 1.12, 1.0)
                        bldg = make_box("skyscraper", w, d, h, bldg_col)
                        bldg.set_pos(cx + sub_x, cy + sub_y, h * 0.5)
                        bldg.reparent_to(root)
                        # Rooftop parapet / helipad trim for high-altitude readability
                        roof = make_box("roof_trim", w * 0.82, d * 0.82, 2.2, (0.72, 0.76, 0.82, 1.0))
                        roof.set_pos(cx + sub_x, cy + sub_y, h + 1.1)
                        roof.reparent_to(root)

    elif terrain_id == "MOUNTAIN":
        # Continuous heightmap mountain ranges + winding valley highway
        def mtn_h(x: float, y: float) -> float:
            r1 = math.sin(x * 0.0065) * math.cos(y * 0.0055) * 95.0
            r2 = math.sin((x + y) * 0.011) * 42.0
            valley = min(1.0, abs(x - math.sin(y * 0.004) * 140.0) / 95.0)
            return max(0.0, (90.0 + r1 + r2) * valley)

        def mtn_col(_x: float, _y: float, h: float):
            if h > 135.0:
                return (0.90, 0.93, 0.98, 1.0)
            if h > 72.0:
                return (0.44, 0.40, 0.36, 1.0)
            return (0.22, 0.45, 0.22, 1.0)

        mtn_mesh = _make_height_terrain("mtn_grid", size=2000.0, divisions=44, height_fn=mtn_h, color_fn=mtn_col)
        mtn_mesh.reparent_to(root)

        # Winding valley highway
        for sy in range(-850, 860, 40):
            hx = math.sin(sy * 0.004) * 140.0
            seg = make_box("valley_road", 22.0, 44.0, 1.2, (0.18, 0.19, 0.22, 1.0))
            seg.set_pos(hx, sy, 0.8)
            seg.reparent_to(root)

    elif terrain_id == "OCEAN":
        # Coastal beach strip, turquoise shallows, deep ocean, cargo vessels & island
        sand = make_box("beach_strip", 260.0, extent * 2.0, 1.8, (0.78, 0.72, 0.54, 1.0))
        sand.set_pos(-720.0, 0.0, 0.9)
        sand.reparent_to(root)

        shallows = make_box("shallows", 220.0, extent * 2.0, 0.6, (0.14, 0.54, 0.68, 1.0))
        shallows.set_pos(-490.0, 0.0, 0.35)
        shallows.reparent_to(root)

        # Coastal highway along the beach
        coast_road = make_box("coast_road", 24.0, extent * 2.0, 2.2, (0.18, 0.19, 0.22, 1.0))
        coast_road.set_pos(-660.0, 0.0, 1.2)
        coast_road.reparent_to(root)

        # Cargo ships + wakes out at sea
        for _ in range(10):
            sx = rng.uniform(-250.0, 750.0)
            sy = rng.uniform(-750.0, 750.0)
            hull = make_box("ship_hull", 16.0, 68.0, 9.0, (0.58, 0.20, 0.18, 1.0))
            hull.set_pos(sx, sy, 4.5)
            hull.reparent_to(root)
            cargo = make_box("ship_cargo", 12.0, 38.0, 7.0, (0.24, 0.55, 0.78, 1.0))
            cargo.set_pos(sx, sy + 4.0, 11.5)
            cargo.reparent_to(root)
            wake = make_box("ship_wake", 14.0, 95.0, 0.8, (0.76, 0.88, 0.96, 1.0))
            wake.set_pos(sx, sy - 75.0, 0.5)
            wake.reparent_to(root)

    else:  # PLAINS
        _add_road_grid(
            root,
            extent=900.0,
            spacing=300.0,
            road_w=20.0,
            asphalt_col=(0.20, 0.21, 0.24, 1.0),
            line_col=(0.95, 0.90, 0.55, 0.85),
        )
        # Patchwork crop fields + small rural town + airstrip landmark
        for fx in range(-750, 751, 150):
            for fy in range(-750, 751, 150):
                if abs(fx) % 300 == 0 or abs(fy) % 300 == 0:
                    continue
                patch_col = rng.choice([
                    (0.24, 0.52, 0.22, 1.0),
                    (0.36, 0.56, 0.24, 1.0),
                    (0.56, 0.54, 0.26, 1.0),
                ])
                field = make_box("farm_field", 118.0, 118.0, 0.6, patch_col)
                field.set_pos(fx, fy, 0.35)
                field.reparent_to(root)

        # Airstrip landmark
        runway = make_box("airstrip", 42.0, 320.0, 0.8, (0.14, 0.15, 0.18, 1.0))
        runway.set_pos(150.0, 150.0, 0.45)
        runway.reparent_to(root)
        for ry in range(20, 290, 36):
            stripe = make_box("rw_stripe", 3.5, 18.0, 1.0, (0.95, 0.95, 0.98, 1.0))
            stripe.set_pos(150.0, ry, 0.55)
            stripe.reparent_to(root)

    return root


def build_cloud_layer(seed: int) -> NodePath:
    """Build crisp 3D cloud clusters at mid-altitude for depth and speed perception."""
    clouds = NodePath("cloud_layer")
    rng = random.Random(seed)
    for _ in range(28):
        cx = rng.uniform(-750, 750)
        cy = rng.uniform(-450, 950)
        cz = rng.uniform(195, 390)
        cluster = clouds.attach_new_node("cloud")
        cluster.set_pos(cx, cy, cz)
        for _ in range(4):
            puff = make_lathe(
                "puff",
                [(-18.0, 4.0, 0.0), (0.0, 18.0, 0.0), (18.0, 4.0, 0.0)],
                (0.95, 0.97, 1.0, 0.86),
                segments=10,
                scale_x=rng.uniform(1.1, 1.8),
                scale_z=0.55,
            )
            puff.set_pos(rng.uniform(-22, 22), rng.uniform(-14, 14), rng.uniform(-4, 5))
            puff.set_transparency(TransparencyAttrib.M_alpha)
            puff.reparent_to(cluster)
    return clouds


_EXPLOSION_TEX_CACHE: dict[str, Texture] = {}


def _get_explosion_textures() -> dict[str, Texture]:
    """Generate and cache smooth Gaussian-feathered fireball, soot smoke, and shockwave textures."""
    if _EXPLOSION_TEX_CACHE:
        return _EXPLOSION_TEX_CACHE

    size = 128
    fire_img = PNMImage(size, size, 4)
    smoke_img = PNMImage(size, size, 4)
    ring_img = PNMImage(size, size, 4)
    half = (size - 1) * 0.5

    for y in range(size):
        ny = (y - half) / half
        for x in range(size):
            nx = (x - half) / half
            r = math.hypot(nx, ny)
            ang = math.atan2(ny, nx)
            # Soft multi-octave cloud edge variation
            turb = (
                0.08 * math.sin(nx * 5.4 + ny * 4.1)
                + 0.05 * math.cos(nx * 9.8 - ny * 7.6)
                + 0.04 * math.sin(ang * 4.0 + r * 5.0)
            )
            rt = max(0.0, r + turb * r)

            # Smooth radial envelope guaranteed to hit 0 cleanly before image border
            border_fade = max(0.0, min(1.0, (0.96 - r) / 0.24))
            gauss = math.exp(-rt * rt * 5.2) * border_fade

            # Fireball: rich glowing core -> vivid orange-red -> dark smoky rim
            core = math.exp(-rt * rt * 10.5)
            fr = min(1.0, 0.72 + 0.28 * core)
            fg = min(1.0, 0.16 + 0.68 * core)
            fb = min(1.0, 0.04 + 0.52 * (core ** 2))
            fire_img.set_xel(x, y, fr, fg, fb)
            fire_img.set_alpha(x, y, min(0.92, gauss * 1.15))

            # Billowing dark charcoal smoke puff with subtle warm scattering
            shade = 0.12 + 0.14 * max(0.0, 0.45 - ny) + 0.08 * math.exp(-rt * rt * 3.5)
            smoke_img.set_xel(x, y, shade * 1.06, shade * 0.98, shade * 0.94)
            smoke_img.set_alpha(x, y, min(0.84, math.exp(-rt * rt * 3.8) * border_fade * 0.95))

            # Expanding thin luminous shockwave ring
            dr = abs(r - 0.72)
            ring_a = math.exp(-(dr * dr) / 0.0045) * border_fade
            ring_img.set_xel(x, y, 1.0, 0.86, 0.64)
            ring_img.set_alpha(x, y, ring_a * 0.72)

    for key, img in (("fire", fire_img), ("smoke", smoke_img), ("ring", ring_img)):
        tex = Texture(f"exp_{key}")
        tex.load(img)
        tex.setMinfilter(SamplerState.FT_linear)
        tex.setMagfilter(SamplerState.FT_linear)
        tex.setWrapU(SamplerState.WM_clamp)
        tex.setWrapV(SamplerState.WM_clamp)
        _EXPLOSION_TEX_CACHE[key] = tex
    return _EXPLOSION_TEX_CACHE


class ExplosionEffect:
    """Realistic multi-layer billboard fireball, shockwave, sparks, and billowing smoke plume."""

    def __init__(self, parent: NodePath, origin_pos: list[float], is_crash: bool, seed: int = 101):
        self.root = parent.attach_new_node("explosion_fx")
        self.is_crash = is_crash
        self.rng = random.Random(seed)
        self.textures = _get_explosion_textures()
        self.particles: list[dict] = []
        self.sparks: list[dict] = []
        self.emit_accum = 0.0
        self.elapsed = 0.0

        self.spark_np = self.root.attach_new_node("sparks_root")
        self._spawn_initial_burst(origin_pos)

    def _make_billboard_card(self, tex_key: str, additive: bool) -> NodePath:
        cm = CardMaker("fx_quad")
        cm.set_frame(-1.0, 1.0, -1.0, 1.0)
        np = self.root.attach_new_node(cm.generate())
        np.set_texture(self.textures[tex_key])
        np.set_transparency(TransparencyAttrib.M_alpha)
        if additive:
            np.set_attrib(ColorBlendAttrib.make(ColorBlendAttrib.M_add))
        np.set_billboard_point_eye()
        np.set_depth_write(False)
        np.set_light_off()
        return np

    def _spawn_particle(
        self,
        tex_key: str,
        pos: list[float],
        vel: list[float],
        start_scale: float,
        end_scale: float,
        life: float,
        color: tuple[float, float, float, float],
        additive: bool,
    ):
        np = self._make_billboard_card(tex_key, additive=additive)
        np.set_light_off(1)
        np.set_shader_off(1)
        np.set_pos(*pos)
        np.set_scale(start_scale)
        np.set_color_scale(*color)
        np.set_r(self.rng.uniform(0, 360))
        self.particles.append({
            "np": np,
            "pos": list(pos),
            "vel": list(vel),
            "s0": start_scale,
            "s1": end_scale,
            "age": 0.0,
            "life": life,
            "color": color,
        })

    def _spawn_initial_burst(self, origin: list[float]):
        # Subtle expanding shockwave ring + brief core flash
        self._spawn_particle(
            "ring",
            origin,
            [0.0, 0.0, 0.0],
            start_scale=2.0,
            end_scale=28.0 if self.is_crash else 16.0,
            life=0.40,
            color=(1.0, 0.88, 0.68, 0.78),
            additive=True,
        )
        self._spawn_particle(
            "fire",
            origin,
            [0.0, 0.0, 0.0],
            start_scale=2.5,
            end_scale=11.0 if self.is_crash else 6.5,
            life=0.28,
            color=(1.0, 0.90, 0.72, 0.90),
            additive=True,
        )

        # Layered alpha-blended orange-crimson fireball puffs (rich dark soot contrast, never flat yellow!)
        n_fire = 12 if self.is_crash else 5
        for _ in range(n_fire):
            vx = self.rng.uniform(-12, 12)
            vy = self.rng.uniform(-12, 12)
            vz = self.rng.uniform(-6, 12)
            self._spawn_particle(
                "fire",
                [origin[0] + self.rng.uniform(-2, 2), origin[1] + self.rng.uniform(-2, 2), origin[2] + self.rng.uniform(-1.5, 1.5)],
                [vx, vy, vz],
                start_scale=self.rng.uniform(2.2, 4.0),
                end_scale=self.rng.uniform(8.5, 14.0) if self.is_crash else self.rng.uniform(5.0, 8.5),
                life=self.rng.uniform(0.55, 1.05),
                color=(1.0, self.rng.uniform(0.75, 0.95), 0.70, 0.90),
                additive=False,
            )

        for _ in range(12):
            self._spawn_particle(
                "smoke",
                [origin[0] + self.rng.uniform(-3, 3), origin[1] + self.rng.uniform(-3, 3), origin[2] + self.rng.uniform(-2, 2)],
                [self.rng.uniform(-7, 7), self.rng.uniform(-7, 7), self.rng.uniform(2, 9)],
                start_scale=3.5,
                end_scale=self.rng.uniform(11.0, 18.0),
                life=self.rng.uniform(1.4, 2.4),
                color=(0.45, 0.44, 0.44, 0.88),
                additive=False,
            )

        # High-velocity glowing sparks & debris streaks
        n_sparks = 24 if self.is_crash else 12
        for _ in range(n_sparks):
            self.sparks.append({
                "pos": list(origin),
                "vel": [self.rng.uniform(-36, 36), self.rng.uniform(-36, 36), self.rng.uniform(-14, 30)],
                "age": 0.0,
                "life": self.rng.uniform(0.65, 1.35),
            })

    def update(self, dt: float, emit_pos: list[float]):
        self.elapsed += dt
        self.emit_accum += dt

        # Continuous trailing smoke & fire plumes behind falling plane
        emit_interval = 0.045 if self.is_crash else 0.075
        while self.emit_accum >= emit_interval:
            self.emit_accum -= emit_interval
            self._spawn_particle(
                "smoke",
                [emit_pos[0] + self.rng.uniform(-2.2, 2.2), emit_pos[1] + self.rng.uniform(-2.2, 2.2), emit_pos[2] + self.rng.uniform(-1.5, 1.5)],
                [self.rng.uniform(-3, 3), self.rng.uniform(-3, 3), self.rng.uniform(3, 8)],
                start_scale=3.2,
                end_scale=self.rng.uniform(10.0, 16.0),
                life=self.rng.uniform(1.2, 2.0),
                color=(0.38, 0.37, 0.38, 0.82),
                additive=False,
            )
            if self.is_crash and self.rng.random() < 0.85:
                self._spawn_particle(
                    "fire",
                    [emit_pos[0] + self.rng.uniform(-2.0, 2.0), emit_pos[1] + self.rng.uniform(-2.0, 2.0), emit_pos[2] + self.rng.uniform(-1.0, 1.5)],
                    [self.rng.uniform(-3, 3), self.rng.uniform(-3, 3), self.rng.uniform(2, 6)],
                    start_scale=3.2,
                    end_scale=8.8,
                    life=0.65,
                    color=(1.0, 0.86, 0.72, 0.94),
                    additive=True,
                )

        alive = []
        for p in self.particles:
            p["age"] += dt
            t = p["age"] / p["life"]
            if t >= 1.0:
                p["np"].removeNode()
                continue
            for axis in range(3):
                p["pos"][axis] += p["vel"][axis] * dt
                p["vel"][axis] *= max(0.0, 1.0 - 1.6 * dt)
            s = p["s0"] + (p["s1"] - p["s0"]) * (1.0 - (1.0 - t) ** 2)
            alpha = p["color"][3] * ((1.0 - t) ** 1.4)
            p["np"].set_pos(*p["pos"])
            p["np"].set_scale(s)
            p["np"].set_color_scale(p["color"][0], p["color"][1], p["color"][2], alpha)
            alive.append(p)
        self.particles = alive

        # Update glowing debris sparks
        self.spark_np.node().removeAllChildren()
        ls = LineSegs("sparks")
        ls.set_thickness(2.2)
        alive_sparks = []
        for sp in self.sparks:
            sp["age"] += dt
            t = sp["age"] / sp["life"]
            if t >= 1.0:
                continue
            sp["vel"][2] -= 22.0 * dt  # gravity on debris
            old = list(sp["pos"])
            for axis in range(3):
                sp["pos"][axis] += sp["vel"][axis] * dt
            a = 1.0 - t
            ls.set_color(1.0, 0.72 * a + 0.15, 0.20 * a, a)
            ls.move_to(*old)
            ls.draw_to(
                sp["pos"][0] + sp["vel"][0] * 0.035,
                sp["pos"][1] + sp["vel"][1] * 0.035,
                sp["pos"][2] + sp["vel"][2] * 0.035,
            )
            alive_sparks.append(sp)
        self.sparks = alive_sparks
        if alive_sparks:
            snp = self.spark_np.attach_new_node(ls.create())
            snp.set_transparency(TransparencyAttrib.M_alpha)
            snp.set_attrib(ColorBlendAttrib.make(ColorBlendAttrib.M_add))

    def destroy(self):
        self.root.removeNode()


def build_goggle_crack_texture(width: int = 512, height: int = 256) -> Texture:
    """Create a procedural shattered-visor / impact glitch overlay texture."""
    img = PNMImage(width, height, 4)
    img.fill(0.0, 0.0, 0.0)
    img.alpha_fill(0.0)

    rng = random.Random(2026)
    cx, cy = width // 2, height // 2
    # Radial shatter cracks from center impact
    for _ in range(18):
        ang = rng.uniform(0, math.tau)
        length = rng.uniform(60, 260)
        steps = 45
        cur_x, cur_y = float(cx), float(cy)
        for s in range(steps):
            ang += rng.uniform(-0.18, 0.18)
            step_len = length / steps
            cur_x += math.cos(ang) * step_len
            cur_y += math.sin(ang) * step_len
            ix, iy = int(cur_x), int(cur_y)
            if 1 <= ix < width - 1 and 1 <= iy < height - 1:
                img.set_xel(ix, iy, 0.95, 0.98, 1.0)
                img.set_alpha(ix, iy, 0.92)
                img.set_xel(ix + 1, iy, 1.0, 0.35, 0.20)
                img.set_alpha(ix + 1, iy, 0.65)

    # Digital static interference bars
    for y in range(0, height, 6):
        if rng.random() < 0.35:
            x0 = rng.randint(0, width - 90)
            w = rng.randint(30, 90)
            for x in range(x0, min(width, x0 + w)):
                img.set_xel(x, y, 0.45, 0.95, 1.0)
                img.set_alpha(x, y, 0.45)

    tex = Texture("goggle_crack_fx")
    tex.load(img)
    return tex


def build_goggle_vignette_texture(width: int = 512, height: int = 256) -> Texture:
    """Create a VR-goggle dual-lens mask texture with smooth dark bezel around edges."""
    img = PNMImage(width, height, 4)
    img.fill(0.0, 0.0, 0.0)
    img.alpha_fill(1.0)

    for y in range(height):
        ny = (y / (height - 1)) * 2.0 - 1.0
        for x in range(width):
            nx = (x / (width - 1)) * 2.0 - 1.0
            d_left = ((nx + 0.32) / 0.65) ** 2 + (ny / 0.85) ** 2
            d_right = ((nx - 0.32) / 0.65) ** 2 + (ny / 0.85) ** 2
            d = min(d_left, d_right)
            if d <= 0.75:
                alpha = 0.0
            elif d >= 1.04:
                alpha = 0.95
            else:
                t = (d - 0.75) / 0.29
                alpha = 0.95 * (t * t * (3.0 - 2.0 * t))
            if alpha > 0.05 and (y % 4 == 0):
                alpha = min(0.97, alpha + 0.03)
            img.set_alpha(x, y, alpha)

    tex = Texture("vr_goggle_mask")
    tex.load(img)
    return tex


def apply_weather_atmosphere(base, weather: WeatherSpec) -> Fog:
    """Update background sky color and exponential fog to match weather."""
    base.set_background_color(*weather.sky_color)
    fog = Fog("weather_fog")
    fog.set_color(weather.sky_color[0], weather.sky_color[1], weather.sky_color[2])
    # Keep fog light enough that GTA-style ground & roads remain clearly readable!
    fog.set_exp_density(weather.fog_density * 0.55)
    base.render.set_fog(fog)
    return fog
