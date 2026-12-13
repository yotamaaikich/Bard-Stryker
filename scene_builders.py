"""glTF model loading, articulation, and procedural fallback meshes."""

from __future__ import annotations

import math
import os
from direct.actor.Actor import Actor
from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    LineSegs,
    NodePath,
    Vec3,
)

try:
    import gltf
except ImportError:  # pragma: no cover - optional fallback
    gltf = None

from game_logic import BirdSpec, PlaneSizeSpec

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


# Sleek 3D Passenger Airliner
# ----------------------------------------------------------------------
def build_passenger_plane(size: PlaneSizeSpec) -> NodePath:
    """Build a realistic PA-320L-style passenger airliner."""
    root = NodePath(f"plane_{size.id}")
    s = size.scale

    glb_name = "airliner_quad.glb" if size.id in ("wide", "jumbo") else "airliner_twin.glb"
    glb_np = _load_blender_glb(glb_name, as_actor=False)
    if glb_np is not None:
        glb_np.reparent_to(root)
        glb_np.set_scale(s)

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

    return root
