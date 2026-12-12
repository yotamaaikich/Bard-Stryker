"""High-detail procedural 3D models, Control Room, and GTA-style maps for Bird Striker."""

from __future__ import annotations

import math
import random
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

from game_logic import BirdSpec, PlaneSizeSpec, TerrainId, WeatherSpec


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
def _bird_palette(bird_id: str) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Return (back_col, chest_col, eye_glow) inspired by realistic mechanical birds."""
    if bird_id == "eagle":
        return (0.18, 0.20, 0.25, 1.0), (0.72, 0.56, 0.28, 1.0), (1.0, 0.72, 0.22, 1.0)
    if bird_id == "swallow":
        return (0.14, 0.42, 0.80, 1.0), (0.93, 0.96, 0.99, 1.0), (0.25, 0.95, 1.0, 1.0)
    # falcon / sparrow default (warm chestnut crown/back + armored white-silver chest + cyan optic eyes)
    return (0.44, 0.29, 0.20, 1.0), (0.90, 0.92, 0.95, 1.0), (0.22, 0.92, 1.0, 1.0)


def build_mechanical_bird(bird: BirdSpec, bomb_count: int, perched: bool = False) -> NodePath:
    """Build a detailed mechanical bird (rounded chest, glowing optic eyes, layered feathers, talons)."""
    root = NodePath(f"bird_{bird.id}")
    back_col, chest_col, eye_glow = _bird_palette(bird.id)
    dark_metal = (0.14, 0.16, 0.20, 1.0)
    beak_col = (0.20, 0.23, 0.28, 1.0)
    led_cyan = (0.24, 0.92, 1.0, 1.0)

    body = root.attach_new_node("bird_body")
    if perched:
        body.set_pos(0.0, 0.0, 0.78)
        body.set_p(22)
    else:
        body.set_pos(0.0, 0.0, 0.0)

    # Plump armored avian chest/torso
    torso_profile = [
        (-0.82, 0.03, 0.02),
        (-0.56, 0.20, 0.01),
        (-0.20, 0.34, 0.00),
        (0.18, 0.37, 0.00),
        (0.50, 0.29, 0.04),
        (0.72, 0.16, 0.08),
    ]
    chest = make_lathe("bird_chest", torso_profile, chest_col, segments=20, scale_x=0.90, scale_z=0.92)
    chest.reparent_to(body)

    # Dorsal back armor shell (cleanly wraps over top of chest with zero z-fighting)
    back_profile = [
        (-0.80, 0.04, 0.10),
        (-0.46, 0.23, 0.13),
        (0.00, 0.33, 0.14),
        (0.36, 0.30, 0.14),
        (0.60, 0.19, 0.15),
    ]
    dorsal = make_lathe("bird_dorsal", back_profile, back_col, segments=18, scale_x=1.03, scale_z=0.66)
    dorsal.reparent_to(body)

    # Rounded avian head with crown cap, cheek plates, glowing dual optic eyes, and conical beak
    head = body.attach_new_node("bird_head")
    head.set_pos(0.0, 0.68, 0.18)
    if perched:
        head.set_p(-20)

    skull_profile = [
        (-0.21 * math.cos(a), 0.21 * math.sin(a), 0.0)
        for a in [i * math.pi / 8.0 for i in range(9)]
    ]
    skull = make_lathe("bird_skull", skull_profile, chest_col, segments=18, scale_x=0.94, scale_z=0.92)
    skull.set_p(90)
    skull.reparent_to(head)

    crown = make_lathe(
        "bird_crown",
        [(-0.21, 0.05, 0.10), (0.0, 0.215, 0.10), (0.20, 0.06, 0.08)],
        back_col,
        segments=16,
        scale_x=1.04,
        scale_z=0.66,
    )
    crown.reparent_to(head)

    # Dark eye-mask + dual glowing circular camera eyes
    for side in (-1, 1):
        socket = make_lathe(
            f"eye_socket_{side}",
            [(-0.04, 0.055, 0.0), (0.03, 0.055, 0.0)],
            dark_metal,
            segments=14,
        )
        socket.set_pos(side * 0.165, 0.08, 0.04)
        socket.set_h(side * -52)
        socket.reparent_to(head)

        iris = make_lathe(
            f"eye_iris_{side}",
            [(0.02, 0.038, 0.0), (0.042, 0.028, 0.0)],
            eye_glow,
            segments=14,
        )
        iris.set_pos(side * 0.165, 0.08, 0.04)
        iris.set_h(side * -52)
        iris.reparent_to(head)

    # Sculpted sharp conical beak
    beak_profile = [
        (0.16, 0.095, -0.01),
        (0.30, 0.055, -0.025),
        (0.45, 0.006, -0.045),
    ]
    beak = make_lathe("bird_beak", beak_profile, beak_col, segments=12, scale_x=0.88, scale_z=0.78)
    beak.reparent_to(head)

    # Wings: tucked layered feathers when perched vs spread soaring wings in flight
    for side in (-1, 1):
        # Glowing cyan LED seam strip at shoulder
        led = make_box(f"shoulder_led_{side}", 0.05, 0.36, 0.035, led_cyan)
        led.set_pos(side * 0.31, 0.14, 0.04)
        led.set_h(side * 10)
        led.reparent_to(body)

        if perched:
            # Layered folded wing coverts + stepped primary feather blades hugging flanks
            covert = make_swept_wing(
                f"fold_covert_{side}",
                side=side,
                span=0.14,
                root_chord=0.72,
                tip_chord=0.38,
                sweep=0.28,
                dihedral=-0.22,
                thickness=0.07,
                color=back_col,
            )
            covert.set_pos(side * 0.25, -0.02, 0.12)
            covert.set_r(side * -62)
            covert.reparent_to(body)

            for f_i in range(4):
                f_col = chest_col if f_i == 0 else dark_metal
                feather = make_box(f"fold_f_{side}_{f_i}", 0.045, 0.72 - f_i * 0.06, 0.11, f_col)
                feather.set_pos(side * (0.31 - f_i * 0.025), -0.32 - f_i * 0.10, 0.03 - f_i * 0.03)
                feather.set_hpr(side * 12, -10 - f_i * 3, side * -14)
                feather.reparent_to(body)
        else:
            inner = make_swept_wing(
                f"bird_wing_in_{side}",
                side=side,
                span=1.35,
                root_chord=0.76,
                tip_chord=0.48,
                sweep=0.35,
                dihedral=0.14,
                thickness=0.10,
                color=back_col,
            )
            inner.set_pos(side * 0.24, 0.14, 0.06)
            inner.reparent_to(body)

            outer = make_swept_wing(
                f"bird_wing_out_{side}",
                side=side,
                span=1.30,
                root_chord=0.46,
                tip_chord=0.14,
                sweep=0.68,
                dihedral=0.12,
                thickness=0.06,
                color=chest_col,
            )
            outer.set_pos(side * 1.52, -0.20, 0.20)
            outer.reparent_to(body)

            for f_i in range(4):
                tip_f = make_box(f"tip_f_{side}_{f_i}", 0.42, 0.11, 0.025, dark_metal)
                tip_f.set_pos(side * (2.55 + f_i * 0.05), -0.82 - f_i * 0.11, 0.30 + f_i * 0.015)
                tip_f.set_h(side * (-18 - f_i * 6))
                tip_f.reparent_to(body)

    # Layered tail feather fan (5 overlapping feathers)
    for t_i, ang in enumerate((-16, -8, 0, 8, 16)):
        t_col = back_col if t_i in (1, 3) else dark_metal
        tf = make_box(f"tail_f_{t_i}", 0.14, 0.68, 0.03, t_col)
        tf.set_pos(math.sin(math.radians(ang)) * 0.22, -1.02, 0.02)
        tf.set_h(ang)
        tf.reparent_to(body)

    # Articulated mechanical legs & 3-toed talons when perched on pedestal
    if perched:
        for side in (-1, 1):
            thigh = make_lathe(
                f"thigh_{side}",
                [(-0.14, 0.055, 0.0), (0.12, 0.085, 0.0)],
                chest_col,
                segments=10,
            )
            thigh.set_pos(side * 0.15, -0.02, 0.50)
            thigh.set_p(68)
            thigh.reparent_to(root)

            shin = make_lathe(
                f"shin_{side}",
                [(-0.22, 0.028, 0.0), (0.20, 0.032, 0.0)],
                dark_metal,
                segments=10,
            )
            shin.set_pos(side * 0.15, -0.05, 0.22)
            shin.set_p(82)
            shin.reparent_to(root)

            # Mechanical claws gripping turntable
            for toe_ang in (-26, 0, 26):
                toe = make_box(f"toe_{side}_{toe_ang}", 0.032, 0.19, 0.028, dark_metal)
                toe.set_pos(side * 0.15 + math.sin(math.radians(toe_ang)) * 0.06, 0.04, 0.02)
                toe.set_h(toe_ang)
                toe.reparent_to(root)
            rear_claw = make_box(f"rear_claw_{side}", 0.032, 0.13, 0.028, dark_metal)
            rear_claw.set_pos(side * 0.15, -0.10, 0.02)
            rear_claw.reparent_to(root)

    # Aerodynamic bomb pods mounted under belly
    cols = min(bomb_count, 3)
    for i in range(bomb_count):
        row = i // 3
        col_idx = i % 3
        ox = (col_idx - (cols - 1) * 0.5) * 0.20
        bomb_profile = [
            (-0.22, 0.01, 0.0),
            (-0.14, 0.068, 0.0),
            (0.14, 0.068, 0.0),
            (0.22, 0.01, 0.0),
        ]
        bomb = make_lathe(f"bomb_{i}", bomb_profile, (0.94, 0.24, 0.16, 1.0), segments=10)
        bomb.set_pos(ox, 0.16 - row * 0.44, -0.34)
        bomb.reparent_to(body)

    return root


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
    """Build a detailed, curved 3D passenger airliner with clearly defined hit zones."""
    root = NodePath(f"plane_{size.id}")
    s = size.scale

    white = (0.94, 0.95, 0.98, 1.0)
    belly = (0.74, 0.78, 0.84, 1.0)
    stripe = (0.14, 0.42, 0.82, 1.0)
    wing_col = (0.82, 0.85, 0.90, 1.0)
    nacelle_col = (0.30, 0.34, 0.40, 1.0)
    intake_glow = (0.96, 0.48, 0.16, 1.0)

    # Smooth cylindrical fuselage with aerodynamic nose & tail cone
    fuse_profile = [
        (-13.8 * s, 0.18 * s, 0.35 * s),
        (-10.5 * s, 1.15 * s, 0.15 * s),
        (-6.5 * s, 1.95 * s, 0.0),
        (7.5 * s, 1.98 * s, 0.0),
        (10.8 * s, 1.65 * s, -0.10 * s),
        (12.6 * s, 1.05 * s, -0.25 * s),
        (13.8 * s, 0.18 * s, -0.35 * s),
    ]
    fuselage = make_lathe("fuselage", fuse_profile, white, segments=20, scale_x=0.95, scale_z=1.06)
    fuselage.reparent_to(root)

    # Airline blue cheatline stripe along fuselage
    cheatline = make_lathe(
        "cheatline",
        [(-8.5 * s, 1.78 * s, 0.08 * s), (8.8 * s, 2.02 * s, 0.08 * s)],
        stripe,
        segments=20,
        scale_x=1.0,
        scale_z=0.35,
    )
    cheatline.reparent_to(root)

    # Curved cockpit windshield wrap (WINDSHIELD hit target!)
    windshield = make_lathe(
        "cockpit_windshield",
        [(10.2 * s, 1.72 * s, 0.65 * s), (11.7 * s, 1.38 * s, 0.55 * s)],
        (0.08, 0.58, 0.88, 1.0),
        segments=16,
        scale_x=1.02,
        scale_z=0.55,
    )
    windshield.reparent_to(root)

    # Swept airfoil main wings + winglets + navigation strobes + turbofan nacelles
    for side in (-1, 1):
        wing = make_swept_wing(
            f"main_wing_{side}",
            side=side,
            span=13.2 * s,
            root_chord=6.4 * s,
            tip_chord=1.8 * s,
            sweep=5.2 * s,
            dihedral=0.95 * s,
            thickness=0.72 * s,
            color=wing_col,
        )
        wing.set_pos(side * 1.4 * s, 0.5 * s, -0.45 * s)
        wing.reparent_to(root)

        # Blended winglet
        winglet = make_box(f"winglet_{side}", 0.25 * s, 1.5 * s, 1.6 * s, stripe)
        winglet.set_pos(side * 14.5 * s, -3.5 * s, 1.15 * s)
        winglet.set_r(side * -14)
        winglet.reparent_to(root)

        # Wingtip navigation light (Left=Red, Right=Green)
        tip_col = (0.98, 0.20, 0.20, 1.0) if side == -1 else (0.18, 0.96, 0.34, 1.0)
        tip_light = make_box(f"tip_light_{side}", 0.65 * s, 0.85 * s, 0.45 * s, tip_col)
        tip_light.set_pos(side * 14.5 * s, -3.5 * s, 0.45 * s)
        tip_light.reparent_to(root)

        # Inboard & optional outboard cylindrical turbofan engines
        eng_positions = [(5.2 * s, 0.6 * s, -1.45 * s, 1.0)]
        if size.id in ("wide", "jumbo"):
            eng_positions.append((9.6 * s, -1.3 * s, -1.15 * s, 0.86))

        for idx_e, (ex, ey, ez, es) in enumerate(eng_positions):
            er = 0.92 * s * es
            nacelle = make_lathe(
                f"eng_{side}_{idx_e}",
                [(-1.9 * s * es, er * 0.72, 0.0), (0.0, er, 0.0), (1.8 * s * es, er * 0.96, 0.0)],
                nacelle_col,
                segments=14,
            )
            nacelle.set_pos(side * ex, ey, ez)
            nacelle.reparent_to(root)

            # Glowing intake ring + nose spinner visible head-on
            intake = make_lathe(
                f"intake_{side}_{idx_e}",
                [(1.72 * s * es, er * 0.85, 0.0), (1.92 * s * es, er * 0.45, 0.0)],
                intake_glow,
                segments=14,
            )
            intake.set_pos(side * ex, ey, ez)
            intake.reparent_to(root)

            spinner = make_lathe(
                f"spinner_{side}_{idx_e}",
                [(1.85 * s * es, er * 0.28, 0.0), (2.35 * s * es, 0.03 * s, 0.0)],
                white,
                segments=10,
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
            thickness=0.30 * s,
            color=belly,
        )
        h_stab.set_pos(side * 0.4 * s, -11.4 * s, 0.55 * s)
        h_stab.reparent_to(root)

    # Vertical tail fin (swept trapezoid)
    v_tail = make_box("v_tail", 0.38 * s, 3.8 * s, 5.4 * s, stripe)
    v_tail.set_pos(0, -11.4 * s, 3.2 * s)
    v_tail.set_p(-22)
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
# Control Room (Starting Room with Operator, VR Goggles & Launch Bay)
# ----------------------------------------------------------------------
def build_control_room(bird: BirdSpec, bomb_count: int) -> tuple[NodePath, NodePath, NodePath]:
    """Build the 3D Operator Control Room where the game starts.

    Returns (room_root, goggle_head_np, room_bird_np).
    """
    room = NodePath("control_room")

    floor_col = (0.14, 0.17, 0.21, 1.0)
    wall_col = (0.19, 0.23, 0.29, 1.0)
    trim_col = (0.28, 0.34, 0.42, 1.0)
    desk_col = (0.12, 0.14, 0.18, 1.0)

    # Floor & Ceiling (room centered around x=0, y=0..10, z=0..4.5)
    floor = make_box("room_floor", 12.0, 12.0, 0.2, floor_col)
    floor.set_pos(0, 4.0, -0.1)
    floor.reparent_to(room)

    # Floor grid lines for scale
    ls = LineSegs("floor_grid")
    ls.set_color(0.24, 0.38, 0.48, 0.45)
    for gx in range(-5, 6):
        ls.move_to(gx, -1.5, 0.02)
        ls.draw_to(gx, 9.5, 0.02)
    for gy in range(-1, 10):
        ls.move_to(-5.5, gy, 0.02)
        ls.draw_to(5.5, gy, 0.02)
    room.attach_new_node(ls.create())

    ceiling = make_box("room_ceiling", 12.0, 12.0, 0.2, wall_col)
    ceiling.set_pos(0, 4.0, 4.6)
    ceiling.reparent_to(room)

    # Left, right, back walls
    left_wall = make_box("left_wall", 0.25, 12.0, 4.8, wall_col)
    left_wall.set_pos(-6.0, 4.0, 2.2)
    left_wall.reparent_to(room)

    right_wall = make_box("right_wall", 0.25, 12.0, 4.8, wall_col)
    right_wall.set_pos(6.0, 4.0, 2.2)
    right_wall.reparent_to(room)

    back_wall = make_box("back_wall", 12.0, 0.25, 4.8, wall_col)
    back_wall.set_pos(0, -2.0, 2.2)
    back_wall.reparent_to(room)

    # Front wall with large open launch bay window looking out to the sky!
    front_sill = make_box("front_sill", 12.0, 0.3, 1.1, trim_col)
    front_sill.set_pos(0, 9.8, 0.55)
    front_sill.reparent_to(room)

    front_top = make_box("front_top", 12.0, 0.3, 1.0, trim_col)
    front_top.set_pos(0, 9.8, 4.1)
    front_top.reparent_to(room)

    for px in (-4.8, 4.8):
        pillar = make_box("front_pillar", 2.4, 0.3, 3.0, wall_col)
        pillar.set_pos(px, 9.8, 2.3)
        pillar.reparent_to(room)

    # Glowing overhead light strips
    for ly in (1.5, 5.5):
        light_bar = make_box("ceiling_light", 4.6, 0.25, 0.08, (0.75, 0.94, 1.0, 1.0))
        light_bar.set_pos(0, ly, 4.46)
        light_bar.reparent_to(room)

    # Operator Console & VR Goggle Headset resting cleanly on left side desk
    desk = make_box("desk", 2.8, 1.1, 0.12, desk_col)
    desk.set_pos(-1.8, 4.4, 0.95)
    desk.set_h(-18)
    desk.reparent_to(room)
    for lx in (-2.8, -0.8):
        leg = make_box("desk_leg", 0.12, 0.9, 0.95, trim_col)
        leg.set_pos(lx, 4.4, 0.47)
        leg.reparent_to(room)

    for mx, mh in ((-2.35, -8), (-1.25, -34)):
        mon = make_box("monitor", 0.92, 0.06, 0.56, (0.05, 0.22, 0.36, 1.0))
        mon.set_pos(mx, 4.82, 1.40)
        mon.set_h(mh)
        mon.reparent_to(room)
        mon_trim = make_box("mon_trim", 0.96, 0.04, 0.60, (0.20, 0.78, 0.96, 1.0))
        mon_trim.set_pos(mx, 4.83, 1.40)
        mon_trim.set_h(mh)
        mon_trim.reparent_to(room)
        m_ls = LineSegs("mon_grid")
        m_ls.set_color(0.32, 0.96, 1.0, 0.9)
        for gz in (-0.16, 0.0, 0.16):
            m_ls.move_to(-0.38, -0.04, gz)
            m_ls.draw_to(0.38, -0.04, gz)
        for gx in (-0.24, 0.0, 0.24):
            m_ls.move_to(gx, -0.04, -0.20)
            m_ls.draw_to(gx, -0.04, 0.20)
        m_np = mon.attach_new_node(m_ls.create())
        m_np.set_transparency(TransparencyAttrib.M_alpha)

    # Distant city skyline & clouds visible outside the Control Room launch window!
    sky_rng = random.Random(77)
    for bx in range(-28, 32, 4):
        bh = sky_rng.uniform(4.0, 14.0)
        b_col = (0.18, 0.28, 0.42, 1.0)
        bldg = make_box("skyline_bldg", 2.8, 2.8, bh, b_col)
        bldg.set_pos(bx, 34.0 + sky_rng.uniform(0, 10), -4.0 + bh * 0.5)
        bldg.reparent_to(room)
    for cx, cy, cz in ((-10, 32, 6.2), (8, 36, 7.5), (18, 30, 5.2)):
        puff = make_lathe(
            "room_sky_cloud",
            [(-3.0, 0.4, 0.0), (0.0, 2.2, 0.0), (3.0, 0.4, 0.0)],
            (0.92, 0.96, 1.0, 0.9),
            segments=10,
            scale_x=1.6,
            scale_z=0.55,
        )
        puff.set_pos(cx, cy, cz)
        puff.reparent_to(room)

    # Distant passenger airliner soaring across the sky outside the launch bay window!
    sky_plane = build_passenger_plane(
        PlaneSizeSpec(
            id="sky_bg",
            name_jp="",
            scale=0.32,
            min_passengers=100,
            max_passengers=100,
            crash_threshold=100,
            turbulence_strength=1.0,
            score_multiplier=1.0,
            speed=20.0,
        )
    )
    sky_plane.reparent_to(room)
    sky_plane.set_pos(-12.5, 29.0, 4.4)
    sky_plane.set_hpr(-56, 12, -20)

    # Sleek VR Goggle Headset resting on desk stand (no weird floating beige sphere!)
    head_np = room.attach_new_node("operator_head")
    head_np.set_pos(-1.8, 4.25, 1.24)
    head_np.set_h(-18)
    vr_stand = make_box("vr_stand", 0.16, 0.16, 0.22, trim_col)
    vr_stand.set_pos(0, 0, -0.11)
    vr_stand.reparent_to(head_np)
    vr_strap = make_box("vr_strap", 0.30, 0.28, 0.05, (0.10, 0.12, 0.16, 1.0))
    vr_strap.set_pos(0, 0.0, 0.02)
    vr_strap.reparent_to(head_np)
    vr_visor = make_box("vr_visor", 0.30, 0.16, 0.14, (0.12, 0.15, 0.20, 1.0))
    vr_visor.set_pos(0, 0.10, 0.02)
    vr_visor.reparent_to(head_np)
    vr_lens = make_box("vr_lens_glow", 0.26, 0.04, 0.06, (0.28, 0.92, 1.0, 1.0))
    vr_lens.set_pos(0, 0.18, 0.02)
    vr_lens.reparent_to(head_np)

    # Glowing Circular Cyber-Turntable Pedestal + Perched Mechanical Bird
    ped_root = room.attach_new_node("turntable_pedestal")
    ped_root.set_pos(1.15, 6.0, 1.15)
    disc_base = make_lathe(
        "turntable_base",
        [(-0.22, 1.48, 0.0), (0.0, 1.42, 0.0), (0.14, 1.24, 0.0), (0.16, 0.02, 0.0)],
        (0.14, 0.17, 0.22, 1.0),
        segments=32,
    )
    disc_base.set_p(90)
    disc_base.reparent_to(ped_root)

    glow_ring = make_lathe(
        "turntable_glow",
        [(0.06, 1.32, 0.0), (0.12, 1.30, 0.0)],
        (0.24, 0.92, 1.0, 1.0),
        segments=32,
    )
    glow_ring.set_p(90)
    glow_ring.reparent_to(ped_root)

    room_bird_np = build_mechanical_bird(bird, bomb_count, perched=True)
    room_bird_np.reparent_to(room)
    room_bird_np.set_pos(1.15, 6.0, 1.31)
    room_bird_np.set_h(-42)
    room_bird_np.set_scale(1.18)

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
