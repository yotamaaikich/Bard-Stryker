"""High-detail procedural 3D models, Control Room, and GTA-style maps for Bird Striker."""

from __future__ import annotations

import math
import random
from panda3d.core import (
    CardMaker,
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
def build_mechanical_bird(bird: BirdSpec, bomb_count: int) -> NodePath:
    """Build a sleek, aerodynamic 3D mechanical bird with articulated wings & bomb pods."""
    root = NodePath(f"bird_{bird.id}")
    body_col = bird.color_rgba
    dark_metal = (0.14, 0.17, 0.22, 1.0)
    titanium = (0.64, 0.68, 0.74, 1.0)
    visor_glow = (1.0, 0.34, 0.14, 1.0)
    beak_gold = (0.96, 0.76, 0.18, 1.0)

    # Streamlined avian fuselage
    body_profile = [
        (-1.20, 0.04, 0.02),
        (-0.80, 0.18, 0.02),
        (-0.20, 0.30, 0.00),
        (0.45, 0.32, 0.02),
        (0.95, 0.22, 0.10),
        (1.25, 0.15, 0.14),
    ]
    fuselage = make_lathe("bird_fuselage", body_profile, body_col, segments=16, scale_x=0.92, scale_z=0.82)
    fuselage.reparent_to(root)

    # Sharp predatory beak cone
    beak_profile = [
        (1.18, 0.12, 0.13),
        (1.48, 0.07, 0.10),
        (1.78, 0.01, 0.05),
    ]
    beak = make_lathe("bird_beak", beak_profile, beak_gold, segments=12, scale_x=0.85, scale_z=0.75)
    beak.reparent_to(root)

    # Glowing sensor optic band on head
    optic = make_lathe(
        "bird_optic",
        [(1.04, 0.19, 0.14), (1.18, 0.18, 0.14)],
        visor_glow,
        segments=14,
        scale_x=1.02,
        scale_z=0.52,
    )
    optic.reparent_to(root)

    # Swept mechanical inner + outer primary wings
    for side in (-1, 1):
        inner = make_swept_wing(
            f"bird_wing_in_{side}",
            side=side,
            span=1.35,
            root_chord=0.78,
            tip_chord=0.52,
            sweep=0.35,
            dihedral=0.14,
            thickness=0.11,
            color=body_col,
        )
        inner.set_pos(side * 0.22, 0.18, 0.06)
        inner.reparent_to(root)

        outer = make_swept_wing(
            f"bird_wing_out_{side}",
            side=side,
            span=1.30,
            root_chord=0.48,
            tip_chord=0.14,
            sweep=0.68,
            dihedral=0.12,
            thickness=0.07,
            color=titanium,
        )
        outer.set_pos(side * 1.50, -0.16, 0.20)
        outer.reparent_to(root)

        # Tail feather fan halves
        tail = make_swept_wing(
            f"bird_tail_{side}",
            side=side,
            span=0.58,
            root_chord=0.46,
            tip_chord=0.20,
            sweep=0.38,
            dihedral=0.06,
            thickness=0.04,
            color=dark_metal,
        )
        tail.set_pos(side * 0.06, -1.05, 0.04)
        tail.reparent_to(root)

        # Boost thruster nozzles at wing roots
        thruster = make_lathe(
            f"thruster_{side}",
            [(-0.92, 0.08, 0.0), (-0.55, 0.10, 0.0)],
            dark_metal,
            segments=12,
        )
        thruster.set_pos(side * 0.24, -0.1, -0.04)
        thruster.reparent_to(root)

    # Aerodynamic bomb pods mounted under belly
    cols = min(bomb_count, 3)
    for i in range(bomb_count):
        row = i // 3
        col_idx = i % 3
        ox = (col_idx - (cols - 1) * 0.5) * 0.22
        bomb_profile = [
            (-0.24, 0.01, 0.0),
            (-0.15, 0.075, 0.0),
            (0.15, 0.075, 0.0),
            (0.24, 0.01, 0.0),
        ]
        bomb = make_lathe(f"bomb_{i}", bomb_profile, (0.94, 0.24, 0.16, 1.0), segments=10)
        bomb.set_pos(ox, 0.22 - row * 0.48, -0.28)
        bomb.reparent_to(root)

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

    # Operator Desk + Dual Telemetry Monitors
    desk = make_box("desk", 3.4, 1.3, 0.14, desk_col)
    desk.set_pos(1.4, 4.4, 0.95)
    desk.reparent_to(room)
    for lx in (-0.1, 2.9):
        leg = make_box("desk_leg", 0.12, 1.1, 0.95, trim_col)
        leg.set_pos(lx, 4.4, 0.47)
        leg.reparent_to(room)

    for mx, mh in ((0.65, 16), (2.15, -16)):
        mon = make_box("monitor", 0.95, 0.06, 0.58, (0.06, 0.24, 0.38, 1.0))
        mon.set_pos(mx, 4.85, 1.42)
        mon.set_h(mh)
        mon.reparent_to(room)
        # Glowing cyan bezel + radar lines on monitor face
        mon_trim = make_box("mon_trim", 0.99, 0.04, 0.62, (0.20, 0.78, 0.96, 1.0))
        mon_trim.set_pos(mx, 4.86, 1.42)
        mon_trim.set_h(mh)
        mon_trim.reparent_to(room)
        m_ls = LineSegs("mon_grid")
        m_ls.set_color(0.32, 0.96, 1.0, 0.9)
        for gz in (-0.16, 0.0, 0.16):
            m_ls.move_to(-0.40, -0.04, gz)
            m_ls.draw_to(0.40, -0.04, gz)
        for gx in (-0.25, 0.0, 0.25):
            m_ls.move_to(gx, -0.04, -0.22)
            m_ls.draw_to(gx, -0.04, 0.22)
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

    # Operator silhouette seated in chair + VR Goggles on head (3rd-person anchor!)
    operator = NodePath("operator")
    operator.set_pos(1.4, 3.25, 0.0)
    operator.reparent_to(room)

    chair_back = make_box("chair_back", 0.65, 0.12, 0.95, (0.15, 0.18, 0.22, 1.0))
    chair_back.set_pos(0, -0.25, 0.95)
    chair_back.reparent_to(operator)

    torso = make_lathe(
        "op_torso",
        [(0.0, 0.24, 0.0), (0.55, 0.28, 0.0)],
        (0.22, 0.28, 0.36, 1.0),
        segments=12,
        scale_x=1.2,
        scale_z=0.75,
    )
    torso.set_pos(0, 0.0, 0.85)
    torso.set_p(90)
    torso.reparent_to(operator)

    head_np = operator.attach_new_node("operator_head")
    head_np.set_pos(0, 0.05, 1.64)
    head_profile = [
        (-0.14 * math.cos(a), 0.14 * math.sin(a), 0.0)
        for a in [i * math.pi / 8.0 for i in range(9)]
    ]
    head_mesh = make_lathe(
        "op_head",
        head_profile,
        (0.76, 0.64, 0.56, 1.0),
        segments=16,
    )
    head_mesh.set_p(90)
    head_mesh.reparent_to(head_np)

    # VR Goggles + strap worn by operator (clearly visible!)
    vr_strap = make_box("vr_strap", 0.30, 0.30, 0.05, (0.10, 0.12, 0.16, 1.0))
    vr_strap.set_pos(0, 0.01, 0.02)
    vr_strap.reparent_to(head_np)
    vr_visor = make_box("vr_visor", 0.28, 0.14, 0.12, (0.12, 0.15, 0.20, 1.0))
    vr_visor.set_pos(0, 0.14, 0.02)
    vr_visor.reparent_to(head_np)
    vr_lens = make_box("vr_lens_glow", 0.24, 0.04, 0.06, (0.28, 0.92, 1.0, 1.0))
    vr_lens.set_pos(0, 0.21, 0.02)
    vr_lens.reparent_to(head_np)

    # Launch Rail Pedestal + Mechanical Bird resting inside the room!
    pedestal = make_box("launch_pedestal", 1.2, 3.6, 0.22, trim_col)
    pedestal.set_pos(1.4, 7.2, 1.15)
    pedestal.reparent_to(room)
    rail = make_box("launch_rail", 0.25, 3.8, 0.08, (0.30, 0.85, 0.95, 1.0))
    rail.set_pos(1.4, 7.2, 1.30)
    rail.reparent_to(room)

    room_bird_np = build_mechanical_bird(bird, bomb_count)
    room_bird_np.reparent_to(room)
    room_bird_np.set_pos(1.4, 7.0, 1.72)
    room_bird_np.set_scale(0.65)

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


def build_crash_fx_cluster(is_crash: bool) -> NodePath:
    """Build billowing smoke & fire spheres attached to a struck passenger plane."""
    fx = NodePath("crash_fx")
    count = 9 if is_crash else 5
    rng = random.Random(99 if is_crash else 41)
    for i in range(count):
        is_fire = is_crash and (i % 2 == 0)
        col = (0.98, 0.42, 0.12, 0.92) if is_fire else (0.22, 0.24, 0.28, 0.84)
        rad = rng.uniform(2.2, 4.8) if is_crash else rng.uniform(1.5, 3.2)
        puff = make_lathe(
            f"smoke_{i}",
            [(-rad, 0.2, 0.0), (0.0, rad, 0.0), (rad, 0.2, 0.0)],
            col,
            segments=10,
        )
        puff.set_pos(rng.uniform(-6.0, 6.0), rng.uniform(-14.0, 6.0), rng.uniform(-1.5, 4.0))
        puff.set_transparency(TransparencyAttrib.M_alpha)
        puff.reparent_to(fx)
    return fx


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
