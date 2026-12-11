"""Procedural 3D geometry & environment builders for Bird Striker in Panda3D."""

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
    Vec4,
)

from game_logic import BirdSpec, PlaneSizeSpec, TerrainId, WeatherSpec


def make_box(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    color: tuple[float, float, float, float],
) -> NodePath:
    """Create a centered colored 3D box GeomNode."""
    vformat = GeomVertexFormat.get_v3n3c4()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vertex = GeomVertexWriter(vdata, "vertex")
    normal = GeomVertexWriter(vdata, "normal")
    col = GeomVertexWriter(vdata, "color")

    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        # (normal, 4 corners CCW)
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(-hx, hy, -hz), (hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz)]),
    ]

    tris = GeomTriangles(Geom.UH_static)
    idx = 0
    for nrm, corners in faces:
        # Subtle face shading for readability without complex shaders
        shade = 1.0 if nrm[2] > 0 else (0.72 if nrm[2] < 0 else 0.88)
        fc = (color[0] * shade, color[1] * shade, color[2] * shade, color[3])
        for c in corners:
            vertex.add_data3(c[0], c[1], c[2])
            normal.add_data3(nrm[0], nrm[1], nrm[2])
            col.add_data4(*fc)
        tris.add_vertices(idx, idx + 1, idx + 2)
        tris.add_vertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return NodePath(node)


def build_mechanical_bird(bird: BirdSpec, bomb_count: int) -> NodePath:
    """Build a procedural 3D mechanical bird model for hangar preview & cockpit/external cues."""
    root = NodePath(f"bird_{bird.id}")
    body_col = bird.color_rgba
    dark_metal = (0.16, 0.19, 0.24, 1.0)
    visor_glow = (1.0, 0.35, 0.18, 1.0)

    # Fuselage
    body = make_box("fuselage", 0.55, 1.85, 0.42, body_col)
    body.reparent_to(root)

    # Head + beak
    head = make_box("head", 0.36, 0.55, 0.32, dark_metal)
    head.set_pos(0, 1.05, 0.10)
    head.reparent_to(root)

    beak = make_box("beak", 0.14, 0.45, 0.12, (0.95, 0.78, 0.20, 1.0))
    beak.set_pos(0, 1.48, 0.04)
    beak.reparent_to(root)

    eye = make_box("optic", 0.38, 0.16, 0.12, visor_glow)
    eye.set_pos(0, 1.16, 0.16)
    eye.reparent_to(root)

    # Swept mechanical wings
    for side in (-1, 1):
        inner_wing = make_box(f"wing_in_{side}", 1.45, 0.65, 0.08, body_col)
        inner_wing.set_pos(side * 0.92, 0.12, 0.08)
        inner_wing.set_hpr(side * -14, 0, side * 6)
        inner_wing.reparent_to(root)

        outer_wing = make_box(f"wing_out_{side}", 1.15, 0.42, 0.06, dark_metal)
        outer_wing.set_pos(side * 2.02, -0.22, 0.16)
        outer_wing.set_hpr(side * -28, 0, side * 12)
        outer_wing.reparent_to(root)

    # Tail stabilizer
    tail = make_box("tail", 0.92, 0.55, 0.06, dark_metal)
    tail.set_pos(0, -1.15, 0.08)
    tail.reparent_to(root)

    # Mounted bomb pods underneath
    cols = min(bomb_count, 3)
    for i in range(bomb_count):
        row = i // 3
        col_idx = i % 3
        offset_x = (col_idx - (cols - 1) * 0.5) * 0.24
        bomb = make_box(f"bomb_{i}", 0.16, 0.42, 0.16, (0.92, 0.24, 0.18, 1.0))
        bomb.set_pos(offset_x, 0.15 - row * 0.45, -0.32)
        bomb.reparent_to(root)

    return root


def build_cockpit_bird_frame(bird: BirdSpec) -> NodePath:
    """First-person beak & wingtip rig visible in the lower VR goggle periphery."""
    rig = NodePath("cockpit_rig")
    beak = make_box("fp_beak", 0.11, 0.55, 0.09, (0.85, 0.72, 0.22, 1.0))
    beak.set_pos(0, 1.35, -0.58)
    beak.set_p(-10)
    beak.reparent_to(rig)

    for side in (-1, 1):
        wing = make_box(f"fp_wing_{side}", 1.10, 0.35, 0.05, bird.color_rgba)
        wing.set_pos(side * 1.12, 1.15, -0.50)
        wing.set_hpr(side * -22, -6, side * 10)
        wing.reparent_to(rig)

    return rig


def build_passenger_plane(size: PlaneSizeSpec) -> NodePath:
    """Build a procedural 3D passenger airliner + visible wake turbulence rings."""
    root = NodePath(f"plane_{size.id}")
    s = size.scale

    white = (0.94, 0.95, 0.98, 1.0)
    stripe = (0.16, 0.42, 0.78, 1.0)
    wing_col = (0.76, 0.79, 0.84, 1.0)
    engine_col = (0.28, 0.32, 0.38, 1.0)

    # Main fuselage
    fuselage = make_box("fuselage", 3.6 * s, 26.0 * s, 3.8 * s, white)
    fuselage.reparent_to(root)

    # Airline livery stripe
    livery = make_box("livery", 3.7 * s, 22.0 * s, 0.85 * s, stripe)
    livery.set_pos(0, -0.5 * s, 0.3 * s)
    livery.reparent_to(root)

    # Nose radome & cockpit windshield (visible head-on!)
    nose = make_box("nose", 2.4 * s, 2.8 * s, 2.4 * s, white)
    nose.set_pos(0, 13.4 * s, -0.2 * s)
    nose.reparent_to(root)

    cockpit = make_box("cockpit", 2.9 * s, 2.6 * s, 1.3 * s, (0.14, 0.58, 0.85, 1.0))
    cockpit.set_pos(0, 11.4 * s, 1.05 * s)
    cockpit.reparent_to(root)

    # Main swept wings + wingtip lights
    for side in (-1, 1):
        wing = make_box(f"main_wing_{side}", 13.5 * s, 5.2 * s, 0.55 * s, wing_col)
        wing.set_pos(side * 7.8 * s, -0.8 * s, -0.4 * s)
        wing.set_hpr(side * -20, 0, side * 4)
        wing.reparent_to(root)

        tip_col = (0.95, 0.22, 0.22, 1.0) if side == -1 else (0.22, 0.95, 0.35, 1.0)
        tip_light = make_box(f"tip_light_{side}", 0.9 * s, 1.1 * s, 0.65 * s, tip_col)
        tip_light.set_pos(side * 14.3 * s, -3.1 * s, -0.1 * s)
        tip_light.reparent_to(root)

        # Inboard engine + front turbine intake highlight
        eng1 = make_box(f"eng_in_{side}", 1.7 * s, 3.8 * s, 1.7 * s, engine_col)
        eng1.set_pos(side * 5.2 * s, 0.6 * s, -1.4 * s)
        eng1.reparent_to(root)
        intake1 = make_box(f"intake_in_{side}", 1.35 * s, 0.4 * s, 1.35 * s, (0.95, 0.45, 0.16, 1.0))
        intake1.set_pos(side * 5.2 * s, 2.55 * s, -1.4 * s)
        intake1.reparent_to(root)

        # Outboard engine for wide/jumbo
        if size.id in ("wide", "jumbo"):
            eng2 = make_box(f"eng_out_{side}", 1.45 * s, 3.4 * s, 1.45 * s, engine_col)
            eng2.set_pos(side * 9.5 * s, -1.2 * s, -1.1 * s)
            eng2.reparent_to(root)
            intake2 = make_box(f"intake_out_{side}", 1.1 * s, 0.35 * s, 1.1 * s, (0.95, 0.45, 0.16, 1.0))
            intake2.set_pos(side * 9.5 * s, 0.55 * s, -1.1 * s)
            intake2.reparent_to(root)

    # Horizontal & vertical tail stabilizers
    h_tail = make_box("h_tail", 9.0 * s, 3.0 * s, 0.4 * s, wing_col)
    h_tail.set_pos(0, -11.5 * s, 0.7 * s)
    h_tail.reparent_to(root)

    v_tail = make_box("v_tail", 0.5 * s, 4.2 * s, 5.5 * s, stripe)
    v_tail.set_pos(0, -11.2 * s, 3.4 * s)
    v_tail.set_p(-18)
    v_tail.reparent_to(root)

    # Wake turbulence rings behind the engines/wings (visual cue for skip hazard)
    wake = NodePath("wake_vortices")
    ls = LineSegs("wake_rings")
    ls.set_thickness(2.0)
    ls.set_color(0.75, 0.88, 1.0, 0.55)
    for ring_i in range(4):
        wy = -16.0 * s - ring_i * 10.0 * s
        rad = (3.0 + ring_i * 1.4) * s
        for side in (-1, 1):
            cx = side * 6.0 * s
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


def build_terrain_patch(terrain_id: TerrainId, ground_color: tuple[float, float, float, float], seed: int) -> NodePath:
    """Build a rich 3D terrain zone below the flight corridor."""
    root = NodePath(f"terrain_{terrain_id}")
    rng = random.Random(seed)

    # Base ground plane (large enough to cover horizon)
    cm = CardMaker("ground_card")
    cm.set_frame(-900, 900, -900, 900)
    ground = root.attach_new_node(cm.generate())
    ground.set_p(-90)
    ground.set_z(0)
    ground.set_color(*ground_color)

    if terrain_id == "CITY":
        for _ in range(95):
            bx = rng.uniform(-550, 550)
            by = rng.uniform(-550, 550)
            w = rng.uniform(14, 34)
            d = rng.uniform(14, 34)
            h = rng.uniform(22, 95)
            shade = rng.uniform(0.32, 0.55)
            bldg = make_box("bldg", w, d, h, (shade, shade * 1.04, shade * 1.15, 1.0))
            bldg.set_pos(bx, by, h * 0.5)
            bldg.reparent_to(root)
    elif terrain_id == "MOUNTAIN":
        for _ in range(70):
            mx = rng.uniform(-620, 620)
            my = rng.uniform(-620, 620)
            w = rng.uniform(55, 120)
            h = rng.uniform(45, 125)
            peak = make_box("peak", w, w * 0.9, h, (0.38, 0.35, 0.32, 1.0))
            peak.set_pos(mx, my, h * 0.45)
            peak.set_h(rng.uniform(0, 90))
            peak.reparent_to(root)
            if h > 85:
                cap = make_box("snow", w * 0.55, w * 0.5, h * 0.25, (0.90, 0.93, 0.97, 1.0))
                cap.set_pos(mx, my, h * 0.88)
                cap.set_h(peak.get_h())
                cap.reparent_to(root)
    elif terrain_id == "OCEAN":
        for _ in range(55):
            wx = rng.uniform(-620, 620)
            wy = rng.uniform(-620, 620)
            wave = make_box("wave_crest", rng.uniform(28, 80), rng.uniform(6, 12), 1.4, (0.28, 0.54, 0.78, 1.0))
            wave.set_pos(wx, wy, 0.8)
            wave.set_h(rng.uniform(-12, 12))
            wave.reparent_to(root)
    else:  # PLAINS
        for _ in range(85):
            px = rng.uniform(-600, 600)
            py = rng.uniform(-600, 600)
            patch = make_box(
                "field",
                rng.uniform(45, 110),
                rng.uniform(45, 110),
                0.8,
                (rng.uniform(0.18, 0.34), rng.uniform(0.42, 0.60), 0.20, 1.0),
            )
            patch.set_pos(px, py, 0.4)
            patch.reparent_to(root)

    return root


def build_goggle_vignette_texture(width: int = 512, height: int = 256) -> Texture:
    """Create a VR-goggle dual-lens mask texture with smooth dark bezel around edges."""
    img = PNMImage(width, height, 4)
    img.fill(0.0, 0.0, 0.0)
    img.alpha_fill(1.0)

    # Dual-goggle / wide VR visor clear aperture
    for y in range(height):
        ny = (y / (height - 1)) * 2.0 - 1.0
        for x in range(width):
            nx = (x / (width - 1)) * 2.0 - 1.0
            # Left and right overlapping VR lens ovals
            d_left = ((nx + 0.32) / 0.64) ** 2 + (ny / 0.84) ** 2
            d_right = ((nx - 0.32) / 0.64) ** 2 + (ny / 0.84) ** 2
            d = min(d_left, d_right)
            if d <= 0.74:
                alpha = 0.0
            elif d >= 1.04:
                alpha = 0.94
            else:
                t = (d - 0.74) / 0.30
                alpha = 0.94 * (t * t * (3.0 - 2.0 * t))
            # Subtle horizontal scanline shimmer near bezel
            if alpha > 0.05 and (y % 4 == 0):
                alpha = min(0.96, alpha + 0.04)
            img.set_alpha(x, y, alpha)

    tex = Texture("vr_goggle_mask")
    tex.load(img)
    return tex


def apply_weather_atmosphere(base, weather: WeatherSpec) -> Fog:
    """Update background sky color and exponential fog to match weather."""
    base.set_background_color(*weather.sky_color)
    fog = Fog("weather_fog")
    fog.set_color(weather.sky_color[0], weather.sky_color[1], weather.sky_color[2])
    fog.set_exp_density(weather.fog_density)
    base.render.set_fog(fog)
    return fog
