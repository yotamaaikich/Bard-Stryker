"""VR Goggle HUD overlay & Japanese font utilities for Bird Striker."""

from __future__ import annotations

import math
import os
from panda3d.core import (
    CardMaker,
    Filename,
    LineSegs,
    NodePath,
    Point2,
    Point3,
    SamplerState,
    TextNode,
    TransparencyAttrib,
)
from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText

from game_logic import (
    HIT_PART_SPECS,
    BatteryCapSpec,
    BirdSpec,
    BombLoadSpec,
    FlightState,
    HitPartId,
    HitPartSpec,
    PlaneTarget,
    compute_energy_drain_rate,
    estimate_live_strike_prediction,
    plane_local_to_world,
    rating_description,
    rating_grade_from_score,
)
from scene_builders import build_goggle_crack_texture, build_goggle_vignette_texture


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\meiryob.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
]


def load_jp_font(loader):
    """Load a crisp bold Japanese TrueType/TTC font on Windows if available."""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            panda_path = Filename.fromOsSpecific(path).getFullpath()
            font = loader.loadFont(
                panda_path,
                pixelsPerUnit=96,
                minFilter=SamplerState.FT_linear,
                magFilter=SamplerState.FT_linear,
                okMissing=True,
            )
            if font is not None:
                if hasattr(font, "setPageSize"):
                    font.setPageSize(1024, 1024)
                return font
    return None


def make_stat_bar(
    parent,
    x: float,
    z: float,
    width: float,
    label: str,
    ratio: float,
    font,
    fill_rgba: tuple[float, float, float, float] = (0.24, 0.86, 1.0, 0.95),
) -> None:
    """Render a compact commercial-game horizontal stat bar inside a card."""
    OnscreenText(
        text=label,
        pos=(x, z - 0.008),
        scale=0.028,
        fg=(0.76, 0.90, 0.98, 0.95),
        align=TextNode.ALeft,
        font=font,
        parent=parent,
    )
    bx0 = x + 0.11
    bx1 = x + width
    DirectFrame(
        frameColor=(0.06, 0.12, 0.20, 0.92),
        frameSize=(bx0, bx1, z - 0.010, z + 0.010),
        parent=parent,
    )
    r = max(0.05, min(1.0, ratio))
    DirectFrame(
        frameColor=fill_rgba,
        frameSize=(bx0, bx0 + (bx1 - bx0) * r, z - 0.008, z + 0.008),
        parent=parent,
    )


def make_ui_panel(
    parent,
    left: float,
    right: float,
    bottom: float,
    top: float,
    fill_rgba: tuple[float, float, float, float] = (0.04, 0.08, 0.14, 0.88),
    border_rgba: tuple[float, float, float, float] = (0.22, 0.72, 0.92, 0.85),
    accent_rgba: tuple[float, float, float, float] | None = (0.28, 0.88, 1.0, 0.95),
) -> NodePath:
    """Create a sharp tactical glass panel with crisp 1.5px border and top accent bar."""
    holder = parent.attach_new_node("ui_panel")
    DirectFrame(
        frameColor=fill_rgba,
        frameSize=(left, right, bottom, top),
        parent=holder,
    )
    ls = LineSegs("panel_border")
    ls.set_thickness(1.6)
    ls.set_color(*border_rgba)
    ls.move_to(left, 0, bottom)
    ls.draw_to(right, 0, bottom)
    ls.draw_to(right, 0, top)
    ls.draw_to(left, 0, top)
    ls.draw_to(left, 0, bottom)
    b_np = holder.attach_new_node(ls.create())
    b_np.set_transparency(TransparencyAttrib.M_alpha)

    if accent_rgba is not None:
        DirectFrame(
            frameColor=accent_rgba,
            frameSize=(left, right, top - 0.012, top),
            parent=holder,
        )
    return holder


def make_arcade_outer_frame(parent, aspect: float = 1.6) -> NodePath:
    """Create a subtle chamfered metallic-cyan arcade screen frame & grid."""
    frame = parent.attach_new_node("arcade_outer_frame")
    w = max(1.28, aspect - 0.06)
    h = 0.92
    ch = 0.08
    # Faint tactical grid
    g_ls = LineSegs("outer_grid")
    g_ls.set_color(0.18, 0.56, 0.78, 0.14)
    for gx in [i * 0.22 for i in range(-7, 8)]:
        g_ls.move_to(gx, 0, -h)
        g_ls.draw_to(gx, 0, h)
    for gz in [i * 0.22 for i in range(-4, 5)]:
        g_ls.move_to(-w, 0, gz)
        g_ls.draw_to(w, 0, gz)
    gnp = frame.attach_new_node(g_ls.create())
    gnp.set_transparency(TransparencyAttrib.M_alpha)

    # Outer chamfered metallic cyan border
    b_ls = LineSegs("outer_chamfer")
    b_ls.set_thickness(2.2)
    b_ls.set_color(0.32, 0.78, 0.96, 0.78)
    pts = [
        (-w + ch, h),
        (w - ch, h),
        (w, h - ch),
        (w, -h + ch),
        (w - ch, -h),
        (-w + ch, -h),
        (-w, -h + ch),
        (-w, h - ch),
        (-w + ch, h),
    ]
    for idx, (px, pz) in enumerate(pts):
        if idx == 0:
            b_ls.move_to(px, 0, pz)
        else:
            b_ls.draw_to(px, 0, pz)
    bnp = frame.attach_new_node(b_ls.create())
    bnp.set_transparency(TransparencyAttrib.M_alpha)
    return frame


def make_cyan_bar_strip(
    parent,
    left: float,
    right: float,
    bottom: float,
    top: float,
    label_text: str,
    font,
    value_text: str = "",
    tab_ratio: float = 0.44,
    with_segmented_gauge: bool = False,
) -> tuple[NodePath, OnscreenText, list[DirectFrame]]:
    """Build an EXVS-style cyan-tabbed telemetry bar strip with right-aligned readout."""
    strip = parent.attach_new_node("cyan_strip")
    split_x = left + (right - left) * tab_ratio
    cy = (bottom + top) * 0.5

    # Left bright cyan metallic tab
    DirectFrame(
        frameColor=(0.14, 0.58, 0.80, 0.92),
        frameSize=(left, split_x, bottom, top),
        parent=strip,
    )
    # Right dark navy value area
    DirectFrame(
        frameColor=(0.03, 0.08, 0.16, 0.92),
        frameSize=(split_x, right, bottom, top),
        parent=strip,
    )
    # Top & bottom glowing cyan edge lines
    ls = LineSegs("strip_lines")
    ls.set_thickness(1.8)
    ls.set_color(0.38, 0.92, 1.0, 0.92)
    ls.move_to(left, 0, top)
    ls.draw_to(right, 0, top)
    ls.move_to(left, 0, bottom)
    ls.draw_to(right, 0, bottom)
    ls.move_to(split_x, 0, bottom)
    ls.draw_to(split_x, 0, top)
    strip.attach_new_node(ls.create()).set_transparency(TransparencyAttrib.M_alpha)

    # Small square cyan bullet + label
    DirectFrame(
        frameColor=(0.68, 0.96, 1.0, 0.95),
        frameSize=(left + 0.022, left + 0.038, cy - 0.008, cy + 0.008),
        parent=strip,
    )
    OnscreenText(
        text=label_text,
        pos=(left + 0.052, cy - 0.013),
        scale=0.034,
        fg=(0.94, 0.99, 1.0, 1.0),
        shadow=(0, 0, 0, 0.85),
        align=TextNode.ALeft,
        font=font,
        parent=strip,
    )
    val_np = OnscreenText(
        text=value_text,
        pos=(right - 0.028, cy - 0.017),
        scale=0.048,
        fg=(0.98, 1.0, 1.0, 1.0),
        shadow=(0, 0, 0, 0.95),
        align=TextNode.ARight,
        font=font,
        parent=strip,
        mayChange=True,
    )

    segs: list[DirectFrame] = []
    if with_segmented_gauge:
        g_top = bottom - 0.010
        g_bot = g_top - 0.038
        DirectFrame(
            frameColor=(0.02, 0.06, 0.12, 0.92),
            frameSize=(left, right, g_bot, g_top),
            parent=strip,
        )
        n_segs = 10
        pad = 0.012
        seg_w = ((right - left) - pad * (n_segs + 1)) / n_segs
        for i in range(n_segs):
            sx0 = left + pad + i * (seg_w + pad)
            sf = DirectFrame(
                frameColor=(0.24, 0.82, 1.0, 0.94),
                frameSize=(sx0, sx0 + seg_w, g_bot + 0.006, g_top - 0.006),
                parent=strip,
            )
            segs.append(sf)

    return strip, val_np, segs


class GoggleHUD:
    """VR-goggle style bird's-eye telemetry overlay."""

    def __init__(self, base, font):
        self.base = base
        self.font = font
        self.root2d = base.aspect2d.attach_new_node("goggle_hud_root")

        # Full-screen VR goggle lens mask on render2d
        cm = CardMaker("goggle_mask_card")
        cm.set_frame(-1, 1, -1, 1)
        self.mask_card = base.render2d.attach_new_node(cm.generate())
        self.mask_card.set_texture(build_goggle_vignette_texture())
        self.mask_card.set_transparency(TransparencyAttrib.M_alpha)
        self.mask_card.set_bin("fixed", 5)

        # Red/amber flash overlay for boost / turbulence / low battery
        cm_fx = CardMaker("goggle_fx_card")
        cm_fx.set_frame(-1, 1, -1, 1)
        self.fx_card = base.render2d.attach_new_node(cm_fx.generate())
        self.fx_card.set_transparency(TransparencyAttrib.M_alpha)
        self.fx_card.set_color(1.0, 0.2, 0.1, 0.0)
        self.fx_card.set_bin("fixed", 6)

        # Shattered visor / crash glitch overlay
        cm_cr = CardMaker("goggle_crack_card")
        cm_cr.set_frame(-1, 1, -1, 1)
        self.crack_card = base.render2d.attach_new_node(cm_cr.generate())
        self.crack_card.set_texture(build_goggle_crack_texture())
        self.crack_card.set_transparency(TransparencyAttrib.M_alpha)
        self.crack_card.set_color_scale(1.0, 1.0, 1.0, 0.0)
        self.crack_card.set_bin("fixed", 7)
        self.crack_card.hide()

        # Artificial horizon node
        self.horizon_np = self.root2d.attach_new_node("horizon")
        self._build_horizon_lines()

        # Center crosshair + virtual mouse stick dot
        self._build_reticle()

        # Target 2D bracket + active green scan sweep line
        self.target_bracket = self.root2d.attach_new_node("target_bracket")
        self._build_target_bracket()
        self.scan_markers: dict[HitPartId, NodePath] = {}
        self._build_on_plane_scan_markers()
        self.scan_phase = 0.0

        # Top telemetry text
        self.top_text = OnscreenText(
            text="",
            pos=(0, 0.89),
            scale=0.037,
            fg=(0.75, 0.96, 1.0, 0.95),
            shadow=(0, 0, 0, 0.85),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Target info box (top-right inside visor)
        self.target_info_text = OnscreenText(
            text="",
            pos=(1.18, 0.72),
            scale=0.038,
            fg=(1.0, 0.88, 0.45, 0.95),
            shadow=(0, 0, 0, 0.85),
            align=TextNode.ARight,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Target distance label
        self.target_dist_text = OnscreenText(
            text="",
            pos=(0, -0.095),
            scale=0.032,
            fg=(0.35, 1.0, 0.55, 0.95),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Left side: Battery bar & stats
        self.battery_bg = DirectFrame(
            frameColor=(0.05, 0.09, 0.12, 0.72),
            frameSize=(-0.035, 0.035, -0.32, 0.32),
            pos=(-1.12, 0, 0.0),
            parent=self.root2d,
        )
        self.battery_fill = DirectFrame(
            frameColor=(0.20, 0.90, 0.55, 0.90),
            frameSize=(-0.025, 0.025, 0.0, 0.60),
            pos=(-1.12, 0, -0.30),
            parent=self.root2d,
        )
        self.battery_label = OnscreenText(
            text="",
            pos=(-1.12, -0.40),
            scale=0.036,
            fg=(0.82, 1.0, 0.88, 0.95),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Right side: Bird durability & airspeed
        self.durability_bg = DirectFrame(
            frameColor=(0.05, 0.09, 0.12, 0.72),
            frameSize=(-0.035, 0.035, -0.32, 0.32),
            pos=(1.12, 0, 0.0),
            parent=self.root2d,
        )
        self.durability_fill = DirectFrame(
            frameColor=(0.35, 0.78, 1.0, 0.90),
            frameSize=(-0.025, 0.025, 0.0, 0.60),
            pos=(1.12, 0, -0.30),
            parent=self.root2d,
        )
        self.flight_label = OnscreenText(
            text="",
            pos=(1.12, -0.40),
            scale=0.036,
            fg=(0.78, 0.92, 1.0, 0.95),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Center alert banner (wake turbulence, boost, low battery)
        self.alert_text = OnscreenText(
            text="",
            pos=(0, 0.58),
            scale=0.044,
            fg=(1.0, 0.35, 0.25, 1.0),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Aimed hit-part lock readout below center reticle
        self.aim_part_text = OnscreenText(
            text="",
            pos=(0, -0.14),
            scale=0.038,
            fg=(0.35, 1.0, 0.65, 0.95),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        # Bottom controls bar
        self.hint_text = OnscreenText(
            text="移動: 操舵  |  左長押し: ブースト  |  右クリック: スルー",
            pos=(0, -0.89),
            scale=0.032,
            fg=(0.72, 0.84, 0.92, 0.85),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=font,
            parent=self.root2d,
            mayChange=True,
        )

        self.set_visible(False)

    def _build_horizon_lines(self):
        ls = LineSegs("horizon_lines")
        ls.set_thickness(1.5)
        ls.set_color(0.35, 0.90, 0.95, 0.50)
        # Main horizon wings
        ls.move_to(-0.36, 0, 0)
        ls.draw_to(-0.14, 0, 0)
        ls.move_to(0.14, 0, 0)
        ls.draw_to(0.36, 0, 0)
        # Pitch ladder bars
        for z_off in (-0.16, 0.16):
            ls.move_to(-0.12, 0, z_off)
            ls.draw_to(-0.06, 0, z_off)
            ls.move_to(0.06, 0, z_off)
            ls.draw_to(0.12, 0, z_off)
        np = self.horizon_np.attach_new_node(ls.create())
        np.set_transparency(TransparencyAttrib.M_alpha)

    def _build_reticle(self):
        ls = LineSegs("reticle")
        ls.set_thickness(2.0)
        ls.set_color(0.45, 0.98, 0.82, 0.85)
        # Center ring/cross
        r = 0.03
        ls.move_to(-r, 0, 0)
        ls.draw_to(-0.01, 0, 0)
        ls.move_to(0.01, 0, 0)
        ls.draw_to(r, 0, 0)
        ls.move_to(0, 0, -r)
        ls.draw_to(0, 0, -0.01)
        ls.move_to(0, 0, 0.01)
        ls.draw_to(0, 0, r)
        np = self.root2d.attach_new_node(ls.create())
        np.set_transparency(TransparencyAttrib.M_alpha)

        # Mouse steer cursor indicator
        ls_cur = LineSegs("mouse_dot")
        ls_cur.set_thickness(2.5)
        ls_cur.set_color(1.0, 0.92, 0.35, 0.90)
        d = 0.018
        ls_cur.move_to(-d, 0, 0)
        ls_cur.draw_to(0, 0, d)
        ls_cur.draw_to(d, 0, 0)
        ls_cur.draw_to(0, 0, -d)
        ls_cur.draw_to(-d, 0, 0)
        self.cursor_dot = self.root2d.attach_new_node(ls_cur.create())
        self.cursor_dot.set_transparency(TransparencyAttrib.M_alpha)

    def _build_target_bracket(self):
        ls = LineSegs("target_box")
        ls.set_thickness(2.0)
        ls.set_color(0.22, 0.98, 0.48, 0.92)
        s = 0.068
        k = 0.028
        for sx in (-1, 1):
            for sz in (-1, 1):
                ls.move_to(sx * s, 0, sz * (s - k))
                ls.draw_to(sx * s, 0, sz * s)
                ls.draw_to(sx * (s - k), 0, sz * s)
        np = self.target_bracket.attach_new_node(ls.create())
        np.set_transparency(TransparencyAttrib.M_alpha)

        # Horizontal green scan sweep line across the aircraft
        sw = LineSegs("scan_sweep")
        sw.set_thickness(1.8)
        sw.set_color(0.35, 1.0, 0.55, 0.82)
        sw.move_to(-0.075, 0, 0)
        sw.draw_to(0.075, 0, 0)
        self.scan_sweep_line = self.target_bracket.attach_new_node(sw.create())
        self.scan_sweep_line.set_transparency(TransparencyAttrib.M_alpha)

    def _build_on_plane_scan_markers(self):
        """Create compact green scan reticles projected directly onto the 3D airplane parts."""
        for pid in HIT_PART_SPECS:
            node = self.root2d.attach_new_node(f"scan_part_{pid}")
            ls = LineSegs(f"scan_ret_{pid}")
            ls.set_thickness(1.6)
            ls.set_color(0.22, 1.0, 0.46, 0.88)
            r = 0.017
            ls.move_to(-r, 0, 0)
            ls.draw_to(0, 0, r)
            ls.draw_to(r, 0, 0)
            ls.draw_to(0, 0, -r)
            ls.draw_to(-r, 0, 0)
            # Tiny outer ticks
            ls.move_to(-r * 1.4, 0, 0)
            ls.draw_to(-r * 0.9, 0, 0)
            ls.move_to(r * 0.9, 0, 0)
            ls.draw_to(r * 1.4, 0, 0)
            ret = node.attach_new_node(ls.create())
            ret.set_transparency(TransparencyAttrib.M_alpha)
            node.hide()
            self.scan_markers[pid] = node

    def set_visible(self, visible: bool):
        if visible:
            self.root2d.show()
            self.mask_card.show()
            self.fx_card.show()
        else:
            self.root2d.hide()
            self.mask_card.hide()
            self.fx_card.hide()
            self.crack_card.hide()

    def set_crash_glitch(self, intensity: float, status_msg: str = ""):
        """Show shattered goggle glass & impact glitch during crash sequence."""
        a = max(0.0, min(1.0, intensity))
        if a <= 0.02:
            self.crack_card.hide()
            return
        self.mask_card.show()
        self.fx_card.show()
        self.crack_card.show()
        self.crack_card.set_color_scale(1.0, 0.85, 0.85, a)
        self.fx_card.set_color(1.0, 0.24, 0.10, a * 0.42)
        if status_msg:
            self.root2d.show()
            self.alert_text.setText(status_msg)

    def set_goggle_don_progress(self, progress: float, status_msg: str = ""):
        """Animate VR goggle mask closing onto eyes (0.0 open -> 1.0 fitted)."""
        p = max(0.0, min(1.0, progress))
        self.mask_card.show()
        self.fx_card.show()
        scale = 1.95 - 0.95 * (p * p * (3.0 - 2.0 * p))
        self.mask_card.set_scale(scale)
        self.mask_card.set_color_scale(1, 1, 1, min(1.0, 0.25 + p * 0.75))
        if p > 0.60:
            self.root2d.show()
            self.root2d.set_color_scale(1, 1, 1, (p - 0.60) / 0.40)
            self.alert_text.setText(status_msg)
        else:
            self.root2d.hide()

    def reset_goggle_scale(self):
        self.mask_card.set_scale(1.0)
        self.mask_card.set_color_scale(1, 1, 1, 1)
        self.root2d.set_color_scale(1, 1, 1, 1)

    def update(
        self,
        state: FlightState,
        bird: BirdSpec,
        bomb_load: BombLoadSpec,
        battery_cap: BatteryCapSpec,
        target: PlaneTarget,
        target_np: NodePath,
        mouse_norm: tuple[float, float],
        alert_msg: str = "",
        aimed_part: HitPartSpec | None = None,
    ):
        # Horizon attitude
        self.horizon_np.set_r(-state.roll_deg)
        self.horizon_np.set_z(max(-0.35, min(0.35, -state.pitch_deg * 0.006)))

        # Mouse steer guide dot
        aspect = self.base.getAspectRatio()
        self.cursor_dot.set_pos(mouse_norm[0] * aspect * 0.65, 0, mouse_norm[1] * 0.65)

        # Top telemetry
        desc = rating_description(state.rating_score)
        rec_tag = " ★新記録!" if state.new_record else ""
        self.top_text.setText(
            f"HIGH SCORE: {state.high_score:,} pt{rec_tag}  |  評価: {desc} [{state.rating_score:.0f}]\n"
            f"墜落: {state.crashes}  不時着: {state.emergency_landings}  スルー: {state.skipped_planes}"
        )

        # Target details
        dx = target.pos[0] - state.pos[0]
        dy = target.pos[1] - state.pos[1]
        dz = target.pos[2] - state.pos[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        self.target_info_text.setText(
            f"#{target.wave_index} {target.size.name_jp} ({target.passengers}名)\n"
            f"高度 {target.altitude_m:.0f}m / 距離 {dist:.0f}m\n"
            f"地形: {target.terrain.name_jp} (x{target.terrain.score_multiplier:.2f})\n"
            f"天候: {target.weather.name_jp} (x{target.weather.score_multiplier:.2f})"
        )

        # Project target 3D point to 2D goggle bracket + green scan sweep
        self.scan_phase += 0.14
        self.scan_sweep_line.set_z(math.sin(self.scan_phase) * 0.058)

        p_cam = self.base.cam.get_relative_point(self.base.render, target_np.get_pos())
        p2d = Point2()
        if p_cam.get_y() > 1.0 and self.base.camLens.project(p_cam, p2d):
            bx = max(-1.18, min(1.18, p2d.get_x() * aspect))
            bz = max(-0.78, min(0.78, p2d.get_y()))
            self.target_bracket.set_pos(bx, 0, bz)
            # Scale scan box slightly as plane gets closer
            box_scale = max(0.85, min(2.4, 140.0 / max(40.0, dist)))
            self.target_bracket.set_scale(box_scale)
            self.target_dist_text.setPos(bx, bz + 0.075 * box_scale + 0.025)
            self.target_dist_text.setText(f"{dist:.0f}m")
            self.scan_sweep_line.show()
        else:
            ang_x = max(-1.0, min(1.0, p_cam.get_x() / max(1.0, abs(p_cam.get_y()))))
            ang_z = max(-1.0, min(1.0, p_cam.get_z() / max(1.0, abs(p_cam.get_y()))))
            bx = ang_x * 1.15
            bz = ang_z * 0.72
            self.target_bracket.set_pos(bx, 0, bz)
            self.target_bracket.set_scale(1.0)
            self.target_dist_text.setPos(bx, bz - 0.095)
            self.target_dist_text.setText(f"◀ {dist:.0f}m ▶")
            self.scan_sweep_line.hide()

        # Project green scan reticles directly onto the 3D aircraft parts!
        aimed_id = aimed_part.id if aimed_part is not None else None
        for pid, spec in HIT_PART_SPECS.items():
            marker = self.scan_markers[pid]
            if dist > 280.0:
                marker.hide()
                continue
            wx, wy, wz = plane_local_to_world(spec.center, target)
            part_cam = self.base.cam.get_relative_point(self.base.render, Point3(wx, wy, wz))
            pp2d = Point2()
            if part_cam.get_y() > 2.0 and self.base.camLens.project(part_cam, pp2d):
                sx = pp2d.get_x() * aspect
                sz = pp2d.get_y()
                if abs(sx) <= 1.18 and abs(sz) <= 0.78:
                    marker.set_pos(sx, 0, sz)
                    if pid == aimed_id:
                        marker.set_scale(1.65)
                        marker.set_color(0.45, 1.0, 0.35, 1.0)
                    else:
                        marker.set_scale(0.95)
                        marker.set_color(0.18, 0.92, 0.45, 0.68)
                    marker.show()
                    continue
            marker.hide()

        # Compact green scan readout right below crosshair (no screen-blocking box!)
        outcome, est_power, req_power = estimate_live_strike_prediction(
            target=target,
            bomb_load=bomb_load,
            bird_speed=state.speed,
            aimed_part=aimed_part,
        )
        if aimed_part is not None:
            tag = "墜落可能" if outcome == "CRASH" else "不時着注意"
            col = (0.32, 1.0, 0.56, 0.98) if outcome == "CRASH" else (1.0, 0.80, 0.25, 0.98)
            self.aim_part_text.setFg(col)
            self.aim_part_text.setText(
                f"照準: {aimed_part.name_jp}  [{tag} {est_power:.0f}/{req_power:.0f}]"
            )
        else:
            self.aim_part_text.setFg((0.28, 0.96, 0.50, 0.88))
            self.aim_part_text.setText(f"スキャン中...  必要破壊力 {req_power:.0f}")

        # Battery gauge
        bat_ratio = max(0.0, min(1.0, state.battery / max(1.0, state.max_battery)))
        self.battery_fill["frameSize"] = (-0.025, 0.025, 0.0, 0.60 * bat_ratio)
        if bat_ratio < 0.22:
            self.battery_fill["frameColor"] = (1.0, 0.22, 0.18, 0.95)
        elif bat_ratio < 0.50:
            self.battery_fill["frameColor"] = (1.0, 0.76, 0.20, 0.92)
        else:
            self.battery_fill["frameColor"] = (0.20, 0.92, 0.56, 0.90)

        drain = compute_energy_drain_rate(bird, bomb_load, state.is_boosting)
        boost_tag = " [BOOST]" if state.is_boosting else ""
        self.battery_label.setText(
            f"BATTERY\n{state.battery:.1f} / {state.max_battery:.0f} Wh\n"
            f"-{drain:.1f} Wh/s{boost_tag}"
        )

        # Durability & speed gauge
        dur_ratio = max(0.0, min(1.0, state.durability / max(1.0, state.max_durability)))
        self.durability_fill["frameSize"] = (-0.025, 0.025, 0.0, 0.60 * dur_ratio)
        if dur_ratio < 0.30:
            self.durability_fill["frameColor"] = (1.0, 0.24, 0.20, 0.95)
        else:
            self.durability_fill["frameColor"] = (0.35, 0.78, 1.0, 0.90)

        self.flight_label.setText(
            f"機体耐久: {state.durability:.0f}%\n"
            f"速度: {state.speed:.0f} m/s\n"
            f"高度: {state.pos[2]:.0f} m"
        )

        # Alert & visor FX flash
        if alert_msg:
            self.alert_text.setText(alert_msg)
        elif bat_ratio < 0.20:
            self.alert_text.setText("⚠ バッテリー残量低下 ⚠")
        else:
            self.alert_text.setText("")

        if state.turbulence_shake > 0.15:
            self.fx_card.set_color(1.0, 0.25, 0.12, min(0.32, state.turbulence_shake * 0.16))
        elif state.is_boosting:
            self.fx_card.set_color(0.20, 0.75, 1.0, 0.09)
        else:
            self.fx_card.set_color(0.0, 0.0, 0.0, 0.0)


class AircraftAnalysisWidget:
    """Top-down 7-part aircraft schematic diagram highlighting the exact struck zone."""

    PART_BOXES: dict[HitPartId, tuple[float, float, float, float]] = {
        # (left, right, bottom, top) relative to diagram center
        "WINDSHIELD": (-0.042, 0.042, 0.23, 0.32),
        "FUSELAGE": (-0.048, 0.048, -0.22, 0.22),
        "LEFT_WING": (-0.34, -0.055, -0.06, 0.09),
        "RIGHT_WING": (0.055, 0.34, -0.06, 0.09),
        "LEFT_ENGINE": (-0.21, -0.13, -0.03, 0.07),
        "RIGHT_ENGINE": (0.13, 0.21, -0.03, 0.07),
        "TAIL": (-0.14, 0.14, -0.32, -0.23),
    }

    PART_LABELS: list[tuple[HitPartId, tuple[float, float], int]] = [
        ("WINDSHIELD", (0.0, 0.355), TextNode.ACenter),
        ("FUSELAGE", (0.0, 0.13), TextNode.ACenter),
        ("LEFT_WING", (-0.35, 0.125), TextNode.ALeft),
        ("RIGHT_WING", (0.35, 0.125), TextNode.ARight),
        ("LEFT_ENGINE", (-0.17, -0.10), TextNode.ACenter),
        ("RIGHT_ENGINE", (0.17, -0.10), TextNode.ACenter),
        ("TAIL", (0.0, -0.365), TextNode.ACenter),
    ]

    def __init__(
        self,
        parent,
        font,
        hit_part_id: HitPartId | None,
        center_x: float,
        center_z: float,
        scale: float = 1.0,
        live_mode: bool = False,
    ):
        self.root = parent.attach_new_node("aircraft_analysis_diagram")
        self.root.set_pos(center_x, 0, center_z)
        self.root.set_scale(scale)
        self.live_mode = live_mode
        self.part_frames: dict[HitPartId, DirectFrame] = {}
        self.part_labels: dict[HitPartId, OnscreenText] = {}
        self.outline_np: NodePath | None = None

        # Blueprint frame with crisp border
        make_ui_panel(
            self.root,
            left=-0.42,
            right=0.42,
            bottom=-0.52,
            top=0.46,
            fill_rgba=(0.03, 0.07, 0.13, 0.92),
            border_rgba=(0.24, 0.78, 0.96, 0.85),
            accent_rgba=(0.28, 0.90, 1.0, 0.95),
        )

        title = "機体スキャン" if live_mode else "機体部位スキャン"
        OnscreenText(
            text=title,
            pos=(0, 0.405),
            scale=0.046 if live_mode else 0.036,
            fg=(0.45, 0.92, 1.0, 1.0),
            align=TextNode.ACenter,
            font=font,
            parent=self.root,
        )

        # Blueprint grid lines
        ls = LineSegs("scan_grid")
        ls.set_color(0.14, 0.34, 0.46, 0.45)
        for gx in (-0.30, -0.15, 0.0, 0.15, 0.30):
            ls.move_to(gx, 0, -0.36)
            ls.draw_to(gx, 0, 0.36)
        for gz in (-0.30, -0.15, 0.0, 0.15, 0.30):
            ls.move_to(-0.36, 0, gz)
            ls.draw_to(0.36, 0, gz)
        grid_np = self.root.attach_new_node(ls.create())
        grid_np.set_transparency(TransparencyAttrib.M_alpha)

        # Render each of the 7 hit zones
        for pid, (l, r, b, t) in self.PART_BOXES.items():
            frame = DirectFrame(
                frameColor=(0.14, 0.28, 0.40, 0.82),
                frameSize=(l, r, b, t),
                parent=self.root,
            )
            self.part_frames[pid] = frame

        # Part labels
        for pid, (lx, lz), align in self.PART_LABELS:
            spec = HIT_PART_SPECS[pid]
            lbl = OnscreenText(
                text=spec.name_jp,
                pos=(lx, lz),
                scale=0.035 if live_mode else 0.025,
                fg=(0.70, 0.86, 0.96, 0.88),
                shadow=(0, 0, 0, 0.95),
                align=align,
                font=font,
                parent=self.root,
                mayChange=True,
            )
            self.part_labels[pid] = lbl

        self.footer_text = OnscreenText(
            text="",
            pos=(0, -0.465),
            scale=0.042 if live_mode else 0.029,
            fg=(1.0, 0.65, 0.35, 1.0),
            align=TextNode.ACenter,
            font=font,
            parent=self.root,
            mayChange=True,
        )

        self.set_highlighted_part(hit_part_id)

    def set_highlighted_part(
        self,
        hit_part_id: HitPartId | None,
        footer_override: str | None = None,
        footer_color: tuple[float, float, float, float] | None = None,
    ):
        for pid, frame in self.part_frames.items():
            is_hit = pid == hit_part_id
            if is_hit:
                frame["frameColor"] = (0.98, 0.32, 0.16, 0.95)
            elif pid in ("LEFT_ENGINE", "RIGHT_ENGINE"):
                frame["frameColor"] = (0.24, 0.42, 0.56, 0.85)
            else:
                frame["frameColor"] = (0.14, 0.28, 0.40, 0.82)

        for pid, lbl in self.part_labels.items():
            spec = HIT_PART_SPECS[pid]
            if pid == hit_part_id:
                tag = "LOCK" if self.live_mode else "HIT"
                lbl.setText(f"▶{spec.name_jp}[{tag}]")
                lbl.setFg((1.0, 0.92, 0.30, 1.0))
            else:
                lbl.setText(spec.name_jp)
                lbl.setFg((0.70, 0.86, 0.96, 0.88))

        if self.outline_np is not None:
            self.outline_np.removeNode()
            self.outline_np = None

        if hit_part_id is not None:
            hl, hr, hb, ht = self.PART_BOXES[hit_part_id]
            r_ls = LineSegs("hit_outline")
            r_ls.set_thickness(2.6)
            r_ls.set_color(1.0, 0.92, 0.25, 1.0)
            pad = 0.015
            r_ls.move_to(hl - pad, 0, hb - pad)
            r_ls.draw_to(hr + pad, 0, hb - pad)
            r_ls.draw_to(hr + pad, 0, ht + pad)
            r_ls.draw_to(hl - pad, 0, ht + pad)
            r_ls.draw_to(hl - pad, 0, hb - pad)
            self.outline_np = self.root.attach_new_node(r_ls.create())

        if footer_override is not None:
            self.footer_text.setText(footer_override)
            if footer_color is not None:
                self.footer_text.setFg(footer_color)
        elif hit_part_id is not None:
            hit_spec = HIT_PART_SPECS[hit_part_id]
            self.footer_text.setText(
                f"命中: {hit_spec.name_jp}  (威力+{hit_spec.crash_bonus:.0f} / x{hit_spec.score_multiplier:.2f})"
            )
            self.footer_text.setFg((1.0, 0.65, 0.35, 1.0))
