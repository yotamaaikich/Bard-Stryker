"""VR Goggle HUD overlay & Japanese font utilities for Bird Striker."""

from __future__ import annotations

import os
from panda3d.core import (
    CardMaker,
    Filename,
    LineSegs,
    NodePath,
    Point2,
    Point3,
    TextNode,
    TransparencyAttrib,
)
from direct.gui.DirectGui import DirectFrame
from direct.gui.OnscreenText import OnscreenText

from game_logic import (
    BatteryCapSpec,
    BirdSpec,
    BombLoadSpec,
    FlightState,
    HitPartSpec,
    PlaneTarget,
    compute_energy_drain_rate,
    rating_description,
    rating_grade_from_score,
)
from scene_builders import build_goggle_vignette_texture


FONT_CANDIDATES = [
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
]


def load_jp_font(loader):
    """Load a crisp Japanese TrueType/TTC font on Windows if available."""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            panda_path = Filename.fromOsSpecific(path).getFullpath()
            font = loader.loadFont(panda_path, pixelsPerUnit=44, okMissing=True)
            if font is not None:
                if hasattr(font, "setPageSize"):
                    font.setPageSize(512, 512)
                return font
    return None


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

        # Artificial horizon node
        self.horizon_np = self.root2d.attach_new_node("horizon")
        self._build_horizon_lines()

        # Center crosshair + virtual mouse stick dot
        self._build_reticle()

        # Target 2D bracket
        self.target_bracket = self.root2d.attach_new_node("target_bracket")
        self._build_target_bracket()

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

        # Target distance label attached to bracket
        self.target_dist_text = OnscreenText(
            text="",
            pos=(0, -0.095),
            scale=0.034,
            fg=(1.0, 0.42, 0.28, 0.95),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=font,
            parent=self.target_bracket,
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
            pos=(0, 0.42),
            scale=0.048,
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
            text="マウス移動: 滑空操舵  |  左クリック長押し: ブースト(電力消費)  |  右クリック: 次の飛行機へスルー",
            pos=(0, -0.89),
            scale=0.033,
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
        ls.set_thickness(2.2)
        ls.set_color(1.0, 0.34, 0.24, 0.92)
        s = 0.055
        k = 0.025
        for sx in (-1, 1):
            for sz in (-1, 1):
                ls.move_to(sx * s, 0, sz * (s - k))
                ls.draw_to(sx * s, 0, sz * s)
                ls.draw_to(sx * (s - k), 0, sz * s)
        np = self.target_bracket.attach_new_node(ls.create())
        np.set_transparency(TransparencyAttrib.M_alpha)

    def set_visible(self, visible: bool):
        if visible:
            self.root2d.show()
            self.mask_card.show()
            self.fx_card.show()
        else:
            self.root2d.hide()
            self.mask_card.hide()
            self.fx_card.hide()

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
            f"HIGH SCORE: {state.high_score:,} pt{rec_tag}   |   今回最高: {state.run_best_score:,} pt\n"
            f"評価: {desc} [{state.rating_score:.0f}/100]   |   "
            f"墜落: {state.crashes}  不時着: {state.emergency_landings}  スルー: {state.skipped_planes}"
        )

        # Target details
        dx = target.pos[0] - state.pos[0]
        dy = target.pos[1] - state.pos[1]
        dz = target.pos[2] - state.pos[2]
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        self.target_info_text.setText(
            f"TARGET #{target.wave_index} [正面接近]\n"
            f"{target.size.name_jp} ({target.passengers}名)\n"
            f"高度: {target.altitude_m:.0f}m  距離: {dist:.0f}m\n"
            f"地形: {target.terrain.name_jp} (x{target.terrain.score_multiplier:.2f})\n"
            f"天候: {target.weather.name_jp} (x{target.weather.score_multiplier:.2f})"
        )

        if aimed_part is not None:
            self.aim_part_text.setText(
                f"照準部位: {aimed_part.name_jp} (威力+{aimed_part.crash_bonus:.0f} / x{aimed_part.score_multiplier:.2f})"
            )
        else:
            self.aim_part_text.setText("")

        # Project target 3D point to 2D goggle bracket
        p_cam = self.base.cam.get_relative_point(self.base.render, target_np.get_pos())
        p2d = Point2()
        if p_cam.get_y() > 1.0 and self.base.camLens.project(p_cam, p2d):
            bx = max(-1.18, min(1.18, p2d.get_x() * aspect))
            bz = max(-0.78, min(0.78, p2d.get_y()))
            self.target_bracket.set_pos(bx, 0, bz)
            self.target_dist_text.setText(f"{dist:.0f}m")
        else:
            # Clamp to screen edge toward direction
            ang_x = max(-1.0, min(1.0, p_cam.get_x() / max(1.0, abs(p_cam.get_y()))))
            ang_z = max(-1.0, min(1.0, p_cam.get_z() / max(1.0, abs(p_cam.get_y()))))
            self.target_bracket.set_pos(ang_x * 1.15, 0, ang_z * 0.72)
            self.target_dist_text.setText(f"◀ {dist:.0f}m ▶")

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
            self.alert_text.setText("⚠ BATTERY CRITICAL - バッテリー残量低下 ⚠")
        else:
            self.alert_text.setText("")

        if state.turbulence_shake > 0.15:
            self.fx_card.set_color(1.0, 0.25, 0.12, min(0.32, state.turbulence_shake * 0.16))
        elif state.is_boosting:
            self.fx_card.set_color(0.20, 0.75, 1.0, 0.09)
        else:
            self.fx_card.set_color(0.0, 0.0, 0.0, 0.0)
