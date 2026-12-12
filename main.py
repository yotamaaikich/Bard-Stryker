"""Bird Striker (バードストライカー) - Panda3D Mouse-Only VR-Goggle Flight Game."""

from __future__ import annotations

import json
import math
import os
import random
import sys

from direct.gui.DirectGui import DGG, DirectButton, DirectFrame
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    LineSegs,
    NodePath,
    PointLight,
    TextNode,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
)

try:
    import simplepbr
except ImportError:  # pragma: no cover - optional PBR fallback
    simplepbr = None

from game_logic import (
    BATTERY_CAP_SPECS,
    BIRD_SPECS,
    BOMB_LOAD_SPECS,
    HIT_PART_SPECS,
    BatteryCapSpec,
    BirdSpec,
    BombLoadSpec,
    FlightState,
    HitPartSpec,
    PlaneTarget,
    StrikeResult,
    apply_wake_turbulence,
    check_segment_plane_hit,
    compute_energy_drain_rate,
    evaluate_strike,
    generate_plane_target,
    predict_aimed_part,
    rating_description,
    rating_grade_from_score,
    step_elytra_physics,
)
from hud_overlay import (
    AircraftAnalysisWidget,
    GoggleHUD,
    load_jp_font,
    make_arcade_outer_frame,
    make_chamfered_button_bg,
    make_chamfered_panel,
    make_cyan_bar_strip,
    make_segmented_stat_bar,
    make_stat_bar,
    make_ui_panel,
)
from scene_builders import (
    ExplosionEffect,
    animate_bird_wing_flap,
    apply_weather_atmosphere,
    build_cloud_layer,
    build_cockpit_bird_frame,
    build_control_room,
    build_mechanical_bird,
    build_passenger_plane,
    build_terrain_patch,
)


class BirdStrikerApp(ShowBase):
    """Main Panda3D application for Bird Striker."""

    def __init__(self, window_type: str | None = None, highscore_path: str | None = None):
        super().__init__(windowType=window_type)
        self.disableMouse()

        props = WindowProperties()
        props.setTitle("バードストライカー / BIRD STRIKER (Panda3D)")
        if self.win is not None and window_type != "offscreen":
            props.setSize(1280, 720)
            self.win.requestProperties(props)

        self.font = load_jp_font(self.loader)
        self.rng = random.Random()
        self.highscore_path = highscore_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "highscore.json"
        )
        self.high_scores = self._load_high_scores()

        # Player hangar selections
        self.bird_idx = 0
        self.bomb_idx = 1
        self.battery_idx = 1
        self.invert_y = False
        self.hangar_step = 0  # 0: Game Intro, 1: Bird, 2: Bombs, 3: Battery Cap, 4: Confirm & Launch

        # Runtime state
        self.mode = "HANGAR"  # HANGAR | GOGGLE_TRANSITION | FLIGHT | IMPACT_SEQUENCE | STRIKE_RESULT | GAME_OVER
        self.state = FlightState()
        self.target: PlaneTarget | None = None
        self.wave_index = 0
        self.is_boosting = False
        self.alert_msg = ""
        self.alert_timer = 0.0
        self.transition_t = 0.0
        self.transition_duration = 1.65
        self.impact_t = 0.0
        self.impact_duration = 2.6
        self.impact_origin_pos = [0.0, 0.0, 220.0]
        self.impact_plane_hpr = [0.0, 0.0, 0.0]
        self.pending_result: StrikeResult | None = None
        self.pending_prev_rating = 65.0
        self.pending_is_new_record = False
        self.calc_t = 0.0
        self.calc_duration = 3.2
        self.calc_text_np: OnscreenText | None = None
        self.calc_total_np: OnscreenText | None = None
        self.eval_bar_fill: DirectFrame | None = None
        self.eval_label_np: OnscreenText | None = None
        self.result_action_btn: DirectButton | None = None
        self.terrain_anchor = [0.0, 0.0]

        # 3D nodes
        self.room_root: NodePath | None = None
        self.room_head_np: NodePath | None = None
        self.room_bird_np: NodePath | None = None
        self.chase_bird_np: NodePath | None = None
        self.explosion_fx: ExplosionEffect | None = None
        self.world_root = self.render.attach_new_node("world_root")
        self.terrain_np: NodePath | None = None
        self.cloud_np: NodePath | None = None
        self.target_np: NodePath | None = None
        self.cockpit_np: NodePath | None = None
        self.rain_np: NodePath | None = None
        self.current_fog = None

        self._setup_lighting(window_type=window_type)
        self.hud = GoggleHUD(self, self.font)

        # UI containers
        self.hangar_ui = self.aspect2d.attach_new_node("hangar_ui")
        self.result_ui = self.aspect2d.attach_new_node("result_ui")
        self.gameover_ui = self.aspect2d.attach_new_node("gameover_ui")

        self._build_hangar_ui()
        self._bind_mouse_events()
        self.enter_hangar()

        self.taskMgr.add(self._update_task, "bird_striker_update")

    def _load_high_scores(self) -> dict[str, int]:
        scores = {b.id: 0 for b in BIRD_SPECS}
        try:
            with open(self.highscore_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                by_bird = data.get("by_bird", {})
                if isinstance(by_bird, dict):
                    for b in BIRD_SPECS:
                        scores[b.id] = max(0, int(by_bird.get(b.id, 0)))
        except (OSError, ValueError, TypeError):
            pass
        return scores

    def _save_high_scores(self) -> None:
        try:
            with open(self.highscore_path, "w", encoding="utf-8") as f:
                json.dump({"by_bird": self.high_scores}, f, indent=2)
        except OSError:
            pass

    @property
    def current_high_score(self) -> int:
        return self.high_scores.get(self.selected_bird.id, 0)

    @property
    def selected_bird(self) -> BirdSpec:
        return BIRD_SPECS[self.bird_idx]

    @property
    def selected_bomb(self) -> BombLoadSpec:
        return BOMB_LOAD_SPECS[self.bomb_idx]

    @property
    def selected_battery(self) -> BatteryCapSpec:
        return BATTERY_CAP_SPECS[self.battery_idx]

    def _setup_lighting(self, window_type: str | None = None):
        if simplepbr is not None:
            simplepbr.init(
                use_normal_maps=True,
                use_emission_maps=True,
                use_occlusion_maps=True,
                enable_fog=True,
                max_lights=8,
                msaa_samples=0 if window_type == "offscreen" else 4,
                exposure=0.72,
            )

        amb = AmbientLight("ambient")
        amb.setColor(Vec4(0.14, 0.18, 0.25, 1.0))
        self.render.setLight(self.render.attachNewNode(amb))

        # Overhead cool-warm key light catching brushed armor & feather bevels
        sun = DirectionalLight("sun")
        sun.setColor(Vec4(2.1, 2.05, 1.98, 1.0))
        sun_np = self.render.attachNewNode(sun)
        sun_np.setHpr(34, -46, 0)
        self.render.setLight(sun_np)

        # Crisp blue-white rim backlight silhouetting wing edges & metallic crown
        rim = DirectionalLight("rim_light")
        rim.setColor(Vec4(1.3, 1.75, 2.6, 1.0))
        rim_np = self.render.attachNewNode(rim)
        rim_np.setHpr(-142, -18, 0)
        self.render.setLight(rim_np)

        # Cyan pedestal glow PointLight inside the Hangar reflecting off metallic bird belly & pistons
        ped_pl = PointLight("pedestal_cyan_glow")
        ped_pl.setColor(Vec4(0.55, 1.9, 3.0, 1.0))
        ped_pl.setAttenuation(Vec3(1.0, 0.18, 0.08))
        ped_np = self.render.attachNewNode(ped_pl)
        ped_np.setPos(0.8, 5.1, 1.55)
        self.render.setLight(ped_np)

    def _bind_mouse_events(self):
        self.accept("mouse1", self._on_left_down)
        self.accept("mouse1-up", self._on_left_up)
        self.accept("mouse3", self._on_right_down)

    def _on_left_down(self):
        if self.mode == "FLIGHT":
            self.is_boosting = True
        elif self.mode == "IMPACT_SEQUENCE":
            self._finish_impact_sequence()

    def _on_left_up(self):
        self.is_boosting = False

    def _on_right_down(self):
        if self.mode == "FLIGHT" and self.target is not None:
            self._skip_current_target(manual_skip=True)

    # ------------------------------------------------------------------
    # Hangar / Start Title & Horizontal Arcade Setup UI (Mouse-only)
    # ------------------------------------------------------------------
    def _build_hangar_ui(self):
        aspect = self.getAspectRatio()

        # --- Shared Setup Chrome (Steps 1-4: 3-column Bird Select / Loadout layout) ---
        self.setup_chrome = self.hangar_ui.attach_new_node("setup_chrome")
        make_arcade_outer_frame(self.setup_chrome, aspect=aspect)

        OnscreenText(
            text="BIRD STRIKER",
            pos=(-1.56, 0.81),
            scale=0.068,
            fg=(0.98, 0.99, 1.0, 1.0),
            shadow=(0.08, 0.45, 0.72, 0.95),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.setup_chrome,
        )
        self.step_title = OnscreenText(
            text="",
            pos=(-1.56, 0.73),
            scale=0.030,
            fg=(0.56, 0.92, 1.0, 0.96),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.setup_chrome,
            mayChange=True,
        )
        self.step_banner = OnscreenText(
            text="",
            pos=(0.0, 0.82),
            scale=0.032,
            fg=(0.68, 0.90, 1.0, 0.92),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.setup_chrome,
            mayChange=True,
        )

        # Top-Right TOP RECORD badge on Steps 1-4
        make_chamfered_panel(
            self.setup_chrome,
            left=0.92,
            right=1.56,
            bottom=0.76,
            top=0.88,
            chamfer=0.020,
            fill_rgba=(0.02, 0.08, 0.16, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
        )
        OnscreenText(
            text="■ TOP RECORD",
            pos=(0.96, 0.835),
            scale=0.022,
            fg=(0.64, 0.88, 1.0, 0.90),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.setup_chrome,
        )
        self.setup_hs_text = OnscreenText(
            text="0 pt",
            pos=(1.52, 0.785),
            scale=0.040,
            fg=(0.98, 1.0, 1.0, 1.0),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ARight,
            font=self.font,
            parent=self.setup_chrome,
            mayChange=True,
        )

        # Bottom Left "戻る" + Bottom Right glowing "次へ / 出撃" chamfered buttons
        make_chamfered_button_bg(
            self.setup_chrome,
            left=-1.52,
            right=-0.92,
            bottom=-0.84,
            top=-0.70,
            chamfer=0.028,
            fill_rgba=(0.04, 0.12, 0.22, 0.88),
            border_rgba=(0.28, 0.76, 0.96, 0.82),
        )
        self.back_btn = DirectButton(
            text="<<   戻る",
            text_scale=0.036,
            text_font=self.font,
            text_fg=(0.88, 0.96, 1.0, 0.98),
            text_pos=(0, -0.010),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.30, 0.30, -0.070, 0.070),
            pos=(-1.22, 0, -0.77),
            command=self._prev_hangar_step,
            parent=self.setup_chrome,
        )

        make_chamfered_button_bg(
            self.setup_chrome,
            left=0.80,
            right=1.54,
            bottom=-0.84,
            top=-0.70,
            chamfer=0.030,
            fill_rgba=(0.08, 0.42, 0.62, 0.92),
            border_rgba=(0.45, 0.96, 1.0, 0.98),
        )
        self.next_btn = DirectButton(
            text="次へ決定  >>",
            text_scale=0.040,
            text_font=self.font,
            text_fg=(0.98, 1.0, 1.0, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.37, 0.37, -0.070, 0.070),
            pos=(1.17, 0, -0.77),
            command=self._next_hangar_step,
            parent=self.setup_chrome,
        )

        self.step_frames = [self.hangar_ui.attach_new_node(f"hangar_step_{i}") for i in range(5)]

        # --- Step 0: Chamfered Title Screen (inspired by reference layout) ---
        DirectFrame(
            frameColor=(0.01, 0.04, 0.09, 0.32),
            frameSize=(-2.0, 2.0, -1.0, 1.0),
            parent=self.step_frames[0],
        )
        make_arcade_outer_frame(self.step_frames[0], aspect=aspect)

        # Diagonal ///// corner accent ticks on Title screen
        t_ticks = LineSegs("title_ticks")
        t_ticks.set_thickness(2.6)
        t_ticks.set_color(0.32, 0.88, 1.0, 0.78)
        for ti in range(5):
            tx = -1.48 + ti * 0.034
            t_ticks.move_to(tx, 0, 0.855)
            t_ticks.draw_to(tx + 0.022, 0, 0.895)
            bx = 1.32 + ti * 0.034
            t_ticks.move_to(bx, 0, -0.895)
            t_ticks.draw_to(bx + 0.022, 0, -0.855)
        self.step_frames[0].attach_new_node(t_ticks.create()).set_transparency(TransparencyAttrib.M_alpha)

        # Top-Right Chamfered TOP RECORD badge
        make_chamfered_panel(
            self.step_frames[0],
            left=0.88,
            right=1.56,
            bottom=0.77,
            top=0.88,
            chamfer=0.020,
            fill_rgba=(0.02, 0.08, 0.16, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
        )
        OnscreenText(
            text="■ TOP RECORD:",
            pos=(0.92, 0.812),
            scale=0.025,
            fg=(0.68, 0.90, 1.0, 0.92),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.step_frames[0],
        )
        self.intro_hs_text = OnscreenText(
            text="",
            pos=(1.52, 0.808),
            scale=0.038,
            fg=(0.98, 0.99, 1.0, 1.0),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ARight,
            font=self.font,
            parent=self.step_frames[0],
            mayChange=True,
        )

        # Centered Radar Ring + Wing Crest behind Title
        radar = LineSegs("title_radar")
        radar.set_thickness(1.5)
        radar.set_color(0.32, 0.80, 1.0, 0.36)
        cx_r, cz_r = 0.0, 0.56
        for rad in (0.24, 0.33):
            for seg in range(49):
                a = (seg / 48.0) * math.tau
                px = cx_r + math.cos(a) * rad
                pz = cz_r + math.sin(a) * rad
                if seg == 0:
                    radar.move_to(px, 0, pz)
                else:
                    radar.draw_to(px, 0, pz)
        for ang_deg in range(0, 360, 45):
            ar = math.radians(ang_deg)
            r0 = 0.21 if ang_deg % 90 == 0 else 0.30
            r1 = 0.39 if ang_deg % 90 == 0 else 0.35
            radar.move_to(cx_r + math.cos(ar) * r0, 0, cz_r + math.sin(ar) * r0)
            radar.draw_to(cx_r + math.cos(ar) * r1, 0, cz_r + math.sin(ar) * r1)
        self.step_frames[0].attach_new_node(radar.create()).set_transparency(TransparencyAttrib.M_alpha)

        OnscreenText(
            text="BIRD STRIKER",
            pos=(0, 0.53),
            scale=0.128,
            fg=(0.98, 0.99, 1.0, 1.0),
            shadow=(0.03, 0.14, 0.28, 0.98),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.step_frames[0],
        )
        div_ls = LineSegs("title_sub_lines")
        div_ls.set_thickness(1.8)
        div_ls.set_color(0.38, 0.88, 1.0, 0.82)
        div_ls.move_to(-0.52, 0, 0.46)
        div_ls.draw_to(-0.24, 0, 0.46)
        div_ls.move_to(0.24, 0, 0.46)
        div_ls.draw_to(0.52, 0, 0.46)
        self.step_frames[0].attach_new_node(div_ls.create()).set_transparency(TransparencyAttrib.M_alpha)
        OnscreenText(
            text="VR REMOTE INTERCEPT",
            pos=(0, 0.445),
            scale=0.028,
            fg=(0.74, 0.94, 1.0, 0.96),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.step_frames[0],
        )
        OnscreenText(
            text="VRで機械の鳥を遠隔操作し、上空の標的へ向かえ。",
            pos=(0, 0.365),
            scale=0.032,
            fg=(0.88, 0.95, 1.0, 0.95),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.step_frames[0],
        )

        # Primary Chamfered Glowing GAME START pill
        make_chamfered_button_bg(
            self.step_frames[0],
            left=-0.46,
            right=0.46,
            bottom=0.145,
            top=0.275,
            chamfer=0.034,
            fill_rgba=(0.08, 0.46, 0.68, 0.88),
            border_rgba=(0.48, 0.96, 1.0, 0.98),
        )
        self.start_tap_btn = DirectButton(
            text="G A M E   S T A R T",
            text_scale=0.048,
            text_font=self.font,
            text_fg=(0.98, 1.0, 1.0, 1.0),
            text_shadow=(0.04, 0.16, 0.30, 0.95),
            text_pos=(0, -0.014),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.46, 0.46, -0.065, 0.065),
            pos=(0, 0, 0.21),
            command=self._next_hangar_step,
            parent=self.step_frames[0],
        )

        # Sleek Centered Submenu Rows
        menu_items = [
            ("BIRD SELECT", 0.06, lambda: self._jump_to_step(1)),
            ("HOW TO PLAY", -0.04, self._toggle_intro_briefing),
            ("OPTIONS", -0.14, self._toggle_options_popup),
            ("RECORDS", -0.24, self._toggle_records_popup),
            ("EXIT", -0.34, self.userExit),
        ]
        m_ls = LineSegs("menu_dividers")
        m_ls.set_color(0.45, 0.84, 1.0, 0.35)
        for label, mz, cmd in menu_items:
            DirectButton(
                text=label,
                text_scale=0.034,
                text_font=self.font,
                text_fg=(0.90, 0.96, 1.0, 0.94),
                text_shadow=(0, 0, 0, 0.92),
                text_pos=(0, -0.010),
                relief=DGG.FLAT,
                frameColor=(0.0, 0.0, 0.0, 0.0),
                frameSize=(-0.28, 0.28, -0.040, 0.040),
                pos=(0, 0, mz),
                command=cmd,
                parent=self.step_frames[0],
            )
            m_ls.move_to(-0.24, 0, mz - 0.046)
            m_ls.draw_to(0.24, 0, mz - 0.046)
        self.step_frames[0].attach_new_node(m_ls.create()).set_transparency(TransparencyAttrib.M_alpha)

        # Left Chamfered HOW TO PLAY Popup Modal (initially hidden on Title or toggled!)
        self.intro_briefing_card = make_chamfered_panel(
            self.step_frames[0],
            left=-1.56,
            right=-0.72,
            bottom=-0.10,
            top=0.68,
            chamfer=0.028,
            fill_rgba=(0.02, 0.07, 0.14, 0.92),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="HOW TO PLAY",
            font=self.font,
            title_scale=0.032,
        )
        OnscreenText(
            text=(
                "VRゴーグルで機械の鳥を操り、\n"
                "正面から来る旅客機を撃墜せよ。\n\n"
                "・マウス移動　：滑空・旋回操舵\n"
                "・左クリック　：ブースト (電力消費)\n"
                "・右クリック　：スルー (乱気流注意)\n\n"
                "・急所命中　　：「墜落」ボーナス\n"
                "・威力不足　　：「不時着」評価低下\n\n"
                "※1突撃で機体は大破し、\n"
                "　リザルト後にタイトルへ戻ります。"
            ),
            pos=(-1.51, 0.52),
            scale=0.027,
            fg=(0.88, 0.95, 1.0, 0.96),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.intro_briefing_card,
        )
        self.intro_briefing_card.hide()

        # Right Chamfered RECORDS Popup
        self.records_popup = make_chamfered_panel(
            self.step_frames[0],
            left=0.72,
            right=1.56,
            bottom=0.08,
            top=0.68,
            chamfer=0.028,
            fill_rgba=(0.02, 0.07, 0.14, 0.92),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="機体別ハイスコア",
            font=self.font,
            title_scale=0.032,
        )
        self.records_popup_text = OnscreenText(
            text="",
            pos=(0.78, 0.50),
            scale=0.030,
            fg=(0.90, 0.97, 1.0, 0.96),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.records_popup,
            mayChange=True,
        )
        self.records_popup.hide()

        # Right Chamfered OPTIONS Popup
        self.options_popup = make_chamfered_panel(
            self.step_frames[0],
            left=0.72,
            right=1.56,
            bottom=0.28,
            top=0.68,
            chamfer=0.028,
            fill_rgba=(0.02, 0.07, 0.14, 0.92),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="OPTIONS",
            font=self.font,
            title_scale=0.032,
        )
        make_chamfered_button_bg(
            self.options_popup,
            left=0.80,
            right=1.48,
            bottom=0.38,
            top=0.50,
            chamfer=0.020,
            fill_rgba=(0.06, 0.24, 0.38, 0.92),
            border_rgba=(0.35, 0.88, 1.0, 0.90),
        )
        self.invert_btn = DirectButton(
            text="マウス上下反転: OFF",
            text_scale=0.032,
            text_font=self.font,
            text_fg=(0.95, 0.98, 1.0, 1.0),
            text_pos=(0, -0.009),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.34, 0.34, -0.060, 0.060),
            pos=(1.14, 0, 0.44),
            command=self._toggle_invert_y,
            parent=self.options_popup,
        )
        self.options_popup.hide()

        # --- Step 1: 3-Column Bird Select (Left Vertical List + Unobstructed Center 3D Bird + Right Spec Card) ---
        make_chamfered_panel(
            self.step_frames[1],
            left=-1.56,
            right=-0.72,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="機体選択 / BIRD SELECT",
            font=self.font,
            title_scale=0.031,
        )
        self.bird_buttons: list[DirectButton] = []
        self.bird_hs_texts: list[OnscreenText] = []
        self.bird_bg_nodes: list[NodePath] = []
        bird_codes = ["BS-01 Falcon", "BS-02 Eagle", "BS-03 Swallow"]
        for idx, b in enumerate(BIRD_SPECS):
            cz = 0.41 - idx * 0.28
            bg_holder = self.step_frames[1].attach_new_node(f"bird_row_bg_{idx}")
            self.bird_bg_nodes.append(bg_holder)
            btn = DirectButton(
                text="",
                relief=DGG.FLAT,
                frameColor=(0.0, 0.0, 0.0, 0.0),
                frameSize=(-0.38, 0.38, -0.11, 0.11),
                pos=(-1.14, 0, cz),
                command=self._select_bird,
                extraArgs=[idx],
                parent=self.step_frames[1],
            )
            self.bird_buttons.append(btn)
            OnscreenText(
                text=bird_codes[idx],
                pos=(-0.34, 0.055),
                scale=0.024,
                fg=(0.55, 0.90, 1.0, 0.94),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
            OnscreenText(
                text=b.name_jp,
                pos=(-0.34, -0.005),
                scale=0.034,
                fg=(0.98, 0.99, 1.0, 1.0),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
            hs_t = OnscreenText(
                text="",
                pos=(-0.34, -0.072),
                scale=0.023,
                fg=(1.0, 0.84, 0.34, 0.96),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
                mayChange=True,
            )
            self.bird_hs_texts.append(hs_t)

        # Right Spec Card for Step 1 (populated dynamically in _refresh_hangar_ui)
        self.bird_spec_panel = self.step_frames[1].attach_new_node("bird_spec_panel")

        # --- Step 2: 3-Column Bomb Payload Select ---
        make_chamfered_panel(
            self.step_frames[2],
            left=-1.56,
            right=-0.72,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="爆弾搭載 / PAYLOAD",
            font=self.font,
            title_scale=0.031,
        )
        self.bomb_buttons: list[DirectButton] = []
        self.bomb_bg_nodes: list[NodePath] = []
        for idx, bm in enumerate(BOMB_LOAD_SPECS):
            cz = 0.43 - idx * 0.23
            bg_holder = self.step_frames[2].attach_new_node(f"bomb_row_bg_{idx}")
            self.bomb_bg_nodes.append(bg_holder)
            btn = DirectButton(
                text="",
                relief=DGG.FLAT,
                frameColor=(0.0, 0.0, 0.0, 0.0),
                frameSize=(-0.38, 0.38, -0.09, 0.09),
                pos=(-1.14, 0, cz),
                command=self._select_bomb,
                extraArgs=[idx],
                parent=self.step_frames[2],
            )
            self.bomb_buttons.append(btn)
            OnscreenText(
                text=bm.name_jp,
                pos=(-0.34, 0.015),
                scale=0.034,
                fg=(0.98, 0.99, 1.0, 1.0),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
            OnscreenText(
                text=f"破壊力 {bm.destructive_power:.0f}   /   消費倍率 ×{bm.energy_multiplier:.2f}",
                pos=(-0.34, -0.052),
                scale=0.023,
                fg=(0.76, 0.90, 1.0, 0.90),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
        self.bomb_spec_panel = self.step_frames[2].attach_new_node("bomb_spec_panel")

        # --- Step 3: 3-Column Battery Select ---
        make_chamfered_panel(
            self.step_frames[3],
            left=-1.56,
            right=-0.72,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="電力設定 / BATTERY",
            font=self.font,
            title_scale=0.031,
        )
        self.battery_buttons: list[DirectButton] = []
        self.battery_bg_nodes: list[NodePath] = []
        bat_labels = [("軽量 80Wh", "スコア倍率 +25% / 高機動"), ("標準 130Wh", "標準バランス型"), ("拡張 190Wh", "長時間飛行 / 重量負荷")]
        for idx, bat in enumerate(BATTERY_CAP_SPECS):
            cz = 0.41 - idx * 0.28
            bg_holder = self.step_frames[3].attach_new_node(f"bat_row_bg_{idx}")
            self.battery_bg_nodes.append(bg_holder)
            btn = DirectButton(
                text="",
                relief=DGG.FLAT,
                frameColor=(0.0, 0.0, 0.0, 0.0),
                frameSize=(-0.38, 0.38, -0.11, 0.11),
                pos=(-1.14, 0, cz),
                command=self._select_battery,
                extraArgs=[idx],
                parent=self.step_frames[3],
            )
            self.battery_buttons.append(btn)
            title_b, sub_b = bat_labels[idx]
            OnscreenText(
                text=title_b,
                pos=(-0.34, 0.025),
                scale=0.036,
                fg=(0.98, 0.99, 1.0, 1.0),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
            OnscreenText(
                text=sub_b,
                pos=(-0.34, -0.048),
                scale=0.024,
                fg=(0.45, 0.95, 0.82, 0.95),
                align=TextNode.ALeft,
                font=self.font,
                parent=btn,
            )
        self.battery_spec_panel = self.step_frames[3].attach_new_node("battery_spec_panel")

        # --- Step 4: 3-Column Launch Confirmation ---
        make_chamfered_panel(
            self.step_frames[4],
            left=-1.56,
            right=-0.72,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="出撃装備確認 / BRIEF",
            font=self.font,
            title_scale=0.031,
        )
        self.summary_text = OnscreenText(
            text="",
            pos=(-1.50, 0.44),
            scale=0.029,
            fg=(0.92, 0.98, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.step_frames[4],
            mayChange=True,
        )
        self.confirm_spec_panel = self.step_frames[4].attach_new_node("confirm_spec_panel")

    def _jump_to_step(self, step: int):
        self.hangar_step = max(0, min(4, step))
        self._refresh_hangar_ui()

    def _toggle_intro_briefing(self):
        self.records_popup.hide()
        self.options_popup.hide()
        if self.intro_briefing_card.isHidden():
            self.intro_briefing_card.show()
        else:
            self.intro_briefing_card.hide()

    def _toggle_options_popup(self):
        self.records_popup.hide()
        self.intro_briefing_card.hide()
        if self.options_popup.isHidden():
            self.options_popup.show()
        else:
            self.options_popup.hide()

    def _toggle_records_popup(self):
        self.intro_briefing_card.hide()
        self.options_popup.hide()
        if self.records_popup.isHidden():
            self.records_popup.show()
        else:
            self.records_popup.hide()

    def _prev_hangar_step(self):
        if self.hangar_step > 0:
            self.hangar_step -= 1
            self._refresh_hangar_ui()

    def _next_hangar_step(self):
        if self.hangar_step < 4:
            self.hangar_step += 1
            self._refresh_hangar_ui()
        else:
            self.start_mission()

    def _select_bird(self, idx: int):
        self.bird_idx = idx
        self._refresh_hangar_ui()

    def _select_bomb(self, idx: int):
        self.bomb_idx = idx
        self._refresh_hangar_ui()

    def _select_battery(self, idx: int):
        self.battery_idx = idx
        self._refresh_hangar_ui()

    def _toggle_invert_y(self):
        self.invert_y = not self.invert_y
        self.invert_btn["text"] = f"マウス上下反転: {'ON' if self.invert_y else 'OFF'}"

    def _refresh_hangar_ui(self):
        step_titles = [
            "タイトル",
            "// 01  機体選択  /  BIRD SELECT",
            "// 02  爆弾搭載  /  PAYLOAD",
            "// 03  電力設定  /  BATTERY",
            "// 04  出撃確認  /  LAUNCH BRIEF",
        ]
        labels = ["01 機体", "02 爆弾", "03 電力", "04 出撃"]
        banner = "   ─   ".join(
            f"[ {lbl} ]" if (i + 1) == self.hangar_step else lbl for i, lbl in enumerate(labels)
        )
        self.step_banner.setText(banner)
        self.step_title.setText(step_titles[self.hangar_step])

        for i, frame in enumerate(self.step_frames):
            if i == self.hangar_step:
                frame.show()
            else:
                frame.hide()

        if self.hangar_step == 0:
            self.setup_chrome.hide()
            self.cam.set_pos(-0.15, -0.6, 2.58)
            self.cam.look_at(0.65, 6.8, 1.92)
        else:
            self.setup_chrome.show()
            self.back_btn.show()
            # Frame center mechanical bird heroically on pedestal between left & right UI cards
            self.cam.set_pos(0.25, 2.25, 2.34)
            self.cam.look_at(0.80, 6.2, 1.88)
            if self.hangar_step == 1:
                self.next_btn["text"] = "この機体で決定  >>"
            elif self.hangar_step == 4:
                self.next_btn["text"] = "VR接続 ・ 出撃  >>"
            else:
                self.next_btn["text"] = "次へ決定  >>"

        def _draw_row_bg(holder: NodePath, cz: float, active: bool, half_h: float = 0.11):
            holder.node().removeAllChildren()
            make_chamfered_panel(
                holder,
                left=-1.52,
                right=-0.76,
                bottom=cz - half_h,
                top=cz + half_h,
                chamfer=0.020,
                fill_rgba=(0.08, 0.34, 0.54, 0.90) if active else (0.03, 0.08, 0.16, 0.72),
                border_rgba=(0.45, 0.95, 1.0, 0.98) if active else (0.20, 0.52, 0.72, 0.45),
            )
            if active:
                OnscreenText(
                    text=">>",
                    pos=(-0.81, cz - 0.012),
                    scale=0.030,
                    fg=(0.55, 0.98, 1.0, 1.0),
                    align=TextNode.ARight,
                    font=self.font,
                    parent=holder,
                )

        for i in range(len(self.bird_buttons)):
            b_spec = BIRD_SPECS[i]
            b_hs = self.high_scores.get(b_spec.id, 0)
            self.bird_hs_texts[i].setText(f"HIGH SCORE  {b_hs:,} pt")
            _draw_row_bg(self.bird_bg_nodes[i], 0.41 - i * 0.28, i == self.bird_idx, half_h=0.115)

        for i in range(len(self.bomb_buttons)):
            _draw_row_bg(self.bomb_bg_nodes[i], 0.43 - i * 0.23, i == self.bomb_idx, half_h=0.095)

        for i in range(len(self.battery_buttons)):
            _draw_row_bg(self.battery_bg_nodes[i], 0.41 - i * 0.28, i == self.battery_idx, half_h=0.115)

        best_all = max(self.high_scores.values()) if self.high_scores else 0
        self.intro_hs_text.setText(f"{best_all:,} pt")
        self.setup_hs_text.setText(f"{best_all:,} pt")
        rec_lines = [f"{b.name_jp}\n   {self.high_scores.get(b.id, 0):,} pt" for b in BIRD_SPECS]
        self.records_popup_text.setText("\n\n".join(rec_lines))

        b = self.selected_bird
        bm = self.selected_bomb
        bat = self.selected_battery
        drain_glide = compute_energy_drain_rate(b, bm, is_boosting=False)
        drain_boost = compute_energy_drain_rate(b, bm, is_boosting=True)
        est_glide_sec = bat.capacity / drain_glide

        # Update Right-Column Chamfered Spec Panels for Steps 1..4
        bird_codes = {"falcon": "BS-01 Falcon", "eagle": "BS-02 Eagle", "swallow": "BS-03 Swallow"}
        self.bird_spec_panel.node().removeAllChildren()
        make_chamfered_panel(
            self.bird_spec_panel,
            left=0.72,
            right=1.56,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title=bird_codes.get(b.id, b.id),
            font=self.font,
            title_scale=0.031,
        )
        OnscreenText(
            text=b.name_jp,
            pos=(0.78, 0.48),
            scale=0.044,
            fg=(0.98, 1.0, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.bird_spec_panel,
        )
        OnscreenText(
            text=f"{b.description}\n記録: {self.current_high_score:,} pt",
            pos=(0.78, 0.39),
            scale=0.026,
            fg=(0.78, 0.92, 1.0, 0.94),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.bird_spec_panel,
        )
        make_segmented_stat_bar(self.bird_spec_panel, 0.78, 0.20, 0.70, "最高速度", b.base_speed / 65.0, self.font)
        make_segmented_stat_bar(self.bird_spec_panel, 0.78, 0.08, 0.70, "耐久装甲", b.max_durability / 170.0, self.font, (0.34, 0.96, 0.65, 0.95))
        make_segmented_stat_bar(self.bird_spec_panel, 0.78, -0.04, 0.70, "旋回機動", b.turn_rate / 100.0, self.font)
        make_segmented_stat_bar(self.bird_spec_panel, 0.78, -0.16, 0.70, "省エネ性", 1.45 - b.energy_efficiency, self.font, (1.0, 0.82, 0.30, 0.95))

        self.bomb_spec_panel.node().removeAllChildren()
        make_chamfered_panel(
            self.bomb_spec_panel,
            left=0.72,
            right=1.56,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="爆弾スペック / PAYLOAD",
            font=self.font,
            title_scale=0.031,
        )
        OnscreenText(
            text=bm.name_jp,
            pos=(0.78, 0.48),
            scale=0.044,
            fg=(0.98, 1.0, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.bomb_spec_panel,
        )
        OnscreenText(
            text=(
                f"搭載威力　: {bm.destructive_power:.0f}\n"
                f"電力消費　: ×{bm.energy_multiplier:.2f}\n"
                "※高威力ほど大型機の墜落が容易になり、\n"
                "　不時着リスクが減ります。"
            ),
            pos=(0.78, 0.38),
            scale=0.026,
            fg=(0.78, 0.92, 1.0, 0.94),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.bomb_spec_panel,
        )
        make_segmented_stat_bar(self.bomb_spec_panel, 0.78, 0.12, 0.70, "破壊威力", bm.destructive_power / 135.0, self.font, (1.0, 0.42, 0.24, 0.96))
        make_segmented_stat_bar(self.bomb_spec_panel, 0.78, -0.02, 0.70, "消費負荷", bm.energy_multiplier / 1.9, self.font, (1.0, 0.80, 0.28, 0.96))

        self.battery_spec_panel.node().removeAllChildren()
        make_chamfered_panel(
            self.battery_spec_panel,
            left=0.72,
            right=1.56,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="バッテリースペック / BATTERY",
            font=self.font,
            title_scale=0.031,
        )
        OnscreenText(
            text=bat.name_jp,
            pos=(0.78, 0.48),
            scale=0.044,
            fg=(0.98, 1.0, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.battery_spec_panel,
        )
        OnscreenText(
            text=(
                f"電力容量　　: {bat.capacity:.0f} Wh\n"
                f"スコア倍率　: ×{bat.score_bonus:.2f}\n"
                f"予想滑空時間: 約 {est_glide_sec:.0f} 秒\n"
                "※電池が切れると即ゲームオーバーです。"
            ),
            pos=(0.78, 0.38),
            scale=0.026,
            fg=(0.78, 0.92, 1.0, 0.94),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.battery_spec_panel,
        )
        make_segmented_stat_bar(self.battery_spec_panel, 0.78, 0.12, 0.70, "電力容量", bat.capacity / 190.0, self.font, (0.28, 0.94, 0.62, 0.96))
        make_segmented_stat_bar(self.battery_spec_panel, 0.78, -0.02, 0.70, "スコア補正", bat.score_bonus / 1.25, self.font)

        self.summary_text.setText(
            f"選択機体　: {b.name_jp}\n"
            f"機体記録　: {self.current_high_score:,} pt\n\n"
            f"爆弾搭載　: {bm.name_jp} (威力 {bm.destructive_power:.0f})\n"
            f"バッテリー: {bat.capacity:.0f} Wh (×{bat.score_bonus:.2f})\n\n"
            f"通常消費　: -{drain_glide:.1f} Wh/s\n"
            f"ブースト　: -{drain_boost:.1f} Wh/s\n"
            f"予想滑空　: 約 {est_glide_sec:.0f} 秒"
        )
        self.confirm_spec_panel.node().removeAllChildren()
        make_chamfered_panel(
            self.confirm_spec_panel,
            left=0.72,
            right=1.56,
            bottom=-0.62,
            top=0.64,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.078,
            header_title="総合出撃ステータス / READY",
            font=self.font,
            title_scale=0.031,
        )
        make_segmented_stat_bar(self.confirm_spec_panel, 0.78, 0.38, 0.70, "総合威力", bm.destructive_power / 135.0, self.font, (1.0, 0.42, 0.24, 0.96))
        make_segmented_stat_bar(self.confirm_spec_panel, 0.78, 0.24, 0.70, "耐久装甲", b.max_durability / 170.0, self.font, (0.34, 0.96, 0.65, 0.95))
        make_segmented_stat_bar(self.confirm_spec_panel, 0.78, 0.10, 0.70, "最高速度", b.base_speed / 65.0, self.font)
        make_segmented_stat_bar(self.confirm_spec_panel, 0.78, -0.04, 0.70, "航続時間", est_glide_sec / 35.0, self.font, (0.28, 0.94, 0.62, 0.96))
        OnscreenText(
            text="右下の「VR接続 ・ 出撃 >>」で\n3人称格納庫発進→1人称鳥視点へ移行します。",
            pos=(0.78, -0.26),
            scale=0.025,
            fg=(0.68, 0.92, 1.0, 0.92),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.confirm_spec_panel,
        )

        # Rebuild 3D Control Room & Mechanical Bird on launch rail
        if self.room_root is not None:
            self.room_root.removeNode()
        self.room_root, self.room_head_np, self.room_bird_np = build_control_room(b, bm.bomb_count)
        self.room_root.reparent_to(self.render)

    def enter_hangar(self):
        self.mode = "HANGAR"
        self.hangar_step = 0
        self.is_boosting = False
        self.hud.reset_goggle_scale()
        self.hud.set_visible(False)
        self.result_ui.node().removeAllChildren()
        self.gameover_ui.node().removeAllChildren()
        self.world_root.hide()
        if self.cockpit_np is not None:
            self.cockpit_np.removeNode()
            self.cockpit_np = None
        if self.chase_bird_np is not None:
            self.chase_bird_np.removeNode()
            self.chase_bird_np = None
        if self.rain_np is not None:
            self.rain_np.removeNode()
            self.rain_np = None
        if self.explosion_fx is not None:
            self.explosion_fx.destroy()
            self.explosion_fx = None
        self.render.clearFog()
        self.set_background_color(0.04, 0.11, 0.24, 1.0)
        # Heroic 3rd-person camera framing the Control Room, glowing turntable & perched mechanical bird
        self.cam.set_pos(-0.15, -0.6, 2.58)
        self.cam.look_at(0.65, 6.8, 1.92)
        self.camLens.setFov(64)
        self.hangar_ui.show()
        self._refresh_hangar_ui()

    # ------------------------------------------------------------------
    # Mission, Goggle Donning Transition & Target Generation
    # ------------------------------------------------------------------
    def start_mission(self, skip_transition: bool = False):
        bird = self.selected_bird
        bat = self.selected_battery

        self.hangar_ui.hide()
        self.result_ui.node().removeAllChildren()
        self.gameover_ui.node().removeAllChildren()

        self.wave_index = 0
        self.state = FlightState(
            pos=[0.0, 0.0, 235.0],
            heading_deg=0.0,
            pitch_deg=-5.0,
            roll_deg=0.0,
            speed=bird.base_speed,
            battery=bat.capacity,
            max_battery=bat.capacity,
            durability=bird.max_durability,
            max_durability=bird.max_durability,
            high_score=self.current_high_score,
        )

        if self.cockpit_np is not None:
            self.cockpit_np.removeNode()
        self.cockpit_np = build_cockpit_bird_frame(bird)
        self.cockpit_np.reparent_to(self.cam)
        self.cockpit_np.hide()

        if self.chase_bird_np is not None:
            self.chase_bird_np.removeNode()
        self.chase_bird_np = build_mechanical_bird(bird, self.selected_bomb.bomb_count)
        self.chase_bird_np.reparent_to(self.world_root)
        self.chase_bird_np.set_pos(*self.state.pos)
        self.chase_bird_np.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)

        self.world_root.show()
        self._spawn_next_target()

        if skip_transition:
            self._finish_goggle_transition()
            return

        # Start 3rd-person -> 1st-person VR Goggle animation from inside the Control Room!
        self.transition_t = 0.0
        self.mode = "GOGGLE_TRANSITION"
        self.world_root.hide()
        if self.room_root is not None:
            self.room_root.show()
        self.hud.set_goggle_don_progress(0.0, "VRゴーグル装着中...")

    def _finish_goggle_transition(self):
        if self.room_root is not None:
            self.room_root.hide()
        if self.chase_bird_np is not None:
            self.chase_bird_np.hide()
        self.world_root.show()
        if self.cockpit_np is not None:
            self.cockpit_np.show()
        self.hud.reset_goggle_scale()
        self.hud.set_visible(True)
        self.camLens.setFov(78)
        self.camLens.setFar(4000.0)
        self.mode = "FLIGHT"
        self._set_alert("出撃！", 1.2)

    def _spawn_next_target(self):
        self.wave_index += 1
        self.target = generate_plane_target(
            wave_index=self.wave_index,
            origin_pos=self.state.pos,
            heading_deg=self.state.heading_deg,
            rng=self.rng,
        )

        if self.target_np is not None:
            self.target_np.removeNode()
        if self.explosion_fx is not None:
            self.explosion_fx.destroy()
            self.explosion_fx = None
        self.target_np = build_passenger_plane(self.target.size)
        self.target_np.reparent_to(self.world_root)
        self.target_np.set_pos(*self.target.pos)
        self.target_np.set_h(self.target.heading_deg)

        self.terrain_anchor = [self.state.pos[0], self.state.pos[1]]
        if self.terrain_np is not None:
            self.terrain_np.removeNode()
        self.terrain_np = build_terrain_patch(
            self.target.terrain.id,
            self.target.terrain.ground_color,
            seed=self.wave_index * 137,
        )
        self.terrain_np.reparent_to(self.world_root)
        self.terrain_np.set_pos(self.terrain_anchor[0], self.terrain_anchor[1], 0.0)

        if self.cloud_np is not None:
            self.cloud_np.removeNode()
        self.cloud_np = build_cloud_layer(seed=self.wave_index * 53)
        self.cloud_np.reparent_to(self.world_root)
        self.cloud_np.set_pos(self.terrain_anchor[0], self.terrain_anchor[1], 0.0)

        self.current_fog = apply_weather_atmosphere(self, self.target.weather)
        self._rebuild_weather_particles()

    def _rebuild_weather_particles(self):
        if self.rain_np is not None:
            self.rain_np.removeNode()
            self.rain_np = None
        if self.target is None or self.target.weather.id == "CLEAR":
            return

        ls = LineSegs("rain_streaks")
        ls.set_thickness(1.2)
        alpha = 0.35 if self.target.weather.id == "RAIN_FOG" else 0.60
        ls.set_color(0.78, 0.86, 0.96, alpha)
        count = 65 if self.target.weather.id == "RAIN_FOG" else 130
        for _ in range(count):
            rx = self.rng.uniform(-16, 16)
            ry = self.rng.uniform(4, 26)
            rz = self.rng.uniform(-10, 10)
            ls.move_to(rx, ry, rz)
            ls.draw_to(rx - 0.35, ry, rz - 1.8)
        self.rain_np = self.cam.attach_new_node(ls.create())
        self.rain_np.set_transparency(TransparencyAttrib.M_alpha)

    def _set_alert(self, msg: str, duration: float = 2.0):
        self.alert_msg = msg
        self.alert_timer = duration

    # ------------------------------------------------------------------
    # Skip & Wake Turbulence / Strike Resolution / Game Over
    # ------------------------------------------------------------------
    def _skip_current_target(self, manual_skip: bool):
        if self.target is None or self.target.skipped:
            return
        self.target.skipped = True
        self.state.skipped_planes += 1

        dx = self.state.pos[0] - self.target.pos[0]
        dy = self.state.pos[1] - self.target.pos[1]
        dz = self.state.pos[2] - self.target.pos[2]
        lateral_dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if manual_skip:
            # Manual skip still cuts across wake zone at realistic proximity
            lateral_dist = min(lateral_dist, self.rng.uniform(22.0, 58.0))

        dmg, _shake = apply_wake_turbulence(
            self.state,
            self.selected_bird,
            self.target,
            lateral_distance=lateral_dist,
            rng=self.rng,
        )

        if self.state.game_over:
            self._enter_game_over()
            return

        self._set_alert(
            f"スルー！ 乱気流損傷 -{dmg:.1f}",
            2.0,
        )
        self._spawn_next_target()

    def _trigger_strike(self, hit_precision: float, hit_part: HitPartSpec | None = None, skip_impact_anim: bool = False):
        if self.target is None:
            return
        self.is_boosting = False
        chosen_part = hit_part or HIT_PART_SPECS["FUSELAGE"]
        closing_speed = self.state.speed + self.target.size.speed * 0.65
        prev_rating = self.state.rating_score
        result = evaluate_strike(
            target=self.target,
            bird=self.selected_bird,
            bomb_load=self.selected_bomb,
            battery_cap=self.selected_battery,
            impact_speed=closing_speed,
            hit_precision=hit_precision,
            hit_part=chosen_part,
        )

        self.state.strikes += 1
        self.state.last_strike_score = result.total_points
        bird_id = self.selected_bird.id
        is_new_record = result.total_points > self.current_high_score
        if result.total_points > self.state.run_best_score:
            self.state.run_best_score = result.total_points
        if is_new_record:
            self.high_scores[bird_id] = result.total_points
            self.state.high_score = result.total_points
            self.state.new_record = True
            self._save_high_scores()

        self.state.total_casualties += result.casualties
        # Mechanical bird breaks on every impact (1 sortie = 1 bird)
        self.state.durability = 0.0
        self.state.birds_lost += 1
        self.state.rating_score = max(0.0, min(100.0, self.state.rating_score + result.rating_delta))
        if result.outcome == "CRASH":
            self.state.crashes += 1
        else:
            self.state.emergency_landings += 1

        self.pending_result = result
        self.pending_prev_rating = prev_rating
        self.pending_is_new_record = is_new_record

        if skip_impact_anim:
            self._finish_impact_sequence()
            return

        # Enter dramatic screen-crash + volumetric explosion + falling plane animation!
        self.mode = "IMPACT_SEQUENCE"
        self.impact_t = 0.0
        self.impact_origin_pos = list(self.state.pos)
        self.impact_plane_hpr = [self.target.heading_deg, 0.0, 0.0]
        if self.explosion_fx is not None:
            self.explosion_fx.destroy()
        self.explosion_fx = ExplosionEffect(
            self.world_root,
            origin_pos=list(self.state.pos),
            is_crash=(result.outcome == "CRASH"),
        )
        self.hud.set_crash_glitch(1.0, "機体大破！")

    def _finish_impact_sequence(self):
        if self.pending_result is None:
            return
        self.hud.set_crash_glitch(0.0)
        self.hud.set_visible(False)
        if self.cockpit_np is not None:
            self.cockpit_np.hide()
        self.mode = "STRIKE_RESULT"
        self._show_strike_result_ui(
            self.pending_result,
            prev_rating=self.pending_prev_rating,
            is_new_record=self.pending_is_new_record,
        )

    def _show_strike_result_ui(self, result: StrikeResult, prev_rating: float, is_new_record: bool):
        self.result_ui.node().removeAllChildren()
        self.calc_t = 0.0

        is_crash = result.outcome == "CRASH"
        sub_title = "墜 落 成 功" if is_crash else "不 時 着"
        sub_col = (1.0, 0.86, 0.44, 1.0) if is_crash else (1.0, 0.56, 0.22, 1.0)

        # Translucent dark blue overlay over 3D crash scene + chamfered sci-fi frame & radar circles
        DirectFrame(
            frameColor=(0.01, 0.05, 0.11, 0.64),
            frameSize=(-2.0, 2.0, -1.0, 1.0),
            parent=self.result_ui,
        )
        make_arcade_outer_frame(self.result_ui, aspect=self.getAspectRatio())

        # Header: BIRD STRIKER / RESULT / 墜落成功 with flanking gold lines
        OnscreenText(
            text="≡   B I R D   S T R I K E R   ≡",
            pos=(0.0, 0.875),
            scale=0.025,
            fg=(0.56, 0.88, 1.0, 0.90),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )
        OnscreenText(
            text="R E S U L T",
            pos=(0.0, 0.768),
            scale=0.100,
            fg=(0.96, 0.99, 1.0, 1.0),
            shadow=(0.04, 0.16, 0.30, 0.95),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )
        h_ls = LineSegs("result_subtitle_rules")
        h_ls.set_thickness(1.8)
        h_ls.set_color(*sub_col)
        h_ls.move_to(-0.38, 0, 0.692)
        h_ls.draw_to(-0.18, 0, 0.692)
        h_ls.move_to(0.18, 0, 0.692)
        h_ls.draw_to(0.38, 0, 0.692)
        self.result_ui.attach_new_node(h_ls.create()).set_transparency(TransparencyAttrib.M_alpha)
        OnscreenText(
            text=sub_title,
            pos=(0.0, 0.674),
            scale=0.052,
            fg=sub_col,
            shadow=(0.0, 0.0, 0.0, 0.95),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )

        # Left Panel: Chamfered 7-Part Aircraft Blueprint Scan Diagram
        AircraftAnalysisWidget(
            parent=self.result_ui,
            font=self.font,
            hit_part_id=result.hit_part_id,
            center_x=-0.88,
            center_z=-0.03,
            scale=0.92,
        )

        # Center-Top Strip 1: Casualties + 10-segment cyan bar gauge
        _, self.strip_casualty_val, self.casualty_segs = make_cyan_bar_strip(
            self.result_ui,
            left=-0.40,
            right=0.38,
            bottom=0.41,
            top=0.515,
            label_text="死者数",
            font=self.font,
            value_text="0",
            with_segmented_gauge=True,
        )

        # Center-Top Strip 2: Bird status ("大破")
        _, self.strip_bird_val, _ = make_cyan_bar_strip(
            self.result_ui,
            left=-0.40,
            right=0.38,
            bottom=0.145,
            top=0.255,
            label_text="使用機体",
            font=self.font,
            value_text="大破",
            with_segmented_gauge=False,
        )

        # Right Chamfered Card: 撃墜ボーナス + 6 subtle rows
        make_chamfered_panel(
            self.result_ui,
            left=0.44,
            right=1.32,
            bottom=-0.04,
            top=0.515,
            chamfer=0.026,
            fill_rgba=(0.02, 0.07, 0.14, 0.88),
            border_rgba=(0.30, 0.84, 1.0, 0.88),
            header_height=0.088,
            header_title="撃墜ボーナス",
            font=self.font,
            title_scale=0.033,
        )
        self.bonus_header_val = OnscreenText(
            text="0",
            pos=(1.28, 0.453),
            scale=0.048,
            fg=(0.98, 1.0, 1.0, 1.0),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ARight,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        self.bonus_row_labels: list[OnscreenText] = []
        self.bonus_row_vals: list[OnscreenText] = []
        r_ls = LineSegs("bonus_rows")
        r_ls.set_color(0.24, 0.72, 0.94, 0.34)
        for idx in range(6):
            rz = 0.365 - idx * 0.072
            if idx < 5:
                r_ls.move_to(0.47, 0, rz - 0.026)
                r_ls.draw_to(1.29, 0, rz - 0.026)
            lbl = OnscreenText(
                text="",
                pos=(0.48, rz),
                scale=0.028,
                fg=(0.86, 0.96, 1.0, 0.95),
                align=TextNode.ALeft,
                font=self.font,
                parent=self.result_ui,
                mayChange=True,
            )
            val = OnscreenText(
                text="",
                pos=(1.28, rz),
                scale=0.030,
                fg=(0.48, 0.94, 1.0, 1.0),
                align=TextNode.ARight,
                font=self.font,
                parent=self.result_ui,
                mayChange=True,
            )
            self.bonus_row_labels.append(lbl)
            self.bonus_row_vals.append(val)
        self.result_ui.attach_new_node(r_ls.create()).set_transparency(TransparencyAttrib.M_alpha)

        # Bottom Signature Chamfered Score Banner ("// スコア合計 + RANK + Score + // 機体ハイスコア")
        make_chamfered_panel(
            self.result_ui,
            left=-0.40,
            right=1.32,
            bottom=-0.56,
            top=-0.10,
            chamfer=0.030,
            fill_rgba=(0.02, 0.07, 0.14, 0.90),
            border_rgba=(0.32, 0.86, 1.0, 0.90),
            header_height=0.082,
            header_title="スコア合計",
            font=self.font,
            title_scale=0.033,
        )
        # Vertical divider & high-score separator inside bottom card
        d_ls = LineSegs("score_dividers")
        d_ls.set_color(0.28, 0.78, 0.96, 0.42)
        d_ls.move_to(0.45, 0, -0.52)
        d_ls.draw_to(0.45, 0, -0.22)
        d_ls.move_to(0.52, 0, -0.43)
        d_ls.draw_to(1.27, 0, -0.43)
        self.result_ui.attach_new_node(d_ls.create()).set_transparency(TransparencyAttrib.M_alpha)

        # Diagonal // beside 機体ハイスコア
        hs_ls = LineSegs("hs_slashes")
        hs_ls.set_thickness(2.2)
        hs_ls.set_color(0.32, 0.92, 1.0, 0.95)
        for sx in (0.54, 0.556):
            hs_ls.move_to(sx, 0, -0.502)
            hs_ls.draw_to(sx + 0.010, 0, -0.482)
        self.result_ui.attach_new_node(hs_ls.create()).set_transparency(TransparencyAttrib.M_alpha)

        OnscreenText(
            text="機体ハイスコア",
            pos=(0.585, -0.502),
            scale=0.028,
            fg=(0.78, 0.94, 1.0, 0.95),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.result_ui,
        )
        self.hs_banner_val = OnscreenText(
            text=f"{self.current_high_score:,}",
            pos=(1.27, -0.505),
            scale=0.038,
            fg=(0.90, 0.98, 1.0, 0.98),
            align=TextNode.ARight,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        # Center RANK badge inside radar ring
        OnscreenText(
            text="RANK",
            pos=(0.04, -0.39),
            scale=0.036,
            fg=(0.78, 0.94, 1.0, 0.95),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ARight,
            font=self.font,
            parent=self.result_ui,
        )
        self.rank_badge_np = OnscreenText(
            text="...",
            pos=(0.20, -0.415),
            scale=0.22,
            fg=(0.35, 0.92, 1.0, 1.0),
            shadow=(0.02, 0.06, 0.14, 0.98),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        # Big Right Score + NEW RECORD badge
        self.calc_total_np = OnscreenText(
            text="0",
            pos=(1.27, -0.355),
            scale=0.115,
            fg=(0.98, 1.0, 1.0, 1.0),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ARight,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )
        self.new_record_frame = make_chamfered_panel(
            self.result_ui,
            left=0.52,
            right=0.82,
            bottom=-0.27,
            top=-0.205,
            chamfer=0.012,
            fill_rgba=(0.90, 0.24, 0.06, 0.96),
            border_rgba=(1.0, 0.78, 0.35, 0.95),
        )
        self.new_record_text = OnscreenText(
            text="NEW RECORD",
            pos=(0.67, -0.248),
            scale=0.027,
            fg=(1.0, 0.96, 0.85, 1.0),
            shadow=(0, 0, 0, 0.9),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.new_record_frame,
        )
        self.new_record_frame.hide()

        # Bottom-Right Glowing Chamfered Action Button ("スキップ >>" -> "タイトルへ戻る >>")
        make_chamfered_panel(
            self.result_ui,
            left=0.60,
            right=1.32,
            bottom=-0.77,
            top=-0.635,
            chamfer=0.032,
            fill_rgba=(0.08, 0.40, 0.56, 0.92),
            border_rgba=(0.45, 0.95, 1.0, 0.98),
        )
        self.result_action_btn = DirectButton(
            text="スキップ  >>",
            text_scale=0.040,
            text_font=self.font,
            text_fg=(0.96, 0.99, 1.0, 1.0),
            text_pos=(0, -0.011),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.36, 0.36, -0.068, 0.068),
            pos=(0.96, 0, -0.702),
            command=self._on_result_action_click,
            parent=self.result_ui,
        )
        self._update_sequential_score_ui(0.0)

    def _on_result_action_click(self):
        if self.calc_t < self.calc_duration:
            self.calc_t = self.calc_duration
            self._update_sequential_score_ui(0.0)
        else:
            self.enter_hangar()

    def _update_sequential_score_ui(self, dt: float):
        if self.pending_result is None or self.calc_total_np is None:
            return
        self.calc_t = min(self.calc_duration, self.calc_t + min(dt, 0.05))
        r = self.pending_result

        # Segmented casualty strip roll-up
        cas_p = min(1.0, self.calc_t / 0.85)
        shown_cas = int(round(r.casualties * cas_p))
        self.strip_casualty_val.setText(f"{shown_cas:,}")
        lit_segs = max(1, int(round((r.casualties / max(1, r.total_passengers)) * len(self.casualty_segs) * cas_p)))
        for i, seg in enumerate(self.casualty_segs):
            seg["frameColor"] = (0.28, 0.90, 1.0, 0.96) if i < lit_segs else (0.08, 0.16, 0.26, 0.70)

        # Reveal the 6 bonus rows sequentially
        rows = [
            (0.25, f"高度 ({r.altitude_m:.0f}m)", f"×{r.alt_multiplier:.2f}"),
            (0.55, f"地形 ({r.terrain_name})", f"×{r.terrain_multiplier:.2f}"),
            (0.85, f"天候 ({r.weather_name})", f"×{r.weather_multiplier:.2f}"),
            (1.15, f"機体 ({r.plane_name})", f"×{r.size_multiplier:.2f}"),
            (1.45, f"部位 ({r.hit_part_name})", f"×{r.part_multiplier:.2f}"),
            (1.75, f"結果 ({'墜落' if r.outcome == 'CRASH' else '不時着'})", f"×{r.outcome_multiplier:.2f}"),
        ]
        for idx, (thresh, l_txt, v_txt) in enumerate(rows):
            if self.calc_t >= thresh:
                self.bonus_row_labels[idx].setText(l_txt)
                self.bonus_row_vals[idx].setText(v_txt)
            else:
                self.bonus_row_labels[idx].setText("")
                self.bonus_row_vals[idx].setText("")

        # Rolling total score & bonus header
        score_p = min(1.0, self.calc_t / 2.25)
        ease_p = 1.0 - (1.0 - score_p) ** 2
        shown_pts = r.total_points if self.calc_t >= 2.25 else int(round(r.total_points * ease_p))
        self.bonus_header_val.setText(f"{shown_pts:,}")
        self.calc_total_np.setText(f"{shown_pts:,}")

        if self.calc_t >= 2.25 and self.pending_is_new_record:
            self.new_record_frame.show()
        else:
            self.new_record_frame.hide()

        # Rank animation
        eval_p = max(0.0, min(1.0, (self.calc_t - 1.90) / 0.70))
        cur_eval = self.pending_prev_rating + (self.state.rating_score - self.pending_prev_rating) * eval_p
        grade = rating_grade_from_score(cur_eval)
        grade_cols = {
            "S": (1.0, 0.90, 0.28, 1.0),
            "A": (1.0, 0.84, 0.34, 1.0),
            "B": (0.42, 0.92, 1.0, 1.0),
            "C": (1.0, 0.68, 0.24, 1.0),
            "D": (1.0, 0.28, 0.24, 1.0),
        }
        self.rank_badge_np.setText(grade)
        self.rank_badge_np.setFg(grade_cols.get(grade, (1, 1, 1, 1)))

        if self.result_action_btn is not None:
            if self.calc_t >= self.calc_duration:
                self.result_action_btn["text"] = "タイトルへ戻る  >>"
            else:
                self.result_action_btn["text"] = "スキップ  >>"

    def _continue_after_strike(self, skip_transition: bool = False):
        self.result_ui.node().removeAllChildren()

        # Deploy a fresh mechanical bird: BOTH durability and battery reset to full!
        bird = self.selected_bird
        self.state.durability = bird.max_durability
        self.state.battery = self.state.max_battery
        self.state.pos = [self.state.pos[0], self.state.pos[1], 235.0]
        self.state.pitch_deg = -5.0
        self.state.roll_deg = 0.0
        self.state.speed = bird.base_speed

        if self.room_bird_np is not None:
            self.room_bird_np.set_pos(0.8, 6.2, 1.21)
            self.room_bird_np.set_h(132)
            animate_bird_wing_flap(self.room_bird_np, 0.0, spread=0.0)

        self._spawn_next_target()

        if skip_transition:
            self._finish_goggle_transition()
            return

        self.transition_t = 0.0
        self.mode = "GOGGLE_TRANSITION"
        self.world_root.hide()
        if self.room_root is not None:
            self.room_root.show()
        self.hud.set_goggle_don_progress(0.0, "機体交換 ・ 出撃！")

    def _enter_game_over(self):
        self.mode = "GAME_OVER"
        self.is_boosting = False
        self.result_ui.node().removeAllChildren()
        self.gameover_ui.node().removeAllChildren()
        self.hud.set_visible(False)

        DirectFrame(
            frameColor=(0.02, 0.03, 0.07, 0.68),
            frameSize=(-2.0, 2.0, -1.0, 1.0),
            parent=self.gameover_ui,
        )
        make_arcade_outer_frame(self.gameover_ui, aspect=self.getAspectRatio())
        make_chamfered_panel(
            self.gameover_ui,
            left=-0.88,
            right=0.88,
            bottom=-0.62,
            top=0.62,
            chamfer=0.036,
            fill_rgba=(0.04, 0.05, 0.10, 0.92),
            border_rgba=(1.0, 0.34, 0.28, 0.90),
            header_height=0.085,
            header_fill=(0.38, 0.08, 0.08, 0.92),
            header_title="MISSION TERMINATED",
            font=self.font,
            title_scale=0.034,
        )

        OnscreenText(
            text="GAME OVER",
            pos=(0, 0.38),
            scale=0.095,
            fg=(1.0, 0.28, 0.24, 1.0),
            shadow=(0, 0, 0, 0.95),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )
        OnscreenText(
            text=self.state.game_over_reason,
            pos=(0, 0.26),
            scale=0.038,
            fg=(1.0, 0.78, 0.34, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        grade = rating_grade_from_score(self.state.rating_score)
        rec_line = "★ NEW RECORD! ★\n" if self.state.new_record else ""
        summary = (
            f"{rec_line}"
            f"RANK  {grade}    |    機体記録  {self.current_high_score:,} pt\n"
            f"今回最高  {self.state.run_best_score:,} pt    |    合計死者  {self.state.total_casualties:,} 名\n"
            f"墜落 {self.state.crashes}  /  不時着 {self.state.emergency_landings}  /  スルー {self.state.skipped_planes}"
        )
        OnscreenText(
            text=summary,
            pos=(0, 0.06),
            scale=0.038,
            fg=(0.94, 0.97, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        make_chamfered_button_bg(
            self.gameover_ui,
            left=-0.42,
            right=0.42,
            bottom=-0.50,
            top=-0.36,
            chamfer=0.028,
            fill_rgba=(0.08, 0.38, 0.56, 0.92),
            border_rgba=(0.45, 0.95, 1.0, 0.98),
        )
        DirectButton(
            text="タイトルへ戻る  >>",
            text_scale=0.042,
            text_font=self.font,
            text_fg=(0.98, 1.0, 1.0, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.0, 0.0, 0.0, 0.0),
            frameSize=(-0.42, 0.42, -0.070, 0.070),
            pos=(0, 0, -0.43),
            command=self.enter_hangar,
            parent=self.gameover_ui,
        )

    # ------------------------------------------------------------------
    # Per-frame Update Loop
    # ------------------------------------------------------------------
    def _read_mouse_steer(self) -> tuple[float, float, tuple[float, float]]:
        """Read mouse-only steering from Panda3D MouseWatcher (-1..1)."""
        if self.mouseWatcherNode is not None and self.mouseWatcherNode.hasMouse():
            m = self.mouseWatcherNode.getMouse()
            mx = float(m.getX())
            mz = float(m.getY())
        else:
            mx, mz = 0.0, 0.0

        # Small deadzone near screen center
        dead = 0.06
        sx = 0.0 if abs(mx) < dead else (mx - math.copysign(dead, mx)) / (1.0 - dead)
        sz = 0.0 if abs(mz) < dead else (mz - math.copysign(dead, mz)) / (1.0 - dead)
        if self.invert_y:
            sz = -sz

        # Panda3D heading: positive H turns left, negative H turns right
        yaw_rate = -max(-1.0, min(1.0, sx))
        pitch_rate = max(-1.0, min(1.0, sz))
        return yaw_rate, pitch_rate, (mx, mz)

    def _update_transition(self, dt: float):
        self.transition_t += min(dt, 0.05)
        p = min(1.0, self.transition_t / self.transition_duration)

        if p < 0.45:
            # Phase 1: Inside Control Room -> bird turns down launch tunnel, spreads & flaps wings while camera glides toward VR headset
            t = p / 0.45
            ease = t * t * (3.0 - 2.0 * t)
            if self.room_root is not None:
                self.room_root.show()
            self.world_root.hide()

            # Camera glides from 3rd-person room view cleanly above console toward illuminated launch tunnel
            cx = -0.15 + (0.25 - (-0.15)) * ease
            cy = -0.6 + (3.25 - (-0.6)) * ease
            cz = 2.58 + (2.18 - 2.58) * ease
            self.cam.set_pos(cx, cy, cz)
            lx = 0.65 + (0.80 - 0.65) * ease
            ly = 6.8 + (12.0 - 6.8) * ease
            lz = 1.92 + (2.35 - 1.92) * ease
            self.cam.look_at(lx, ly, lz)
            self.camLens.setFov(64 + 14 * ease)

            # Mechanical bird rotates forward, spreads wings, and flaps down the catapult launch tunnel!
            if self.room_bird_np is not None:
                turn_t = min(1.0, t / 0.28)
                turn_ease = turn_t * turn_t * (3.0 - 2.0 * turn_t)
                launch_t = max(0.0, (t - 0.10) / 0.90)
                launch_ease = launch_t * launch_t
                self.room_bird_np.set_h(132.0 * (1.0 - turn_ease))
                self.room_bird_np.set_pos(0.8, 6.2 + launch_ease * 9.5, 1.21 + launch_ease * 1.45)
                animate_bird_wing_flap(
                    self.room_bird_np,
                    self.transition_t,
                    spread=min(1.0, 0.25 + launch_t * 1.15),
                    flap_hz=4.8,
                )

            self.hud.set_goggle_don_progress(t * 0.85, "VRゴーグル装着中...")
        else:
            # Phase 2: Airspace 3rd-person chase behind flapping mechanical bird -> dives into 1st-person bird view!
            t = (p - 0.45) / 0.55
            ease = t * t * (3.0 - 2.0 * t)
            if self.room_root is not None:
                self.room_root.hide()
            self.world_root.show()
            if self.chase_bird_np is not None:
                self.chase_bird_np.show()
                self.chase_bird_np.set_pos(*self.state.pos)
                self.chase_bird_np.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)
                animate_bird_wing_flap(self.chase_bird_np, self.transition_t, spread=1.0, flap_hz=4.2)

            # Move bird forward smoothly during chase-to-cockpit zoom
            self.state.pos[1] += self.state.speed * 0.45 * min(dt, 0.05)

            # Camera interpolates from 3rd-person chase (-8m behind, +2m up) into 1st-person eye (0,0,0)
            back = -8.0 * (1.0 - ease)
            up = 2.0 * (1.0 - ease)
            self.cam.set_pos(self.state.pos[0], self.state.pos[1] + back, self.state.pos[2] + up)
            self.cam.set_hpr(self.state.heading_deg, self.state.pitch_deg - 6.0 * (1.0 - ease), self.state.roll_deg)
            self.camLens.setFov(78)

            self.hud.set_goggle_don_progress(0.85 + t * 0.15, "視点同期: 3人称 -> 1人称 鳥視点")

        if p >= 1.0:
            self._finish_goggle_transition()

    def _update_impact_sequence(self, dt: float):
        if self.target is None or self.target_np is None or self.pending_result is None:
            self._finish_impact_sequence()
            return

        dt_c = min(dt, 0.05)
        self.impact_t += dt_c
        p = min(1.0, self.impact_t / self.impact_duration)
        is_crash = self.pending_result.outcome == "CRASH"

        # Animate the struck passenger plane losing altitude & spiraling/smoking
        t_rad = math.radians(self.impact_plane_hpr[0])
        fwd_speed = self.target.size.speed * (0.85 if is_crash else 0.70)
        self.target.pos[0] += -math.sin(t_rad) * fwd_speed * dt_c
        self.target.pos[1] += math.cos(t_rad) * fwd_speed * dt_c
        sink_rate = (48.0 * p + 14.0) if is_crash else 14.0
        self.target.pos[2] = max(12.0, self.target.pos[2] - sink_rate * dt_c)

        if is_crash:
            self.impact_plane_hpr[1] = max(-58.0, self.impact_plane_hpr[1] - 32.0 * dt_c)
            self.impact_plane_hpr[2] += 55.0 * dt_c
        else:
            self.impact_plane_hpr[1] = max(-14.0, self.impact_plane_hpr[1] - 8.0 * dt_c)
            self.impact_plane_hpr[2] = max(-18.0, min(18.0, math.sin(self.impact_t * 3.0) * 12.0))

        self.target_np.set_pos(*self.target.pos)
        self.target_np.set_hpr(*self.impact_plane_hpr)

        if self.explosion_fx is not None:
            self.explosion_fx.update(dt_c, emit_pos=self.target.pos)

        if p < 0.18:
            # Phase 1: Visor impact crash & screen glitch shake
            shake = 2.6 * (1.0 - p / 0.18)
            self.cam.set_pos(
                self.impact_origin_pos[0] + self.rng.uniform(-shake, shake),
                self.impact_origin_pos[1],
                self.impact_origin_pos[2] + self.rng.uniform(-shake, shake),
            )
            self.hud.set_crash_glitch(1.0 - (p / 0.18) * 0.25, "衝撃検知 // 機体クラッシュ!!")
        else:
            # Phase 2: Pull back to dramatic chase camera watching the plane burn & fall cleanly!
            self.hud.set_visible(False)
            if self.cockpit_np is not None:
                self.cockpit_np.hide()
            self.hud.set_crash_glitch(max(0.0, 0.55 * (1.0 - (p - 0.18) / 0.30)), "")
            cam_x = self.target.pos[0] + 42.0
            cam_y = self.target.pos[1] - 58.0
            cam_z = self.target.pos[2] + 22.0
            self.cam.set_pos(cam_x, cam_y, cam_z)
            self.cam.look_at(self.target_np)
            self.camLens.setFov(72)

        if p >= 1.0:
            self._finish_impact_sequence()

    def _update_task(self, task):
        dt = globalClock.getDt()  # noqa: F821 (Panda3D builtin)

        if self.mode == "HANGAR":
            if self.room_bird_np is not None:
                if self.hangar_step == 0:
                    self.room_bird_np.set_h(102)
                else:
                    self.room_bird_np.set_h(102 + math.sin(task.time * 0.75) * 18.0)
            return task.cont

        if self.mode == "GOGGLE_TRANSITION":
            self._update_transition(dt)
            return task.cont

        if self.mode == "IMPACT_SEQUENCE":
            self._update_impact_sequence(dt)
            return task.cont

        if self.mode == "STRIKE_RESULT":
            self._update_sequential_score_ui(dt)
            return task.cont

        if self.mode != "FLIGHT" or self.target is None or self.target_np is None:
            return task.cont

        if self.alert_timer > 0.0:
            self.alert_timer = max(0.0, self.alert_timer - dt)
            if self.alert_timer == 0.0:
                self.alert_msg = ""

        yaw_rate, pitch_rate, mouse_norm = self._read_mouse_steer()
        prev_pos = list(self.state.pos)

        step_elytra_physics(
            state=self.state,
            bird=self.selected_bird,
            bomb_load=self.selected_bomb,
            battery_cap=self.selected_battery,
            steer_yaw_rate=yaw_rate,
            steer_pitch_rate=pitch_rate,
            is_boosting=self.is_boosting,
            dt=dt,
            weather=self.target.weather,
        )

        if self.state.game_over:
            self._enter_game_over()
            return task.cont

        # Advance target airliner along its head-on heading
        t_rad = math.radians(self.target.heading_deg)
        self.target.pos[0] += -math.sin(t_rad) * self.target.size.speed * dt
        self.target.pos[1] += math.cos(t_rad) * self.target.size.speed * dt
        self.target_np.set_pos(*self.target.pos)

        # Anchor GTA-style map in world chunks so streets & buildings genuinely move beneath you!
        dx_a = self.state.pos[0] - self.terrain_anchor[0]
        dy_a = self.state.pos[1] - self.terrain_anchor[1]
        if abs(dx_a) > 650.0 or abs(dy_a) > 650.0:
            self.terrain_anchor = [self.state.pos[0], self.state.pos[1]]
            if self.terrain_np is not None:
                self.terrain_np.set_pos(self.terrain_anchor[0], self.terrain_anchor[1], 0.0)
            if self.cloud_np is not None:
                self.cloud_np.set_pos(self.terrain_anchor[0], self.terrain_anchor[1], 0.0)

        # Update camera (VR-goggle bird perspective + turbulence shake + boost FOV)
        shake = self.state.turbulence_shake
        sx = self.rng.uniform(-shake, shake) * 0.55 if shake > 0.02 else 0.0
        sz = self.rng.uniform(-shake, shake) * 0.55 if shake > 0.02 else 0.0
        self.cam.set_pos(self.state.pos[0] + sx, self.state.pos[1], self.state.pos[2] + sz)
        self.cam.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)

        target_fov = 92.0 if self.state.is_boosting else 78.0
        cur_fov = self.camLens.getFov()[0]
        self.camLens.setFov(cur_fov + (target_fov - cur_fov) * min(1.0, 8.0 * dt))

        if self.rain_np is not None:
            self.rain_np.set_pos(0, 0, -((task.time * 18.0) % 4.0))

        # Swept part-by-part hit detection (windshield / engines / wings / tail / fuselage)
        hit_part = check_segment_plane_hit(prev_pos, self.state.pos, self.target, pad_radius=2.8)
        if hit_part is not None:
            self._trigger_strike(hit_precision=1.05, hit_part=hit_part)
            return task.cont

        # Fly-past detection (player passed beyond the oncoming plane)
        rel = Vec3(
            self.target.pos[0] - self.state.pos[0],
            self.target.pos[1] - self.state.pos[1],
            self.target.pos[2] - self.state.pos[2],
        )
        h_rad = math.radians(self.state.heading_deg)
        fwd = Vec3(-math.sin(h_rad), math.cos(h_rad), 0.0)
        forward_dot = rel.dot(fwd)
        if forward_dot < -26.0:
            self._skip_current_target(manual_skip=False)
            return task.cont

        aimed_part = predict_aimed_part(
            self.state.pos,
            self.state.heading_deg,
            self.state.pitch_deg,
            self.target,
        )
        self.hud.update(
            state=self.state,
            bird=self.selected_bird,
            bomb_load=self.selected_bomb,
            battery_cap=self.selected_battery,
            target=self.target,
            target_np=self.target_np,
            mouse_norm=mouse_norm,
            alert_msg=self.alert_msg,
            aimed_part=aimed_part,
        )
        return task.cont


if __name__ == "__main__":
    app = BirdStrikerApp()
    app.run()
