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
    TextNode,
    TransparencyAttrib,
    Vec3,
    Vec4,
    WindowProperties,
)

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
from hud_overlay import AircraftAnalysisWidget, GoggleHUD, load_jp_font
from scene_builders import (
    apply_weather_atmosphere,
    build_cloud_layer,
    build_cockpit_bird_frame,
    build_control_room,
    build_crash_fx_cluster,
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
        self.crash_fx_np: NodePath | None = None
        self.world_root = self.render.attach_new_node("world_root")
        self.terrain_np: NodePath | None = None
        self.cloud_np: NodePath | None = None
        self.target_np: NodePath | None = None
        self.cockpit_np: NodePath | None = None
        self.rain_np: NodePath | None = None
        self.current_fog = None

        self._setup_lighting()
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

    def _setup_lighting(self):
        amb = AmbientLight("ambient")
        amb.setColor(Vec4(0.55, 0.58, 0.64, 1.0))
        self.render.setLight(self.render.attachNewNode(amb))

        sun = DirectionalLight("sun")
        sun.setColor(Vec4(1.0, 0.96, 0.88, 1.0))
        sun_np = self.render.attachNewNode(sun)
        sun_np.setHpr(38, -54, 0)
        self.render.setLight(sun_np)

        fill = DirectionalLight("fill_light")
        fill.setColor(Vec4(0.32, 0.40, 0.52, 1.0))
        fill_np = self.render.attachNewNode(fill)
        fill_np.setHpr(-140, -25, 0)
        self.render.setLight(fill_np)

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
    # Hangar / Step-by-Step Setup Wizard UI (Mouse-only)
    # ------------------------------------------------------------------
    def _build_hangar_ui(self):
        # Step bar + focused left-side panel so the 3D Control Room stays wide open on the right
        DirectFrame(
            frameColor=(0.04, 0.07, 0.12, 0.80),
            frameSize=(-1.38, -0.18, -0.90, 0.70),
            parent=self.hangar_ui,
        )

        OnscreenText(
            text="バードストライカー",
            pos=(0, 0.83),
            scale=0.068,
            fg=(0.45, 0.92, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.hangar_ui,
        )
        self.step_banner = OnscreenText(
            text="",
            pos=(-0.78, 0.62),
            scale=0.030,
            fg=(0.68, 0.88, 0.98, 0.95),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.hangar_ui,
            mayChange=True,
        )
        self.step_title = OnscreenText(
            text="",
            pos=(-1.30, 0.50),
            scale=0.046,
            fg=(1.0, 0.88, 0.42, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.hangar_ui,
            mayChange=True,
        )

        # Step containers
        self.step_frames = [self.hangar_ui.attach_new_node(f"hangar_step_{i}") for i in range(5)]

        # --- Step 0: Simple Game Explanation ---
        intro_text = (
            "VRゴーグルで機械の鳥を操り、\n"
            "正面から来る旅客機を撃墜せよ。\n"
            "\n"
            "・マウス移動：操舵\n"
            "・左クリック：ブースト（電力消費）\n"
            "・右クリック：スルー（乱気流注意）\n"
            "・急所を狙えば「墜落」、\n"
            "  威力不足なら「不時着」（評価低下）\n"
            "\n"
            "※1回突撃するごとに機体は破壊。\n"
            "  バッテリーが切れるとゲームオーバー。"
        )
        OnscreenText(
            text=intro_text,
            pos=(-1.30, 0.34),
            scale=0.034,
            fg=(0.90, 0.96, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.step_frames[0],
        )
        self.intro_hs_text = OnscreenText(
            text="",
            pos=(-0.78, -0.48),
            scale=0.040,
            fg=(1.0, 0.90, 0.30, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.step_frames[0],
            mayChange=True,
        )

        # --- Step 1: Mechanical Bird Selection ---
        self.bird_buttons: list[DirectButton] = []
        for idx, b in enumerate(BIRD_SPECS):
            btn = DirectButton(
                text=(
                    f"{b.name_jp}\n"
                    f"{b.description}\n"
                    f"速度 {b.base_speed:.0f} / 耐久 {b.max_durability:.0f} / 燃費 {b.energy_efficiency:.2f}x"
                ),
                text_scale=0.031,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, 0.035),
                relief=DGG.FLAT,
                frameSize=(-0.54, 0.54, -0.105, 0.105),
                pos=(-0.78, 0, 0.25 - idx * 0.24),
                command=self._select_bird,
                extraArgs=[idx],
                parent=self.step_frames[1],
            )
            self.bird_buttons.append(btn)

        # --- Step 2: Bomb Load Selection ---
        self.bomb_buttons: list[DirectButton] = []
        for idx, bm in enumerate(BOMB_LOAD_SPECS):
            btn = DirectButton(
                text=f"{bm.name_jp}   |   消費 {bm.energy_multiplier:.2f}x   |   威力 {bm.destructive_power:.0f}",
                text_scale=0.032,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, -0.008),
                relief=DGG.FLAT,
                frameSize=(-0.54, 0.54, -0.072, 0.072),
                pos=(-0.78, 0, 0.28 - idx * 0.17),
                command=self._select_bomb,
                extraArgs=[idx],
                parent=self.step_frames[2],
            )
            self.bomb_buttons.append(btn)

        # --- Step 3: Battery Limit Selection ---
        self.battery_buttons: list[DirectButton] = []
        for idx, bat in enumerate(BATTERY_CAP_SPECS):
            btn = DirectButton(
                text=bat.name_jp,
                text_scale=0.034,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, -0.009),
                relief=DGG.FLAT,
                frameSize=(-0.54, 0.54, -0.085, 0.085),
                pos=(-0.78, 0, 0.24 - idx * 0.21),
                command=self._select_battery,
                extraArgs=[idx],
                parent=self.step_frames[3],
            )
            self.battery_buttons.append(btn)

        # --- Step 4: Final Confirmation & Launch ---
        self.summary_text = OnscreenText(
            text="",
            pos=(-1.30, 0.34),
            scale=0.035,
            fg=(0.88, 0.96, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.step_frames[4],
            mayChange=True,
        )
        self.invert_btn = DirectButton(
            text="マウス上下反転: OFF",
            text_scale=0.033,
            text_font=self.font,
            text_fg=(0.9, 0.95, 1.0, 1.0),
            text_pos=(0, -0.009),
            relief=DGG.FLAT,
            frameColor=(0.18, 0.24, 0.34, 0.95),
            frameSize=(-0.38, 0.38, -0.048, 0.048),
            pos=(-0.78, 0, -0.44),
            command=self._toggle_invert_y,
            parent=self.step_frames[4],
        )

        # Navigation buttons at bottom of wizard panel
        self.back_btn = DirectButton(
            text="戻る",
            text_scale=0.038,
            text_font=self.font,
            text_fg=(0.95, 0.98, 1.0, 1.0),
            text_pos=(0, -0.010),
            relief=DGG.FLAT,
            frameColor=(0.20, 0.25, 0.34, 0.95),
            frameSize=(-0.22, 0.22, -0.062, 0.062),
            pos=(-1.12, 0, -0.76),
            command=self._prev_hangar_step,
            parent=self.hangar_ui,
        )
        self.next_btn = DirectButton(
            text="次へ",
            text_scale=0.042,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.011),
            relief=DGG.FLAT,
            frameColor=(0.25, 0.92, 0.62, 0.98),
            frameSize=(-0.32, 0.32, -0.068, 0.068),
            pos=(-0.54, 0, -0.76),
            command=self._next_hangar_step,
            parent=self.hangar_ui,
        )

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
            "ゲーム説明",
            "機体を選ぶ",
            "爆弾の量を選ぶ",
            "バッテリー上限",
            "出撃確認",
        ]
        labels = ["説明", "①機体", "②爆弾", "③電力", "④出撃"]
        banner = "  ->  ".join(
            f"[{lbl}]" if i == self.hangar_step else lbl for i, lbl in enumerate(labels)
        )
        self.step_banner.setText(banner)
        self.step_title.setText(step_titles[self.hangar_step])

        for i, frame in enumerate(self.step_frames):
            if i == self.hangar_step:
                frame.show()
            else:
                frame.hide()

        if self.hangar_step == 0:
            self.back_btn.hide()
            self.next_btn["text"] = "スタート"
            self.next_btn["frameSize"] = (-0.42, 0.42, -0.068, 0.068)
            self.next_btn.set_pos(-0.78, 0, -0.76)
            self.next_btn["frameColor"] = (0.28, 0.86, 1.0, 0.98)
        else:
            self.back_btn.show()
            self.next_btn["frameSize"] = (-0.32, 0.32, -0.068, 0.068)
            self.next_btn.set_pos(-0.54, 0, -0.76)
            if self.hangar_step == 4:
                self.next_btn["text"] = "出撃"
                self.next_btn["frameColor"] = (0.25, 0.92, 0.62, 0.98)
            else:
                self.next_btn["text"] = "次へ"
                self.next_btn["frameColor"] = (0.28, 0.86, 1.0, 0.98)

        for i, btn in enumerate(self.bird_buttons):
            b_spec = BIRD_SPECS[i]
            b_hs = self.high_scores.get(b_spec.id, 0)
            btn["text"] = (
                f"{b_spec.name_jp}  (最高 {b_hs:,})\n"
                f"{b_spec.description}\n"
                f"速度 {b_spec.base_speed:.0f} / 耐久 {b_spec.max_durability:.0f} / 燃費 {b_spec.energy_efficiency:.2f}x"
            )
            btn["frameColor"] = (
                (0.18, 0.56, 0.85, 0.96) if i == self.bird_idx else (0.14, 0.18, 0.26, 0.90)
            )
        for i, btn in enumerate(self.bomb_buttons):
            btn["frameColor"] = (
                (0.85, 0.34, 0.20, 0.96) if i == self.bomb_idx else (0.14, 0.18, 0.26, 0.90)
            )
        for i, btn in enumerate(self.battery_buttons):
            btn["frameColor"] = (
                (0.20, 0.68, 0.48, 0.96) if i == self.battery_idx else (0.14, 0.18, 0.26, 0.90)
            )

        best_all = max(self.high_scores.values()) if self.high_scores else 0
        self.intro_hs_text.setText(f"TOP RECORD: {best_all:,} pt")

        b = self.selected_bird
        bm = self.selected_bomb
        bat = self.selected_battery
        drain_glide = compute_energy_drain_rate(b, bm, is_boosting=False)
        drain_boost = compute_energy_drain_rate(b, bm, is_boosting=True)
        est_glide_sec = bat.capacity / drain_glide

        self.summary_text.setText(
            f"機体　　　: {b.name_jp}\n"
            f"爆弾　　　: {bm.name_jp} (威力 {bm.destructive_power:.0f})\n"
            f"バッテリー: {bat.capacity:.0f} Wh (倍率 x{bat.score_bonus:.2f})\n"
            f"\n"
            f"通常消費　: -{drain_glide:.1f} Wh/s\n"
            f"ブースト　: -{drain_boost:.1f} Wh/s\n"
            f"最大滑空　: 約 {est_glide_sec:.1f} 秒\n"
            f"機体別記録: {self.current_high_score:,} pt"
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
        self.render.clearFog()
        self.set_background_color(0.28, 0.52, 0.82, 1.0)
        # 3rd-person camera inside the Control Room showing operator, VR goggles & bird
        self.cam.set_pos(3.55, 0.25, 2.75)
        self.cam.look_at(1.25, 5.2, 1.55)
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
        self.crash_fx_np = None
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

        # Enter dramatic screen-crash + falling plane animation!
        self.mode = "IMPACT_SEQUENCE"
        self.impact_t = 0.0
        self.impact_origin_pos = list(self.state.pos)
        self.impact_plane_hpr = [self.target.heading_deg, 0.0, 0.0]
        if self.target_np is not None:
            if self.crash_fx_np is not None:
                self.crash_fx_np.removeNode()
            self.crash_fx_np = build_crash_fx_cluster(result.outcome == "CRASH")
            self.crash_fx_np.reparent_to(self.target_np)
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
        title = "RESULT  —  墜落撃墜！" if is_crash else "RESULT  —  不時着（評価低下）"
        title_col = (1.0, 0.36, 0.22, 1.0) if is_crash else (1.0, 0.78, 0.24, 1.0)

        DirectFrame(
            frameColor=(0.02, 0.04, 0.08, 0.88),
            frameSize=(-1.32, 1.32, -0.84, 0.84),
            parent=self.result_ui,
        )

        OnscreenText(
            text=title,
            pos=(0, 0.71),
            scale=0.056,
            fg=title_col,
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )

        # Left Panel: 7-Part Aircraft Structural Analysis Diagram
        AircraftAnalysisWidget(
            parent=self.result_ui,
            font=self.font,
            hit_part_id=result.hit_part_id,
            center_x=-0.68,
            center_z=-0.02,
        )

        # Right Panel: Commercial-Game Result Card
        DirectFrame(
            frameColor=(0.04, 0.08, 0.14, 0.94),
            frameSize=(-0.14, 1.24, -0.52, 0.44),
            pos=(0.0, 0, -0.02),
            parent=self.result_ui,
        )

        # Rank Badge box (top-right of card)
        DirectFrame(
            frameColor=(0.08, 0.14, 0.22, 0.96),
            frameSize=(0.82, 1.18, 0.06, 0.38),
            pos=(0.0, 0, -0.02),
            parent=self.result_ui,
        )
        OnscreenText(
            text="RANK",
            pos=(1.00, 0.31),
            scale=0.028,
            fg=(0.62, 0.86, 0.98, 0.95),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )
        self.rank_badge_np = OnscreenText(
            text="...",
            pos=(1.00, 0.14),
            scale=0.115,
            fg=(1.0, 0.88, 0.28, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        self.calc_text_np = OnscreenText(
            text="",
            pos=(-0.09, 0.34),
            scale=0.032,
            fg=(0.90, 0.96, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        self.calc_total_np = OnscreenText(
            text="",
            pos=(0.55, -0.18),
            scale=0.046,
            fg=(1.0, 0.92, 0.30, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        # Evaluation gauge bar
        DirectFrame(
            frameColor=(0.10, 0.14, 0.20, 0.95),
            frameSize=(-0.56, 0.56, -0.028, 0.028),
            pos=(0.55, 0, -0.34),
            parent=self.result_ui,
        )
        self.eval_bar_fill = DirectFrame(
            frameColor=(0.25, 0.88, 0.62, 0.95),
            frameSize=(0.0, 1.12 * (prev_rating / 100.0), -0.022, 0.022),
            pos=(-0.01, 0, -0.34),
            parent=self.result_ui,
        )
        self.eval_label_np = OnscreenText(
            text="",
            pos=(0.55, -0.44),
            scale=0.032,
            fg=(0.88, 0.96, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
            mayChange=True,
        )

        self.result_action_btn = DirectButton(
            text="スキップ",
            text_scale=0.042,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.95, 0.78, 0.28, 0.96),
            frameSize=(-0.44, 0.44, -0.066, 0.066),
            pos=(0.55, 0, -0.66),
            command=self._on_result_action_click,
            parent=self.result_ui,
        )
        self._update_sequential_score_ui(0.0)

    def _on_result_action_click(self):
        if self.calc_t < self.calc_duration:
            self.calc_t = self.calc_duration
            self._update_sequential_score_ui(0.0)
        else:
            self._continue_after_strike()

    def _update_sequential_score_ui(self, dt: float):
        if self.pending_result is None or self.calc_text_np is None or self.calc_total_np is None:
            return
        self.calc_t = min(self.calc_duration, self.calc_t + min(dt, 0.05))
        r = self.pending_result
        base_pts = r.casualties * 10
        s1 = base_pts * r.alt_multiplier
        s2 = s1 * r.terrain_multiplier
        s3 = s2 * r.weather_multiplier
        s4 = s3 * r.size_multiplier * r.part_multiplier
        s5 = s4 * r.outcome_multiplier * r.battery_bonus

        steps: list[tuple[float, str, float]] = [
            (0.05, f"死者数　　　{r.casualties:,} 名", float(base_pts)),
            (0.42, f"高度・地形　{r.altitude_m:.0f}m / {r.terrain_name}", s2),
            (0.79, f"天候・機体　{r.weather_name} / {r.plane_name}", s3),
            (1.16, f"命中部位　　{r.hit_part_name} (×{r.part_multiplier:.2f})", s4),
            (1.53, f"結果　　　　{'墜落' if r.outcome == 'CRASH' else '不時着'}", s5),
            (1.90, "使用機体　　大破（次機は電池全回復）", float(r.total_points)),
        ]

        visible_lines = []
        running_val = 0.0
        for threshold, line, val in steps:
            if self.calc_t >= threshold:
                visible_lines.append(line)
                running_val = val
            else:
                break

        self.calc_text_np.setText("\n".join(visible_lines))

        # Smooth rolling counter
        roll_p = min(1.0, self.calc_t / 2.25)
        shown_pts = r.total_points if self.calc_t >= 2.25 else int(round(running_val * (0.4 + 0.6 * roll_p)))
        if self.calc_t >= 2.25:
            rec_badge = "  ★NEW RECORD!★" if self.pending_is_new_record else ""
            self.calc_total_np.setText(
                f"SCORE  {r.total_points:,}{rec_badge}\n"
                f"{self.selected_bird.name_jp} 記録  {self.current_high_score:,}"
            )
        else:
            self.calc_total_np.setText(f"SCORE  {shown_pts:,}")

        # Animate evaluation gauge from prev_rating -> new_rating
        eval_p = max(0.0, min(1.0, (self.calc_t - 2.15) / 0.75))
        cur_eval = self.pending_prev_rating + (self.state.rating_score - self.pending_prev_rating) * eval_p
        if self.eval_bar_fill is not None:
            self.eval_bar_fill["frameSize"] = (0.0, 1.12 * (cur_eval / 100.0), -0.022, 0.022)
            if cur_eval >= 78.0:
                self.eval_bar_fill["frameColor"] = (0.25, 0.90, 0.62, 0.95)
            elif cur_eval >= 55.0:
                self.eval_bar_fill["frameColor"] = (0.95, 0.78, 0.24, 0.95)
            else:
                self.eval_bar_fill["frameColor"] = (1.0, 0.28, 0.22, 0.95)

        if hasattr(self, "rank_badge_np") and self.rank_badge_np is not None:
            grade = rating_grade_from_score(cur_eval)
            self.rank_badge_np.setText(grade)
            grade_cols = {
                "S": (1.0, 0.90, 0.25, 1.0),
                "A": (0.30, 0.96, 0.65, 1.0),
                "B": (0.45, 0.88, 1.0, 1.0),
                "C": (1.0, 0.74, 0.26, 1.0),
                "D": (1.0, 0.30, 0.25, 1.0),
            }
            self.rank_badge_np.setFg(grade_cols.get(grade, (1, 1, 1, 1)))

        if self.eval_label_np is not None:
            if self.calc_t >= 2.65:
                sign = "+" if r.rating_delta >= 0 else ""
                self.eval_label_np.setText(f"{r.rating_reason}  ({sign}{r.rating_delta:.0f})")
            else:
                self.eval_label_np.setText("")

        if self.result_action_btn is not None:
            if self.calc_t >= self.calc_duration:
                self.result_action_btn["text"] = "次の機体で出撃"
                self.result_action_btn["frameColor"] = (0.28, 0.90, 0.62, 0.96)
            else:
                self.result_action_btn["text"] = "スキップ"
                self.result_action_btn["frameColor"] = (0.95, 0.78, 0.28, 0.96)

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
            self.room_bird_np.set_pos(1.4, 7.0, 1.72)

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
            frameColor=(0.06, 0.03, 0.05, 0.92),
            frameSize=(-0.82, 0.82, -0.64, 0.64),
            parent=self.gameover_ui,
        )

        OnscreenText(
            text="GAME OVER",
            pos=(0, 0.48),
            scale=0.078,
            fg=(1.0, 0.25, 0.22, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )
        OnscreenText(
            text=self.state.game_over_reason,
            pos=(0, 0.36),
            scale=0.040,
            fg=(1.0, 0.78, 0.32, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        grade = rating_grade_from_score(self.state.rating_score)
        rec_line = "★ NEW RECORD! ★\n" if self.state.new_record else ""
        summary = (
            f"{rec_line}"
            f"RANK　{grade}   |   機体記録　{self.current_high_score:,}\n"
            f"今回最高　{self.state.run_best_score:,}   |   合計死者　{self.state.total_casualties:,} 名\n"
            f"墜落 {self.state.crashes}　/　不時着 {self.state.emergency_landings}　/　スルー {self.state.skipped_planes}"
        )
        OnscreenText(
            text=summary,
            pos=(0, 0.15),
            scale=0.042,
            fg=(0.94, 0.96, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        DirectButton(
            text="タイトルへ",
            text_scale=0.046,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.35, 0.85, 1.0, 0.96),
            frameSize=(-0.40, 0.40, -0.072, 0.072),
            pos=(0, 0, -0.44),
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
            # Phase 1: Inside Control Room -> 3rd-person camera sweeps into VR goggles on operator
            t = p / 0.45
            ease = t * t * (3.0 - 2.0 * t)
            if self.room_root is not None:
                self.room_root.show()
            self.world_root.hide()

            # Camera glides from 3rd-person room corner into operator's VR goggle eyes
            cx = 3.55 + (1.40 - 3.55) * ease
            cy = 0.25 + (3.42 - 0.25) * ease
            cz = 2.75 + (1.64 - 2.75) * ease
            self.cam.set_pos(cx, cy, cz)
            lx = 1.25 + (1.40 - 1.25) * ease
            ly = 5.20 + (12.0 - 5.20) * ease
            lz = 1.55 + (1.60 - 1.55) * ease
            self.cam.look_at(lx, ly, lz)
            self.camLens.setFov(64 + 14 * ease)

            # Mechanical bird launches down the rail toward the open window
            if self.room_bird_np is not None:
                self.room_bird_np.set_pos(1.4, 7.0 + ease * 6.5, 1.72 + ease * 0.45)

            self.hud.set_goggle_don_progress(t * 0.85, "VRゴーグル装着中...")
        else:
            # Phase 2: Airspace 3rd-person chase behind mechanical bird -> dives into 1st-person bird view!
            t = (p - 0.45) / 0.55
            ease = t * t * (3.0 - 2.0 * t)
            if self.room_root is not None:
                self.room_root.hide()
            self.world_root.show()
            if self.chase_bird_np is not None:
                self.chase_bird_np.show()
                self.chase_bird_np.set_pos(*self.state.pos)
                self.chase_bird_np.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)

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

        if self.crash_fx_np is not None:
            self.crash_fx_np.set_r(self.crash_fx_np.get_r() + 95.0 * dt_c)
            self.crash_fx_np.set_scale(1.0 + p * 0.85)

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
            # Phase 2: Pull back to dramatic chase camera watching the plane fall
            if self.cockpit_np is not None:
                self.cockpit_np.hide()
            self.hud.set_crash_glitch(max(0.0, 0.75 * (1.0 - (p - 0.18) / 0.35)), "")
            cam_x = self.target.pos[0] + 38.0
            cam_y = self.target.pos[1] - 52.0
            cam_z = self.target.pos[2] + 20.0
            self.cam.set_pos(cam_x, cam_y, cam_z)
            self.cam.look_at(self.target_np)
            self.camLens.setFov(72)

        if p >= 1.0:
            self._finish_impact_sequence()

    def _update_task(self, task):
        dt = globalClock.getDt()  # noqa: F821 (Panda3D builtin)

        if self.mode == "HANGAR":
            if self.room_bird_np is not None:
                self.room_bird_np.set_z(1.72 + math.sin(task.time * 2.4) * 0.04)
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
