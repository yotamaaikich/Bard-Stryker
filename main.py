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
from hud_overlay import GoggleHUD, load_jp_font
from scene_builders import (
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
        self.high_score = self._load_high_score()

        # Player hangar selections
        self.bird_idx = 0
        self.bomb_idx = 1
        self.battery_idx = 1
        self.invert_y = False

        # Runtime state
        self.mode = "HANGAR"  # HANGAR | GOGGLE_TRANSITION | FLIGHT | STRIKE_RESULT | GAME_OVER
        self.state = FlightState()
        self.target: PlaneTarget | None = None
        self.wave_index = 0
        self.is_boosting = False
        self.alert_msg = ""
        self.alert_timer = 0.0
        self.transition_t = 0.0
        self.transition_duration = 2.0
        self.terrain_anchor = [0.0, 0.0]

        # 3D nodes
        self.room_root: NodePath | None = None
        self.room_head_np: NodePath | None = None
        self.room_bird_np: NodePath | None = None
        self.chase_bird_np: NodePath | None = None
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

    def _load_high_score(self) -> int:
        try:
            with open(self.highscore_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return max(0, int(data.get("high_score", 0)))
        except (OSError, ValueError, TypeError):
            return 0

    def _save_high_score(self) -> None:
        try:
            with open(self.highscore_path, "w", encoding="utf-8") as f:
                json.dump({"high_score": self.high_score}, f, indent=2)
        except OSError:
            pass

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

    def _on_left_up(self):
        self.is_boosting = False

    def _on_right_down(self):
        if self.mode == "FLIGHT" and self.target is not None:
            self._skip_current_target(manual_skip=True)

    # ------------------------------------------------------------------
    # Hangar / Setup UI (Mouse-only)
    # ------------------------------------------------------------------
    def _build_hangar_ui(self):
        # Left-side panel backdrop so the 3D Control Room shines clearly on the right
        DirectFrame(
            frameColor=(0.04, 0.07, 0.12, 0.72),
            frameSize=(-1.40, -0.36, -0.92, 0.72),
            parent=self.hangar_ui,
        )

        OnscreenText(
            text="バードストライカー  //  VRゴーグル操縦システム",
            pos=(0, 0.83),
            scale=0.062,
            fg=(0.45, 0.92, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.hangar_ui,
        )
        OnscreenText(
            text="マウスのみで操作する特攻型機械鳥シミュレーション",
            pos=(0, 0.75),
            scale=0.035,
            fg=(0.76, 0.84, 0.92, 0.92),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.hangar_ui,
        )

        # Section 1: Mechanical Bird Selection
        OnscreenText(
            text="1. 機械の鳥を選択",
            pos=(-1.32, 0.63),
            scale=0.042,
            fg=(1.0, 0.88, 0.42, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.hangar_ui,
        )
        self.bird_buttons: list[DirectButton] = []
        for idx, b in enumerate(BIRD_SPECS):
            btn = DirectButton(
                text=f"{b.name_jp}\n速度:{b.base_speed:.0f} 耐久:{b.max_durability:.0f} 燃費:{b.energy_efficiency:.2f}x",
                text_scale=0.033,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, 0.008),
                relief=DGG.FLAT,
                frameSize=(-0.44, 0.44, -0.072, 0.072),
                pos=(-0.88, 0, 0.48 - idx * 0.168),
                command=self._select_bird,
                extraArgs=[idx],
                parent=self.hangar_ui,
            )
            self.bird_buttons.append(btn)

        # Section 2: Bomb Load Selection
        OnscreenText(
            text="2. 爆弾の量を選択 (電力消費量が変化)",
            pos=(-1.32, 0.01),
            scale=0.042,
            fg=(1.0, 0.88, 0.42, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.hangar_ui,
        )
        self.bomb_buttons: list[DirectButton] = []
        for idx, bm in enumerate(BOMB_LOAD_SPECS):
            col = idx % 2
            row = idx // 2
            btn = DirectButton(
                text=f"{bm.name_jp}\n消費:{bm.energy_multiplier:.2f}x / 威力:{bm.destructive_power:.0f}",
                text_scale=0.031,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, 0.008),
                relief=DGG.FLAT,
                frameSize=(-0.215, 0.215, -0.062, 0.062),
                pos=(-1.10 + col * 0.445, 0, -0.12 - row * 0.145),
                command=self._select_bomb,
                extraArgs=[idx],
                parent=self.hangar_ui,
            )
            self.bomb_buttons.append(btn)

        # Section 3: Battery Limit Selection
        OnscreenText(
            text="3. バッテリー上限を決定 (切れたら強制ゲームオーバー)",
            pos=(-1.32, -0.39),
            scale=0.040,
            fg=(1.0, 0.88, 0.42, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.hangar_ui,
        )
        self.battery_buttons: list[DirectButton] = []
        for idx, bat in enumerate(BATTERY_CAP_SPECS):
            btn = DirectButton(
                text=bat.name_jp,
                text_scale=0.031,
                text_font=self.font,
                text_fg=(0.95, 0.98, 1.0, 1.0),
                text_pos=(0, -0.009),
                relief=DGG.FLAT,
                frameSize=(-0.44, 0.44, -0.042, 0.042),
                pos=(-0.88, 0, -0.50 - idx * 0.10),
                command=self._select_battery,
                extraArgs=[idx],
                parent=self.hangar_ui,
            )
            self.battery_buttons.append(btn)

        # Right column: Live Spec Summary + Launch button
        DirectFrame(
            frameColor=(0.04, 0.07, 0.12, 0.80),
            frameSize=(-0.02, 1.24, -0.50, 0.12),
            pos=(0.04, 0, -0.06),
            parent=self.hangar_ui,
        )
        self.summary_text = OnscreenText(
            text="",
            pos=(0.07, 0.00),
            scale=0.033,
            fg=(0.88, 0.96, 1.0, 1.0),
            align=TextNode.ALeft,
            font=self.font,
            parent=self.hangar_ui,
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
            frameSize=(-0.30, 0.30, -0.045, 0.045),
            pos=(0.36, 0, -0.64),
            command=self._toggle_invert_y,
            parent=self.hangar_ui,
        )

        DirectButton(
            text="VRゴーグル装着 ・ 出撃 (LAUNCH)",
            text_scale=0.045,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.25, 0.92, 0.62, 0.98),
            frameSize=(-0.56, 0.56, -0.078, 0.078),
            pos=(0.64, 0, -0.80),
            command=self.start_mission,
            parent=self.hangar_ui,
        )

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
        for i, btn in enumerate(self.bird_buttons):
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

        b = self.selected_bird
        bm = self.selected_bomb
        bat = self.selected_battery
        drain_glide = compute_energy_drain_rate(b, bm, is_boosting=False)
        drain_boost = compute_energy_drain_rate(b, bm, is_boosting=True)
        est_glide_sec = bat.capacity / drain_glide

        self.summary_text.setText(
            f"【出撃構成プレビュー】   歴代ハイスコア: {self.high_score:,} pt\n"
            f"機体: {b.name_jp}  ({b.description})\n"
            f"爆弾搭載: {bm.name_jp}  (破壊力: {bm.destructive_power:.0f})\n"
            f"バッテリー上限: {bat.capacity:.0f} Wh  (スコア倍率: x{bat.score_bonus:.2f})\n"
            f"通常消費: -{drain_glide:.1f} Wh/s  |  ブースト時: -{drain_boost:.1f} Wh/s\n"
            f"推定最大滑空時間: 約 {est_glide_sec:.1f} 秒\n"
            f"\n"
            f"【操作方法 (マウスのみ)】\n"
            f"・マウス移動: 操舵  |  左クリック長押し: ブースト  |  右クリック: スルー\n"
            f"・正面から来る旅客機の急所(フロントガラス/尾翼/エンジン)を狙え！"
        )

        # Rebuild 3D Control Room & Mechanical Bird on launch rail
        if self.room_root is not None:
            self.room_root.removeNode()
        self.room_root, self.room_head_np, self.room_bird_np = build_control_room(b, bm.bomb_count)
        self.room_root.reparent_to(self.render)

    def enter_hangar(self):
        self.mode = "HANGAR"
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
            high_score=self.high_score,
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
        self._set_alert("VRゴーグル接続完了 - 正面から接近する旅客機を捕捉せよ！", 2.4)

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
            f"目標スルー！ 後方乱気流に接触 (機体損傷 -{dmg:.1f}) -> 次の旅客機へ",
            2.6,
        )
        self._spawn_next_target()

    def _trigger_strike(self, hit_precision: float, hit_part: HitPartSpec | None = None):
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
        is_new_record = result.total_points > self.high_score
        if result.total_points > self.state.run_best_score:
            self.state.run_best_score = result.total_points
        if is_new_record:
            self.high_score = result.total_points
            self.state.high_score = result.total_points
            self.state.new_record = True
            self._save_high_score()

        self.state.total_casualties += result.casualties
        self.state.rating_score = max(0.0, min(100.0, self.state.rating_score + result.rating_delta))
        if result.outcome == "CRASH":
            self.state.crashes += 1
        else:
            self.state.emergency_landings += 1

        self.mode = "STRIKE_RESULT"
        self.hud.set_visible(False)
        self._show_strike_result_ui(result, prev_rating=prev_rating, is_new_record=is_new_record)

    def _show_strike_result_ui(self, result: StrikeResult, prev_rating: float, is_new_record: bool):
        self.result_ui.node().removeAllChildren()

        is_crash = result.outcome == "CRASH"
        title = "撃墜成功：旅客機 墜落 (CRASH)" if is_crash else "不時着 (EMERGENCY LANDING) - 評価大幅低下"
        title_col = (1.0, 0.36, 0.22, 1.0) if is_crash else (1.0, 0.78, 0.24, 1.0)

        DirectFrame(
            frameColor=(0.04, 0.06, 0.10, 0.90),
            frameSize=(-0.92, 0.92, -0.72, 0.72),
            parent=self.result_ui,
        )

        OnscreenText(
            text=title,
            pos=(0, 0.58),
            scale=0.052,
            fg=title_col,
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )

        if is_new_record:
            OnscreenText(
                text="★ NEW RECORD! 歴代ハイスコア更新！ ★",
                pos=(0, 0.49),
                scale=0.044,
                fg=(1.0, 0.90, 0.25, 1.0),
                align=TextNode.ACenter,
                font=self.font,
                parent=self.result_ui,
            )

        prev_grade = rating_grade_from_score(prev_rating)
        new_desc = rating_description(self.state.rating_score)
        sign = "+" if result.rating_delta >= 0 else ""
        body = (
            f"激突部位: 【{result.hit_part_name}】  (部位倍率: x{result.part_multiplier:.2f})\n"
            f"旅客機: {result.plane_name} (乗客 {result.total_passengers}名 / x{result.size_multiplier:.2f})   |   "
            f"死者数: {result.casualties} 名\n"
            f"高度: {result.altitude_m:.0f}m (x{result.alt_multiplier:.2f})  |  "
            f"地形: {result.terrain_name} (x{result.terrain_multiplier:.2f})  |  "
            f"天候: {result.weather_name} (x{result.weather_multiplier:.2f})\n"
            f"結果補正: x{result.outcome_multiplier:.2f}  |  バッテリー枠補正: x{result.battery_bonus:.2f}\n"
            f"\n"
            f"今回記録: {result.total_points:,} pt   |   歴代ハイスコア: {self.high_score:,} pt\n"
            f"評価: {prev_grade}({prev_rating:.0f}) -> {new_desc} [{self.state.rating_score:.0f}/100] ({sign}{result.rating_delta:.0f})\n"
            f"判定理由: {result.rating_reason}\n"
            f"残バッテリー: {self.state.battery:.1f} Wh   |   機体耐久: {self.state.durability:.0f}%"
        )
        OnscreenText(
            text=body,
            pos=(0, 0.36),
            scale=0.036,
            fg=(0.90, 0.96, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.result_ui,
        )

        DirectButton(
            text="次のターゲットへ出撃 (残電力継続)",
            text_scale=0.044,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.28, 0.90, 0.62, 0.96),
            frameSize=(-0.48, 0.48, -0.072, 0.072),
            pos=(0, 0, -0.52),
            command=self._continue_after_strike,
            parent=self.result_ui,
        )

    def _continue_after_strike(self):
        self.result_ui.node().removeAllChildren()
        if self.state.battery <= 0.0 or self.state.durability <= 0.0:
            self._enter_game_over()
            return
        # Re-center pitch slightly and launch onto next corridor target
        self.state.pos[2] = max(175.0, min(320.0, self.state.pos[2] + 30.0))
        self.state.pitch_deg = -4.0
        self._spawn_next_target()
        self.hud.set_visible(True)
        self.mode = "FLIGHT"
        self._set_alert("次期ターゲット捕捉 - 飛行再開", 1.8)

    def _enter_game_over(self):
        self.mode = "GAME_OVER"
        self.is_boosting = False
        self.result_ui.node().removeAllChildren()
        self.gameover_ui.node().removeAllChildren()
        self.hud.set_visible(False)

        DirectFrame(
            frameColor=(0.08, 0.03, 0.04, 0.92),
            frameSize=(-0.88, 0.88, -0.68, 0.68),
            parent=self.gameover_ui,
        )

        OnscreenText(
            text="GAME OVER  //  強制終了",
            pos=(0, 0.52),
            scale=0.068,
            fg=(1.0, 0.25, 0.22, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )
        OnscreenText(
            text=f"終了理由: {self.state.game_over_reason}",
            pos=(0, 0.39),
            scale=0.044,
            fg=(1.0, 0.78, 0.32, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        desc = rating_description(self.state.rating_score)
        rec_line = "★ 今回 NEW RECORD 達成！ ★\n" if self.state.new_record else ""
        summary = (
            f"{rec_line}"
            f"歴代ハイスコア (最高記録): {self.high_score:,} pt\n"
            f"今回の最高単発記録: {self.state.run_best_score:,} pt\n"
            f"最終評価: {desc} [{self.state.rating_score:.0f} / 100]\n"
            f"撃墜内訳: 墜落 {self.state.crashes} 機  /  不時着 {self.state.emergency_landings} 機  /  スルー {self.state.skipped_planes} 回\n"
            f"合計死者数: {self.state.total_casualties:,} 名\n"
            f"使用機体: {self.selected_bird.name_jp}  ({self.selected_bomb.name_jp})"
        )
        OnscreenText(
            text=summary,
            pos=(0, 0.20),
            scale=0.041,
            fg=(0.94, 0.96, 1.0, 1.0),
            align=TextNode.ACenter,
            font=self.font,
            parent=self.gameover_ui,
        )

        DirectButton(
            text="ハンガーへ戻る (再出撃)",
            text_scale=0.046,
            text_font=self.font,
            text_fg=(0.04, 0.08, 0.10, 1.0),
            text_pos=(0, -0.012),
            relief=DGG.FLAT,
            frameColor=(0.35, 0.85, 1.0, 0.96),
            frameSize=(-0.44, 0.44, -0.075, 0.075),
            pos=(0, 0, -0.48),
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

    def _update_task(self, task):
        dt = globalClock.getDt()  # noqa: F821 (Panda3D builtin)

        if self.mode == "HANGAR":
            if self.room_bird_np is not None:
                self.room_bird_np.set_z(1.72 + math.sin(task.time * 2.4) * 0.04)
            return task.cont

        if self.mode == "GOGGLE_TRANSITION":
            self._update_transition(dt)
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
