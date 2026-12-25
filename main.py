"""Bird Striker (バードストライカー) - Panda3D flight game."""

from __future__ import annotations

import json
import math
import os
import random

from direct.gui.DirectGui import DirectButton
from direct.gui.OnscreenText import OnscreenText
from direct.showbase.ShowBase import ShowBase
from panda3d.core import (
    AmbientLight,
    DirectionalLight,
    KeyboardButton,
    NodePath,
    Vec3,
    WindowProperties,
    loadPrcFileData,
)

import simplepbr
import airframe
from interface import Interface, WIDTH, load_font, rect, fade, word, WHITE, STEEL, GOLD, HAIR, RIGHT, CENTER
from environment import Hangar, HANGAR_HEADING_IDLE, WEATHER, build_sky, build_rain, apply_finish
from takeoff import ChaseMotion, Takeoff, follow_camera, smooth
from flight_ground import Terrain
from flight_input import FlightInput
from impact_fx import ExplosionEffect
from game_logic import (
    BATTERY_CAP_SPECS,
    BIRD_SPECS,
    BOMB_LOAD_SPECS,
    HIT_PART_SPECS,
    FLIGHT_TERRAIN,
    FLIGHT_WEATHER,
    BatteryCapSpec,
    BirdSpec,
    BombLoadSpec,
    FlightState,
    HitPartSpec,
    PlaneTarget,
    StrikeResult,
    apply_wake_turbulence,
    check_segment_plane_hit,
    evaluate_strike,
    generate_plane_target,
    predict_aimed_part,
    rating_grade_from_score,
    step_elytra_physics,
)
from hud_overlay import GoggleHUD
from scene_builders import build_mechanical_bird, build_passenger_plane
from wing_fx import WingEffects


class BirdStrikerApp(ShowBase):
    """Main Panda3D application for Bird Striker."""

    def __init__(self, window_type: str | None = None, highscore_path: str | None = None):
        if window_type != "offscreen":
            loadPrcFileData("", "win-size 1280 720")
        super().__init__(windowType=window_type)
        self.disableMouse()

        props = WindowProperties()
        props.setTitle("バードストライカー / BIRD STRIKER")
        if self.win is not None and window_type != "offscreen":
            props.setSize(1280, 720)
            self.win.requestProperties(props)

        self.font = load_font(self.loader, "YuGothB.ttc", "meiryob.ttc", "msgothic.ttc")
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
        self.sensitivity = 1
        self.weather = FLIGHT_WEATHER
        self.third_person = False
        self.view_mix = 0.0
        self.takeoff = None
        self.hangar_step = 0  # 0: Game Intro, 1: Bombs, 2: Battery Cap, 3: Confirm & Launch

        # Runtime state
        self.mode = "HANGAR"
        self.state = FlightState()
        self.target: PlaneTarget | None = None
        self.wave_index = 0
        self.is_boosting = False
        self.controls = FlightInput(self.win if window_type != "offscreen" else None)
        self.alert_msg = ""
        self.alert_timer = 0.0
        self.transition_t = 0.0
        self.transition_duration = Takeoff.DURATION
        self.impact_t = 0.0
        self.impact_duration = 2.9
        self.fx_anchor = Vec3(0, 0, 0)
        self.pending_result: StrikeResult | None = None
        self.pending_prev_rating = 65.0
        self.pending_is_new_record = False
        self.calc_t = 0.0
        self.calc_duration = 1.95
        self.calc_total_np: OnscreenText | None = None
        self.result_action_btn: DirectButton | None = None

        # 3D nodes
        self.chase_bird_np: NodePath | None = None
        self.wing_fx: WingEffects | None = None
        self.explosion_fx: ExplosionEffect | None = None
        self.world_root = self.render.attach_new_node("world_root")
        self.terrain: Terrain | None = None
        self.scene_time = 0.0
        self.cloud_np: NodePath | None = None
        self.target_np: NodePath | None = None
        self.rain_np: NodePath | None = None

        self._setup_lighting()
        self.ui = Interface(self)
        self.hud = GoggleHUD(self, self.font)

        # UI containers
        self.hangar_ui = self.aspect2d.attach_new_node("hangar_ui")
        self.result_ui = self.aspect2d.attach_new_node("result_ui")
        self.gameover_ui = self.aspect2d.attach_new_node("gameover_ui")

        self.bay = Hangar(self.render)
        self.accept("aspectRatioChanged", self._resize_ui)
        self._bind_controls()
        self.enter_hangar()

        self.taskMgr.add(self._update_task, "bird_striker_update")

    def _load_high_scores(self) -> dict[str, int]:
        bird_id = BIRD_SPECS[0].id
        best = 0
        try:
            with open(self.highscore_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    best = max(best, int(data.get("high_score", 0) or 0))
                    by_bird = data.get("by_bird", {})
                    if isinstance(by_bird, dict):
                        for val in by_bird.values():
                            best = max(best, int(val or 0))
        except (OSError, ValueError, TypeError):
            pass
        return {bird_id: max(0, best)}

    def _save_high_scores(self) -> None:
        try:
            with open(self.highscore_path, "w", encoding="utf-8") as f:
                json.dump({"high_score": self.current_high_score, "by_bird": self.high_scores}, f, indent=2)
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
        self.pipeline = simplepbr.init(
            use_normal_maps=True,
            use_emission_maps=True,
            use_occlusion_maps=True,
            max_lights=6,
            msaa_samples=4,
            exposure=0.0,
        )
        apply_finish(self.pipeline)
        self.ambient = AmbientLight("ambient")
        self.render.set_light(self.render.attach_new_node(self.ambient))
        self.lamps = []
        self.lamp_rig = self.render.attach_new_node("lamps")
        for name, h, p in (("key", -45, -48), ("rim", 135, -25), ("edge", -120, -15)):
            lamp = DirectionalLight(name)
            node = self.lamp_rig.attach_new_node(lamp)
            node.set_hpr(h, p, 0)
            self.render.set_light(node)
            self.lamps.append(lamp)
        self._light_scene()

    def _light_scene(self, weather=None, outside=1.0):
        fill = (0.16, 0.17, 0.19)
        colors = ((2.25, 2.18, 2.02), (1.35, 1.55, 1.85), (0.62, 0.56, 0.48))
        if weather is not None:
            sun = {"CLEAR": 1.0, "RAIN_FOG": 0.43, "STORM": 0.31}[weather]
            daylight = (0.21, 0.265, 0.335) if weather == "CLEAR" else (0.119, 0.155, 0.20)
            sky = ((0.48, 0.51, 0.54), (2.88 * sun, 2.63 * sun, 2.27 * sun), (0.53, 0.61, 0.78))

            def blend(a, b):
                return tuple(x + (y - x) * outside for x, y in zip(a, b))

            fill = blend(fill, daylight)
            colors = [blend(a, b) for a, b in zip(colors, sky)]
        self.ambient.set_color((*fill, 1.0))
        for lamp, c in zip(self.lamps, colors):
            lamp.set_color((*c, 1.0))

    def _bind_controls(self):
        self.accept("mouse1", self._on_left_down)
        self.accept("mouse1-up", self._on_left_up)
        self.accept("mouse3", self._on_right_down)
        self.accept("mouse2", self._toggle_view)
        self.accept("v", self._toggle_view)
        self.accept("escape", self.toggle_pause)

    def _on_left_down(self):
        if self.mode == "GOGGLE_TRANSITION":
            self._finish_goggle_transition()
        elif self.mode == "FLIGHT":
            self.is_boosting = self.state.free_flight or self.state.battery > 0.0
        elif self.mode == "IMPACT_SEQUENCE":
            self._finish_impact_sequence()

    def _on_left_up(self):
        self.is_boosting = False

    def _on_right_down(self):
        if self.state.free_flight:
            self.toggle_pause()
        elif self.mode == "FLIGHT" and self.target is not None:
            self._skip_current_target(manual_skip=True)

    def _toggle_view(self):
        if self.mode == "FLIGHT" and self.state.free_flight:
            self.third_person = not self.third_person

    def toggle_pause(self):
        if self.mode == "HANGAR":
            if self.ui.popup:
                self.ui.toggle(None)
            elif self.hangar_step:
                self._prev_hangar_step()
        elif self.mode == "FLIGHT":
            self.mode = "PAUSED"
            self.controls.capture(False)
            self.is_boosting = False
            self.hud.set_visible(False)
            self.ui.flight_menu(self.gameover_ui)
        elif self.mode == "PAUSED":
            self.ui.clear(self.gameover_ui)
            self.controls.capture(True)
            self.hud.set_visible(True)
            self.mode = "FLIGHT"

    def _resize_ui(self, *args):
        aspect = self.get_aspect_ratio()
        self.hud.resize()
        scale = min(1.0, aspect / WIDTH)
        for root in (self.hangar_ui, self.result_ui, self.gameover_ui):
            root.set_scale(scale)
        if self.mode == "HANGAR":
            self.bay.layout(aspect, self.cam, self.camLens)

    def _jump_to_step(self, step: int):
        self.hangar_step = max(0, min(3, step))
        self._refresh_hangar_ui()

    def _prev_hangar_step(self):
        if self.hangar_step > 0:
            self.hangar_step -= 1
            self._refresh_hangar_ui()

    def _next_hangar_step(self):
        if self.hangar_step < 3:
            self.hangar_step += 1
            self._refresh_hangar_ui()
        else:
            self.start_mission()

    def _select_bomb(self, idx: int):
        self.bomb_idx = idx
        self._refresh_hangar_ui()

    def _select_battery(self, idx: int):
        self.battery_idx = idx
        self._refresh_hangar_ui()

    def _toggle_invert_y(self):
        self.invert_y = not self.invert_y
        self.ui.hangar()

    def _cycle_sensitivity(self):
        self.sensitivity = (self.sensitivity + 1) % 3
        self.ui.hangar()

    def _refresh_hangar_ui(self):
        self.ui.popup = None
        self.ui.hangar()
        self.bay.select(self.selected_bird, self.selected_bomb.bomb_count)
        self._resize_ui()

    def _clear_flight(self):
        if self.takeoff is not None:
            self.takeoff.destroy()
            self.takeoff = None
        if self.wing_fx is not None:
            self.wing_fx.destroy()
            self.wing_fx = None
        if self.chase_bird_np is not None:
            self.chase_bird_np.remove_node()
            self.chase_bird_np = None
        if self.target_np is not None:
            self.target_np.remove_node()
            self.target_np = None
        self.target = None
        if self.explosion_fx is not None:
            self.explosion_fx.destroy()
            self.explosion_fx = None
        self.third_person = False
        self.view_mix = 0.0

    def enter_hangar(self):
        self.controls.capture(False)
        self.mode = "HANGAR"
        self.hangar_step = 0
        self.is_boosting = False
        self.hud.reset_effects()
        self.hud.set_visible(False)
        self.ui.clear(self.result_ui)
        self.ui.clear(self.gameover_ui)
        self.world_root.hide()
        self._clear_flight()
        if self.rain_np is not None:
            self.rain_np.removeNode()
            self.rain_np = None
        self.set_background_color(0.04, 0.11, 0.24, 1.0)
        self.bay.root.show()
        self._light_scene()
        self.hangar_ui.show()
        self._refresh_hangar_ui()

    # ------------------------------------------------------------------
    # Launch, free flight and mission setup
    # ------------------------------------------------------------------
    def start_mission(self, skip_transition: bool = False, *, free_flight: bool = False):
        bird = self.selected_bird
        bat = self.selected_battery
        self._clear_flight()
        self.controls.begin_flight()
        self.hud.reset_effects()
        self.hud.set_visible(False)
        self.hangar_ui.hide()
        self.ui.clear(self.result_ui)
        self.ui.clear(self.gameover_ui)

        self.wave_index = 0
        self.pending_result = None
        self.is_boosting = False
        self.state = FlightState(
            free_flight=free_flight,
            pos=[0.0, 0.0, 410.0 if free_flight else 235.0],
            heading_deg=0.0,
            pitch_deg=0.0 if free_flight else -5.0,
            roll_deg=0.0,
            speed=bird.base_speed,
            battery=bat.capacity,
            max_battery=bat.capacity,
            durability=bird.max_durability,
            max_durability=bird.max_durability,
            high_score=0 if free_flight else self.current_high_score,
        )

        self.chase_bird_np = build_mechanical_bird(bird, 0)
        self.chase_bird_np.reparent_to(self.world_root)
        self.chase_bird_np.set_scale(self.bay.mount.get_sx())
        self.chase_bird_np.set_pos(*self.state.pos)
        self.chase_bird_np.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)
        self.chase_motion = ChaseMotion()
        self.wing_fx = WingEffects(self.chase_bird_np, bird.id, self.world_root)

        self.bay.root.hide()
        self.world_root.show()
        self._set_environment()
        if not free_flight:
            self._spawn_next_target()

        if skip_transition:
            self._finish_goggle_transition()
            return

        self.transition_t = 0.0
        self.mode = "GOGGLE_TRANSITION"
        self.takeoff = Takeoff(self)
        self._update_transition(0)

    def _finish_goggle_transition(self):
        if self.takeoff is not None:
            self.takeoff.destroy()
            self.takeoff = None
        if self.chase_bird_np is not None:
            self.chase_bird_np.hide()
        self.world_root.show()
        self._light_scene(self.weather.id)
        if self.rain_np:
            self.rain_np.set_shader_input("wet", WEATHER[self.weather.id][1])
        self.cam.set_pos(*self.state.pos)
        self.cam.set_hpr(self.state.heading_deg, self.state.pitch_deg, self.state.roll_deg)
        self.hud.reset_effects()
        self.hud.opacity(0.0)
        self.hud.set_visible(True)
        self.camLens.setFov(78)
        self.camLens.set_near_far(0.32, 8500.0)
        self.mode = "FLIGHT"
        self._set_alert("", 0.0)
        self.hud.update(
            self.state,
            self.selected_bird,
            self.selected_bomb,
            self.selected_battery,
            self.target,
            self.target_np,
            (0.0, 0.0),
        )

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
        airframe.paint(self.target_np, self.target.size, self.target.weather.id)
        airframe.pose(self.target_np, self.render)

    def _set_environment(self):
        weather = self.weather.id
        if self.terrain:
            self.terrain.destroy()
        self.terrain = Terrain(self.world_root, FLIGHT_TERRAIN.id, weather, self.state.pos)
        if self.cloud_np:
            self.cloud_np.remove_node()
        self.cloud_np = build_sky(self.world_root, weather)
        if self.rain_np:
            self.rain_np.remove_node()
        self.rain_np = build_rain(self.world_root, weather)
        if self.mode == "FLIGHT":
            self._light_scene(weather)

    def _update_environment(self, dt):
        self.scene_time += dt
        if self.rain_np:
            self.rain_np.set_shader_input("seconds", self.scene_time)
        if self.terrain:
            self.terrain.update(self.cam.get_pos(), self.scene_time)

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
            f"乱気流による損傷    -{dmg:.1f}",
            2.0,
        )
        self._spawn_next_target()

    def _trigger_strike(
        self, hit_precision: float, hit_part: HitPartSpec | None = None, skip_impact_anim: bool = False
    ):
        if self.target is None:
            return
        self.controls.capture(False)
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

        self.mode = "IMPACT_SEQUENCE"
        self.wing_fx.destroy()
        self.wing_fx = None
        self.impact_t = 0.0
        self.hud.set_visible(False)
        self.hud.letterbox.show()
        self.hud.transition(0.91, (1.0, 0.895, 0.73))
        if self.explosion_fx:
            self.explosion_fx.destroy()
        # Store the contact in the airplane frame so the plume follows its bank.
        contact = self.target_np.get_relative_point(self.world_root, Vec3(*self.state.pos))
        scale = self.target.size.scale
        self.fx_anchor = Vec3(
            max(-11.0 * scale, min(11.0 * scale, contact.x)),
            max(-9.0 * scale, min(9.0 * scale, contact.y)),
            max(-1.0, min(1.0, contact.z)),
        )
        if abs(self.fx_anchor.x) < 2.0 * scale:
            self.fx_anchor.x = (-1.0 if contact.x <= 0.0 else 1.0) * 1.54 * scale
            self.fx_anchor.z = 0.59 * scale
        self.explosion_fx = ExplosionEffect(
            self.world_root,
            self.world_root.get_relative_point(self.target_np, self.fx_anchor),
            result.outcome == "CRASH",
        )
        self._replay_camera(0.0)

    def _finish_impact_sequence(self):
        if self.pending_result is None:
            return
        self.hud.reset_effects()
        self.hud.set_visible(False)
        self.mode = "STRIKE_RESULT"
        self._show_strike_result_ui(self.pending_result, self.pending_is_new_record)

    def _show_strike_result_ui(self, result: StrikeResult, is_new_record: bool):
        self.calc_t = 0.0
        root = self.result_ui
        self.ui.clear(root)
        fade(root, -3.0, -1.78, -1.7, 1.7, 0.97, 0.97)
        fade(root, -1.78, -0.39, -1.7, 1.7, 0.97, 0.87)
        fade(root, -0.39, 0.54, -1.7, 1.7, 0.87, 0.0)
        x, right = -1.57, -0.445
        word(root, self.font, "飛行結果", x, 0.728, 0.083)
        word(
            root,
            self.font,
            "墜落" if result.outcome == "CRASH" else "不時着",
            right,
            0.739,
            0.05,
            GOLD,
            RIGHT,
        )
        rect(root, x, 0.644, right - x, 0.005, GOLD)
        self.calc_total_np = word(root, self.ui.digits, "0", x, 0.405, 0.155)
        self.rank_badge_np = word(root, self.ui.digits, "", right, 0.414, 0.106, GOLD, RIGHT)
        self.new_record_frame = word(
            root, self.font, "記録更新" if is_new_record else "今回のスコア", x, 0.31, 0.04, STEEL
        )
        word(root, self.font, f"最高記録    {self.current_high_score:,} pt", right, 0.31, 0.04, WHITE, RIGHT)
        rows = (
            (result.plane_name, result.size_multiplier),
            (f"高度    {result.altitude_m:.0f} m", result.alt_multiplier),
            (result.terrain_name, result.terrain_multiplier),
            (result.weather_name, result.weather_multiplier),
            (result.hit_part_name, result.part_multiplier),
            ("結果ボーナス", result.outcome_multiplier),
            ("バッテリー", result.battery_bonus),
        )
        self.bonus_rows = []
        for i, (title, value) in enumerate(rows):
            z = 0.144 - 0.098 * i
            row = root.attach_new_node("score row")
            word(row, self.font, title, x, z, 0.043, STEEL)
            word(row, self.font, f"× {value:.2f}", right, z, 0.043, WHITE, RIGHT)
            self.bonus_rows.append(row)
        rect(root, x, -0.504, right - x, 0.0025, HAIR)
        word(
            root,
            self.font,
            f"脱獄犯     {result.total_passengers} 名中 {result.casualties} 名死亡",
            x,
            -0.599,
            0.04,
            STEEL,
        )
        self.result_action_btn = self.ui.button(
            root, "スキップ", x, -0.776, right - x, 0.153, self._on_result_action_click, primary=True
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
        t = self.calc_t / self.calc_duration
        amount = 1.0 - (1.0 - t) ** 3
        self.calc_total_np.setText(f"{round(self.pending_result.total_points * amount):,} pt")
        rating = self.pending_prev_rating + (self.state.rating_score - self.pending_prev_rating) * amount
        self.rank_badge_np.setText(rating_grade_from_score(rating))
        for i, row in enumerate(self.bonus_rows):
            row.show() if t > i * 0.096 else row.hide()
        if t >= 1.0:
            self.result_action_btn["text"] = "タイトルへ戻る"
        if self.target_np and self.explosion_fx:
            # Retain the final camera frame beside the score breakdown.
            self._replay_camera(min(1.0, self.impact_t / self.impact_duration))
            self.cam.set_h(self.cam.get_h() + 8.4)

    def _enter_game_over(self):
        self.controls.capture(False)
        self.mode = "GAME_OVER"
        self.is_boosting = False
        self.hud.set_visible(False)
        root = self.gameover_ui
        if self.state.free_flight:
            self.ui.flight_menu(root, finished=True)
            return
        self.ui.clear(root)
        fade(root, -4, 4, -2, 2, 0.84, 0.51, True)
        word(root, self.font, "飛行終了", 0, 0.321, 0.11, WHITE, CENTER)
        word(root, self.font, self.state.game_over_reason, 0, 0.119, 0.05, GOLD, CENTER)
        grade = rating_grade_from_score(self.state.rating_score)
        word(
            root,
            self.font,
            f"評価   {grade}        機体記録   {self.current_high_score:,} pt",
            0,
            -0.115,
            0.049,
            WHITE,
            CENTER,
        )
        word(
            root,
            self.font,
            f"通過   {self.state.skipped_planes}        今回最高   {self.state.run_best_score:,} pt",
            0,
            -0.224,
            0.044,
            STEEL,
            CENTER,
        )
        self.ui.button(root, "タイトルへ戻る", -0.42, -0.555, 0.84, 0.16, self.enter_hangar, primary=True)

    def _update_transition(self, dt: float):
        self.transition_t += min(dt, 0.05)
        outside = self.takeoff.pose(min(self.transition_t, self.transition_duration))
        self._light_scene(self.weather.id, outside)
        if self.rain_np:
            self.rain_np.set_shader_input("wet", WEATHER[self.weather.id][1] * outside)
        self._update_environment(dt)
        if self.transition_t >= self.transition_duration - 1e-6:
            self._finish_goggle_transition()

    def _flight_camera(self, dt):
        state = self.state
        self.view_mix = max(0.0, min(1.0, self.view_mix + (dt if self.third_person else -dt) / 0.9))
        amount = smooth(self.view_mix)
        position = Vec3(*state.pos)
        follow_camera(
            self.cam,
            self.chase_bird_np,
            position,
            (state.heading_deg, state.pitch_deg, state.roll_deg),
            amount,
            self.chase_motion,
            dt,
            state.is_boosting,
        )
        # Camera shake must never move the wingtip history.
        shake = state.turbulence_shake
        if shake > 0.02:
            self.cam.set_x(self.cam.get_x() + self.rng.uniform(-shake, shake) * 0.55)
            self.cam.set_z(self.cam.get_z() + self.rng.uniform(-shake, shake) * 0.55)
        self.wing_fx.update(state, dt)
        watch_track = bool(
            state.free_flight
            and self.mouseWatcherNode is not None
            and self.mouseWatcherNode.is_button_down(KeyboardButton.ascii_key("c"))
        )
        self.chase_motion.show_track(self.cam, self.chase_bird_np, watch_track)
        target_fov = (92.0 if state.is_boosting else 78.0) - 12 * amount
        fov = self.camLens.get_fov()[0]
        self.camLens.set_fov(fov + (target_fov - fov) * (1.0 - math.exp(-7.0 * dt)))
        self.hud.opacity(0.0 if watch_track else smooth(state.flight_seconds / 0.32))
        self._update_environment(dt)

    def _replay_camera(self, progress):
        angle = math.radians(self.target.heading_deg)
        forward = Vec3(-math.sin(angle), math.cos(angle), 0)
        right = Vec3(math.cos(angle), math.sin(angle), 0)
        p = progress
        angle = math.radians(39.0 + 33.0 * p)
        scale = self.target.size.scale
        distance = (42.0 + 26.0 * p) * scale
        side = -1.0 if self.fx_anchor.x < 0 else 1.0
        offset = (forward * math.cos(angle) + right * side * math.sin(angle)) * distance
        offset.z = (4.0 + 7.0 * p) * scale
        self.cam.set_pos(self.target_np.get_pos() + offset)
        self.cam.look_at(self.target_np)
        kick = math.exp(-p * 22.0)
        self.cam.set_h(self.cam.get_h() + math.sin(p * 162.0) * kick * 1.6)
        self.cam.set_p(self.cam.get_p() + math.sin(p * 113.0) * kick)
        self.cam.set_r(3.4 * math.sin(3.0 * p) + math.cos(p * 122.0) * kick * 1.9)
        self.camLens.set_fov(57.0 - 10.0 * p)

    def _update_impact_sequence(self, dt: float):
        if self.target is None or self.target_np is None or self.pending_result is None:
            self._finish_impact_sequence()
            return
        dt = min(dt, 0.05)
        self.impact_t += dt
        p = min(1.0, self.impact_t / self.impact_duration)
        crash = self.pending_result.outcome == "CRASH"
        # Let the airplane coast through the flash. Its attitude changes
        # progressively, with a much shallower descent on a forced landing.
        u = p * p * (3.0 - 2.0 * p)
        bank = (31.0 * u if crash else 7.0 * u) + 2.25 * math.sin(p * 8.0)
        pitch = -(29.0 if crash else 5.0) * p**1.45
        heading = self.target.heading_deg + (10.0 if crash else 3.0) * u
        h = math.radians(heading)
        step = self.target.size.speed * dt
        self.target.pos[0] -= math.sin(h) * step
        self.target.pos[1] += math.cos(h) * step
        self.target.pos[2] -= step * math.sin(math.radians(-pitch)) + (10.0 if crash else 1.0) * p * dt
        self.target_np.set_pos(*self.target.pos)
        self.target_np.set_hpr(heading, pitch, bank)
        airframe.pose(
            self.target_np, self.render, self.fx_anchor, self.impact_t, crash, self.target.size.scale
        )
        if self.explosion_fx:
            point = self.world_root.get_relative_point(self.target_np, self.fx_anchor)
            self.explosion_fx.update(dt, point)
        self._replay_camera(p)
        self.hud.transition(0.9 * math.exp(-p * 42.0), (1.0, 0.895, 0.73))
        self._update_environment(dt)
        if p >= 1.0:
            self._finish_impact_sequence()

    def _update_task(self, task):
        dt = min(0.05, globalClock.getDt())  # noqa: F821 (Panda3D builtin)

        if self.mode in ("FLIGHT", "GOGGLE_TRANSITION"):
            self.controls.capture(True)
            if self.controls.window is not None and self.controls.center is None:
                self.is_boosting = False
                return task.cont

        if self.mode == "HANGAR":
            amplitude = 1.4 if self.hangar_step == 0 else 4.5
            desired = HANGAR_HEADING_IDLE + math.sin(task.time * 0.42) * amplitude
            current = self.bay.heading
            self.bay.turn(current + (desired - current) * min(1.0, dt * 6.0))
            return task.cont

        if self.mode == "GOGGLE_TRANSITION":
            self._update_transition(dt)
            return task.cont

        if self.mode == "IMPACT_SEQUENCE":
            self._update_impact_sequence(dt)
            return task.cont

        if self.mode == "STRIKE_RESULT":
            if self.calc_t < self.calc_duration:
                self._update_sequential_score_ui(dt)
            return task.cont

        if self.mode != "FLIGHT":
            return task.cont

        if self.alert_timer > 0.0:
            self.alert_timer = max(0.0, self.alert_timer - dt)
            if self.alert_timer == 0.0:
                self.alert_msg = ""

        yaw_rate, pitch_rate, roll_rate, space, mouse_norm = self.controls.read(
            self.mouseWatcherNode, self.sensitivity, self.invert_y, self.selected_bird
        )
        prev_pos = list(self.state.pos)

        step_elytra_physics(
            state=self.state,
            bird=self.selected_bird,
            bomb_load=self.selected_bomb,
            battery_cap=self.selected_battery,
            steer_yaw_rate=yaw_rate,
            steer_pitch_rate=pitch_rate,
            steer_roll_rate=roll_rate,
            is_boosting=self.is_boosting or space,
            dt=dt,
            weather=self.weather,
        )
        self.is_boosting = self.is_boosting and self.state.is_boosting

        if self.state.game_over:
            self._enter_game_over()
            return task.cont

        self._flight_camera(dt)
        if self.state.free_flight:
            self.hud.update(self.state, self.selected_bird, None, None, None, None, mouse_norm)
            return task.cont

        # Advance the transport.
        t_rad = math.radians(self.target.heading_deg)
        self.target.pos[0] += -math.sin(t_rad) * self.target.size.speed * dt
        self.target.pos[1] += math.cos(t_rad) * self.target.size.speed * dt
        self.target_np.set_pos(*self.target.pos)
        airframe.pose(self.target_np, self.render)

        # Swept part-by-part hit detection (windshield / engines / wings / tail / fuselage)
        hit_part = check_segment_plane_hit(prev_pos, self.state.pos, self.target, pad_radius=2.8)
        if hit_part is not None:
            self._trigger_strike(hit_precision=1.05, hit_part=hit_part)
            return task.cont

        # A loop can reverse the player's heading without either aircraft
        # passing the other. Measure the crossing along the transport's path.
        rel = Vec3(
            self.target.pos[0] - self.state.pos[0],
            self.target.pos[1] - self.state.pos[1],
            self.target.pos[2] - self.state.pos[2],
        )
        passed = rel.dot(Vec3(-math.sin(t_rad), math.cos(t_rad), 0.0))
        if passed > 26.0 or math.hypot(rel.x, rel.y) > 2350.0:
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
