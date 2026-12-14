"""Unit and Panda3D offscreen integration tests for Bird Striker."""

from __future__ import annotations

import math
import random
from unittest.mock import Mock

from panda3d.core import KeyboardButton, LQuaterniond, WindowProperties
from flight_input import FlightInput

from game_logic import (
    BATTERY_CAP_SPECS,
    BIRD_SPECS,
    BOMB_LOAD_SPECS,
    HIT_PART_SPECS,
    PLANE_SIZE_SPECS,
    TERRAIN_SPECS,
    WEATHER_SPECS,
    FlightState,
    PlaneTarget,
    apply_wake_turbulence,
    check_segment_plane_hit,
    compute_energy_drain_rate,
    detect_plane_hit_part,
    estimate_live_strike_prediction,
    evaluate_strike,
    generate_plane_target,
    step_elytra_physics,
)


def test_bomb_load_changes_energy_consumption():
    bird = BIRD_SPECS[0]
    light = BOMB_LOAD_SPECS[0]
    heavy = BOMB_LOAD_SPECS[-1]

    assert compute_energy_drain_rate(bird, heavy, False) > compute_energy_drain_rate(bird, light, False)
    assert compute_energy_drain_rate(bird, light, True) > compute_energy_drain_rate(bird, light, False)


def test_battery_depletion_keeps_steering_and_disables_boost():
    bird = BIRD_SPECS[0]
    bomb = BOMB_LOAD_SPECS[2]
    cap = BATTERY_CAP_SPECS[0]
    state = FlightState(battery=0.2, max_battery=cap.capacity, speed=50.0)

    step_elytra_physics(state, bird, bomb, cap, 0.0, 0.0, is_boosting=True, dt=0.05)
    assert state.battery == 0.0
    assert not state.game_over and not state.is_boosting
    speed = state.speed
    for _ in range(200):
        step_elytra_physics(state, bird, bomb, cap, 0.2, 0.0, is_boosting=True, dt=0.05)
    assert not state.game_over and not state.is_boosting
    assert state.battery == 0.0 and state.unpowered_seconds >= 10.0
    assert state.heading_deg > 0 and state.pos[1] > 0
    assert state.speed < speed + 10.0
    assert 6.0 < state.pos[2] < 220.0
    for _ in range(2400):
        step_elytra_physics(state, bird, bomb, cap, 0.0, 0.0, False, 0.05)
    assert state.game_over and "地表" in state.game_over_reason


def test_glide_climbs_only_with_airspeed_or_thrust():
    load, cap = BOMB_LOAD_SPECS[1], BATTERY_CAP_SPECS[1]
    for bird in BIRD_SPECS:
        assert compute_energy_drain_rate(bird, load, True) > 25 * compute_energy_drain_rate(bird, load, False)
        state = FlightState(speed=bird.base_speed, pitch_deg=0)
        for _ in range(20):
            step_elytra_physics(state, bird, load, cap, 0, 1, False, 0.05)
        assert state.pos[2] < 220.0 and state.battery > cap.capacity - 2.0
        for _ in range(20):
            step_elytra_physics(state, bird, load, cap, 0, 1, True, 0.05)
        assert state.pos[2] > 220.0 and state.battery < cap.capacity - 20.0

        state = FlightState(speed=bird.base_speed, pitch_deg=-30, battery=0)
        for _ in range(20):
            step_elytra_physics(state, bird, load, cap, 0, -0.2, False, 0.05)
        dive_speed = state.speed
        assert dive_speed > bird.base_speed
        for _ in range(35):
            step_elytra_physics(state, bird, load, cap, 0, 1, False, 0.05)
            if state.pitch_deg >= 0:
                break
        assert state.pitch_deg >= 0
        low = state.pos[2]
        for _ in range(16):
            step_elytra_physics(state, bird, load, cap, 0, 1, False, 0.05)
        assert low < state.pos[2] < 220.0 and state.speed < dive_speed
        for _ in range(160):
            step_elytra_physics(state, bird, load, cap, 0, 1, False, 0.05)
        assert state.pitch_deg < 0.1


def test_elytra_dive_and_boost_physics():
    bird = BIRD_SPECS[0]
    bomb = BOMB_LOAD_SPECS[1]
    cap = BATTERY_CAP_SPECS[1]

    dive_state = FlightState(pitch_deg=-35.0, speed=45.0, battery=100.0, max_battery=100.0)
    step_elytra_physics(dive_state, bird, bomb, cap, 0.0, 0.0, is_boosting=False, dt=0.05)
    assert dive_state.speed > 45.0

    boost_state = FlightState(pitch_deg=0.0, speed=45.0, battery=100.0, max_battery=100.0)
    step_elytra_physics(boost_state, bird, bomb, cap, 0.0, 0.0, is_boosting=True, dt=0.05)
    assert boost_state.speed > 45.0
    assert boost_state.battery < 100.0


def test_crash_vs_emergency_landing_and_score_factors():
    bird = BIRD_SPECS[0]
    cap = BATTERY_CAP_SPECS[0]
    light_bomb = BOMB_LOAD_SPECS[0]
    heavy_bomb = BOMB_LOAD_SPECS[3]

    jumbo_target = PlaneTarget(
        wave_index=1,
        size=PLANE_SIZE_SPECS[3],
        weather=WEATHER_SPECS["CLEAR"],
        terrain=TERRAIN_SPECS["PLAINS"],
        altitude_m=130.0,
        passengers=450,
        pos=[0.0, 200.0, 130.0],
        heading_deg=0.0,
    )

    res_light = evaluate_strike(jumbo_target, bird, light_bomb, cap, impact_speed=60.0, hit_precision=0.7)
    res_heavy = evaluate_strike(
        jumbo_target,
        bird,
        heavy_bomb,
        cap,
        impact_speed=105.0,
        hit_precision=1.2,
        hit_part=HIT_PART_SPECS["WINDSHIELD"],
    )

    assert res_light.outcome == "EMERGENCY_LANDING"
    assert res_light.rating_delta <= -20.0
    assert "不時着" in res_light.rating_reason
    assert res_heavy.outcome == "CRASH"
    assert res_heavy.total_points > res_light.total_points

    # Higher altitude, city terrain, storm weather increase points
    high_storm_city = PlaneTarget(
        wave_index=2,
        size=PLANE_SIZE_SPECS[3],
        weather=WEATHER_SPECS["STORM"],
        terrain=TERRAIN_SPECS["CITY"],
        altitude_m=350.0,
        passengers=450,
        pos=[0.0, 200.0, 350.0],
        heading_deg=0.0,
    )
    res_max = evaluate_strike(
        high_storm_city,
        bird,
        heavy_bomb,
        cap,
        impact_speed=105.0,
        hit_precision=1.2,
        hit_part=HIT_PART_SPECS["WINDSHIELD"],
    )
    assert res_max.total_points > res_heavy.total_points


def test_head_on_spawn_and_hit_parts():
    target = generate_plane_target(
        wave_index=1,
        origin_pos=[0.0, 0.0, 220.0],
        heading_deg=0.0,
        rng=random.Random(7),
    )
    # Plane spawned ahead (+Y) and facing roughly 180 deg (head-on toward -Y)
    assert target.pos[1] > 300.0
    assert 165.0 <= target.heading_deg <= 195.0

    # Place a deterministic medium plane facing exact 180 deg at (0, 200, 200)
    s = PLANE_SIZE_SPECS[1].scale
    plane = PlaneTarget(
        wave_index=1,
        size=PLANE_SIZE_SPECS[1],
        weather=WEATHER_SPECS["CLEAR"],
        terrain=TERRAIN_SPECS["PLAINS"],
        altitude_m=200.0,
        passengers=180,
        pos=[0.0, 200.0, 200.0],
        heading_deg=180.0,
    )

    # Head-on: plane nose (+Y local) points toward -Y world
    windshield_hit = detect_plane_hit_part([0.0, 200.0 - 11.4 * s, 200.0 + 0.9 * s], plane)
    assert windshield_hit is not None and windshield_hit.id == "WINDSHIELD"

    # Left engine (-X local) maps to +X world when plane faces 180 deg
    left_eng_hit = detect_plane_hit_part([6.0 * s, 200.0, 200.0 - 1.3 * s], plane)
    assert left_eng_hit is not None and left_eng_hit.id == "LEFT_ENGINE"

    # Right engine (+X local) maps to -X world when plane faces 180 deg
    right_eng_hit = detect_plane_hit_part([-6.0 * s, 200.0, 200.0 - 1.3 * s], plane)
    assert right_eng_hit is not None and right_eng_hit.id == "RIGHT_ENGINE"

    # Outer wings
    left_wing_hit = detect_plane_hit_part([12.5 * s, 200.0 + 1.0 * s, 200.0], plane)
    assert left_wing_hit is not None and left_wing_hit.id == "LEFT_WING"

    right_wing_hit = detect_plane_hit_part([-12.5 * s, 200.0 + 1.0 * s, 200.0], plane)
    assert right_wing_hit is not None and right_wing_hit.id == "RIGHT_WING"

    # Tail (-Y local) maps to +Y world when plane faces 180 deg
    tail_hit = detect_plane_hit_part([0.0, 200.0 + 11.5 * s, 200.0 + 2.5 * s], plane)
    assert tail_hit is not None and tail_hit.id == "TAIL"

    # Swept collision catches fast head-on pass through windshield
    swept = check_segment_plane_hit(
        [0.0, 200.0 - 20.0 * s, 200.0 + 0.9 * s],
        [0.0, 200.0 - 5.0 * s, 200.0 + 0.9 * s],
        plane,
    )
    assert swept is not None and swept.id == "WINDSHIELD"

    # Windshield strike yields more points than fuselage strike
    bird = BIRD_SPECS[0]
    bomb = BOMB_LOAD_SPECS[1]
    cap = BATTERY_CAP_SPECS[1]
    res_ws = evaluate_strike(plane, bird, bomb, cap, impact_speed=75.0, hit_part=HIT_PART_SPECS["WINDSHIELD"])
    res_fus = evaluate_strike(plane, bird, bomb, cap, impact_speed=75.0, hit_part=HIT_PART_SPECS["FUSELAGE"])
    assert res_ws.total_points > res_fus.total_points

    # Live strike prediction reflects aimed part (windshield crash vs fuselage emergency landing)
    pred_ws, p_ws, req = estimate_live_strike_prediction(plane, bomb, bird_speed=65.0, aimed_part=HIT_PART_SPECS["WINDSHIELD"])
    pred_fus, p_fus, _ = estimate_live_strike_prediction(plane, bomb, bird_speed=65.0, aimed_part=HIT_PART_SPECS["FUSELAGE"])
    assert p_ws > p_fus
    assert pred_ws == "CRASH"
    assert pred_fus == "EMERGENCY_LANDING"
    assert req == plane.size.crash_threshold


def test_wake_turbulence_can_destroy_bird():
    swallow = BIRD_SPECS[2]  # low durability (68)
    jumbo = PlaneTarget(
        wave_index=1,
        size=PLANE_SIZE_SPECS[3],
        weather=WEATHER_SPECS["STORM"],
        terrain=TERRAIN_SPECS["OCEAN"],
        altitude_m=220.0,
        passengers=500,
        pos=[0.0, 200.0, 220.0],
        heading_deg=0.0,
    )
    state = FlightState(durability=30.0, max_durability=swallow.max_durability)
    dmg, shake = apply_wake_turbulence(state, swallow, jumbo, lateral_distance=10.0, rng=random.Random(42))
    assert dmg > 0
    assert shake > 0
    assert state.durability == 0.0
    assert state.game_over is True


def test_relative_mouse_and_keyboard():
    win = Mock()
    props = WindowProperties()
    props.set_size(1280, 720)
    props.set_foreground(True)
    win.get_properties.return_value = props
    pointer = win.get_pointer.return_value

    def move(index, x, y):
        pointer.get_x.return_value = x
        pointer.get_y.return_value = y
        return True

    win.move_pointer.side_effect = move
    move(0, 244, 620)
    controls = FlightInput(win)
    controls.capture(True)
    request = win.request_properties.call_args.args[0]
    assert request.get_cursor_hidden() and request.get_mouse_mode() == WindowProperties.M_confined
    assert controls.center == (640, 360)
    assert controls.read(None, 1 / 60, 1, False)[:2] == (0, 0)
    move(0, 660, 342)
    yaw, pitch, *_ = controls.read(None, 1 / 60, 1, False)
    assert yaw < 0 and pitch > 0
    assert pointer.get_x() == 640 and pointer.get_y() == 360
    for _ in range(60):
        yaw, pitch, *_ = controls.read(None, 1 / 60, 1, False)
    assert max(abs(yaw), abs(pitch)) < 0.0001
    watcher = Mock()
    keys = {KeyboardButton.ascii_key(k) for k in "sdq"} | {KeyboardButton.space()}
    watcher.is_button_down.side_effect = keys.__contains__
    assert controls.read(watcher, 1 / 60, 1, True)[:4] == (0.52, 1, 1, True)
    props.set_foreground(False)
    controls.capture(True)
    assert controls.center is None
    request = win.request_properties.call_args.args[0]
    assert not request.get_cursor_hidden() and request.get_mouse_mode() == WindowProperties.M_absolute


def test_boost_loops_and_rolls_are_continuous():
    for bird in BIRD_SPECS:
        for pitch, roll, factor in ((1, 0, 1.2), (0, 1, 2.1)):
            state = FlightState(speed=bird.base_speed, pitch_deg=0)
            previous = LQuaterniond()
            inverted = False
            dt = 1 / 60
            duration = 360 / (bird.turn_rate * factor) + 0.08
            for _ in range(round(duration / dt)):
                step_elytra_physics(
                    state,
                    bird,
                    BOMB_LOAD_SPECS[1],
                    BATTERY_CAP_SPECS[1],
                    0,
                    pitch,
                    True,
                    dt,
                    steer_roll_rate=roll,
                )
                q = LQuaterniond()
                q.set_hpr((state.heading_deg, state.pitch_deg, state.roll_deg))
                assert abs(q.dot(previous)) > 0.998
                inverted |= q.get_up().z < -0.97
                previous = q
            assert inverted and q.get_up().z > 0.99 and q.get_forward().y > 0.99
            assert not state.game_over and state.battery > 0


def test_bank_then_pull_turns_towards_the_lower_wing():
    for bird in BIRD_SPECS:
        for side in (-1, 1):
            for fps in (30, 120):
                state = FlightState(speed=bird.base_speed, pitch_deg=0, free_flight=True)
                load, cap = BOMB_LOAD_SPECS[1], BATTERY_CAP_SPECS[1]
                # Stop rolling near 80 degrees, then pull on the local wing axis.
                while abs(state.roll_deg) < 74:
                    step_elytra_physics(state, bird, load, cap, 0, 0, True, 1 / fps, steer_roll_rate=side)
                    assert state.flight_seconds < 1.0
                for _ in range(round(85 * fps / (bird.turn_rate * 1.2))):
                    step_elytra_physics(state, bird, load, cap, 0, 1, True, 1 / fps)
                assert state.pos[0] * side > 20
                assert -math.sin(math.radians(state.heading_deg)) * side > 0.92
                assert abs(state.pitch_deg) < 20
                for _ in range(3 * fps):
                    step_elytra_physics(state, bird, load, cap, 0, 0, False, 1 / fps)
                assert abs(state.pitch_deg) < 1 and abs(state.roll_deg) < 1


def test_free_flight_unlimited_power():
    state = FlightState(pitch_deg=0, free_flight=True)
    for _ in range(2401):
        step_elytra_physics(
            state, BIRD_SPECS[0], BOMB_LOAD_SPECS[-1], BATTERY_CAP_SPECS[-1], 0, 0, True, 0.05
        )
    assert state.battery == state.max_battery and state.is_boosting
    assert state.unpowered_seconds == 0 and state.flight_time == "02:00"
    assert state.distance_m > 10000 and not state.game_over


def test_panda3d_offscreen_smoke(tmp_path):
    from main import BirdStrikerApp

    hs_file = tmp_path / "highscore.json"
    app = BirdStrikerApp(window_type="offscreen", highscore_path=str(hs_file))
    try:
        assert app.mode == "HANGAR"
        assert app.hangar_step == 0
        assert app.current_high_score == 0
        app._next_hangar_step()  # -> Step 1 (Bird)
        assert app.hangar_step == 1
        app._select_bird(1)  # Eagle
        app._next_hangar_step()  # -> Step 2 (Bomb)
        assert app.hangar_step == 2
        app._select_bomb(2)
        app._next_hangar_step()  # -> Step 3 (Battery)
        assert app.hangar_step == 3
        app._select_battery(0)
        app._next_hangar_step()  # -> Step 4 (Confirm)
        assert app.hangar_step == 4
        app._next_hangar_step()  # -> Launch!
        assert app.mode == "GOGGLE_TRANSITION"
        assert app.target is not None

        # Step through the 3rd-person -> 1st-person goggle transition animation
        rig = app.takeoff
        ankle = rig.gear.foot.get_pos(rig.room)
        for _ in range(math.ceil(app.transition_duration / 0.05)):
            app._update_transition(0.05)
            if app.transition_t < rig.LIFTOFF:
                assert (rig.gear.foot.get_pos(rig.room) - ankle).length() < 0.001
            elif 1.7 < app.transition_t < 2.5:
                assert rig.gear.foot.get_z(rig.room) > ankle.z + 0.5
            if app.mode == "FLIGHT":
                break
        assert app.mode == "FLIGHT"
        assert rig.room.is_empty()
        app.toggle_pause()
        assert app.mode == "PAUSED"
        app.toggle_pause()
        assert app.mode == "FLIGHT" and not app.state.free_flight

        # Looking back mid-loop must not advance the wave or change scenery.
        wave = app.wave_index
        app.state.heading_deg = 180
        app.taskMgr.step()
        assert app.wave_index == wave
        app.state.heading_deg = 0

        # Step a few frames in flight
        app.is_boosting = True
        for _ in range(5):
            app.taskMgr.step()

        # Skip target -> wake turbulence
        app._skip_current_target(manual_skip=True)
        assert app.state.skipped_planes == 1 or app.mode == "GAME_OVER"

        if app.mode == "FLIGHT":
            app.state.battery = 0.0
            app._on_left_down()
            app.taskMgr.step()
            assert app.mode == "FLIGHT" and not app.is_boosting
            assert "滑空" in app.hud.status.getText()
            app._trigger_strike(hit_precision=1.1, hit_part=HIT_PART_SPECS["WINDSHIELD"])
            assert app.mode == "IMPACT_SEQUENCE"

            # Step through impact & falling plane animation
            for _ in range(60):
                app._update_impact_sequence(0.05)
                if app.mode == "STRIKE_RESULT":
                    break
            assert app.mode == "STRIKE_RESULT"
            assert app.state.durability == 0.0
            assert app.state.birds_lost == 1
            assert app.current_high_score == app.state.last_strike_score
            # Other bird's individual high score remains untouched (0)
            assert app.high_scores[BIRD_SPECS[0].id] == 0
            assert app.state.new_record is True
            assert hs_file.exists()

            # Step sequential score calculation UI and return to Title screen!
            app._update_sequential_score_ui(1.0)
            app._on_result_action_click()  # fast-forward
            assert app.calc_t >= app.calc_duration
            app._on_result_action_click()  # return to Title screen
            assert app.mode == "HANGAR"
            assert app.hangar_step == 0

            # Relaunching from Title resets durability & battery to full and replays 3P->1P
            app.start_mission(skip_transition=False)
            assert app.mode == "GOGGLE_TRANSITION"
            assert app.state.durability == app.selected_bird.max_durability
            assert app.state.battery == app.state.max_battery
            for _ in range(math.ceil(app.transition_duration / 0.05)):
                app._update_transition(0.05)
                if app.mode == "FLIGHT":
                    break
            assert app.mode == "FLIGHT"

        app.enter_hangar()
        assert app.mode == "HANGAR"

        old_scores = hs_file.read_bytes() if hs_file.exists() else None
        app.ui.toggle("free")
        app.ui._cycle_free("bird_idx", (0, 1, 2), 1)
        app.free_weather = "STORM"
        app.start_mission(free_flight=True)
        assert app.target is None and app.target_np is None and app.wave_index == 0
        assert app.weather.id == "STORM" and app.rain_np
        for _ in range(math.ceil(app.transition_duration / 0.05) - 1):
            app._update_transition(0.05)
        start = app.cam.get_pos()
        app._update_transition(0.05)
        assert app.mode == "FLIGHT" and app.takeoff is None
        assert (start - app.cam.get_pos()).length() <= app.selected_bird.base_speed * 0.05 + 0.1
        assert app.chase_bird_np.is_hidden() and app.hud.supplies.is_hidden()
        app._toggle_view()
        app._on_left_down()
        app.taskMgr.step()
        assert app.state.is_boosting
        for _ in range(20):
            app._flight_camera(0.05)
        assert not app.chase_bird_np.is_hidden()
        app._on_right_down()
        seconds = app.state.flight_seconds
        app.taskMgr.step()
        assert app.mode == "PAUSED" and app.state.flight_seconds == seconds
        app.toggle_pause()
        assert app.mode == "FLIGHT" and not app.is_boosting
        app.state.pos[2] = 5
        app.taskMgr.step()
        assert app.mode == "GAME_OVER" and app.state.game_over
        app.start_mission(free_flight=True)
        app._on_left_down()
        assert app.mode == "FLIGHT" and not app.third_person
        assert app.state.flight_seconds == 0 and app.state.distance_m == 0
        assert (hs_file.read_bytes() if hs_file.exists() else None) == old_scores
        app.enter_hangar()
        app.start_mission(skip_transition=True)
        assert app.target and not app.state.free_flight and not app.hud.supplies.is_hidden()
    finally:
        app.destroy()
