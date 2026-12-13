"""Unit and Panda3D offscreen integration tests for Bird Striker."""

from __future__ import annotations

import random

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
        assert state.pos[2] < 220.0 and state.battery > 128.0
        for _ in range(20):
            step_elytra_physics(state, bird, load, cap, 0, 1, True, 0.05)
        assert state.pos[2] > 220.0 and state.battery < 110.0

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
        for _ in range(50):
            app._update_transition(0.05)
            if app.mode == "FLIGHT":
                break
        assert app.mode == "FLIGHT"

        # A stationary launch click must not steer the first flight frame.
        class Pointer:
            def hasMouse(self):
                return True

            def getMouse(self):
                from panda3d.core import Point2
                return Point2(-.49, -.77)

        watcher = app.mouseWatcherNode
        app.mouseWatcherNode = Pointer()
        app.launch_cursor = (-.49, -.77)
        assert app._read_mouse_steer()[:2] == (0.0, 0.0)
        app.launch_cursor = (-.30, -.40)
        assert app._read_mouse_steer()[1] < 0.0
        assert app.launch_cursor is None
        app.mouseWatcherNode = watcher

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
            for _ in range(50):
                app._update_transition(0.05)
                if app.mode == "FLIGHT":
                    break
            assert app.mode == "FLIGHT"

        app.enter_hangar()
        assert app.mode == "HANGAR"
    finally:
        app.destroy()
