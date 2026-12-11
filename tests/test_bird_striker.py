"""Unit and Panda3D offscreen integration tests for Bird Striker."""

from __future__ import annotations

import random

from game_logic import (
    BATTERY_CAP_SPECS,
    BIRD_SPECS,
    BOMB_LOAD_SPECS,
    PLANE_SIZE_SPECS,
    TERRAIN_SPECS,
    WEATHER_SPECS,
    FlightState,
    PlaneTarget,
    apply_wake_turbulence,
    compute_energy_drain_rate,
    evaluate_strike,
    step_elytra_physics,
)


def test_bomb_load_changes_energy_consumption():
    bird = BIRD_SPECS[0]
    light = BOMB_LOAD_SPECS[0]
    heavy = BOMB_LOAD_SPECS[-1]

    assert compute_energy_drain_rate(bird, heavy, False) > compute_energy_drain_rate(bird, light, False)
    assert compute_energy_drain_rate(bird, light, True) > compute_energy_drain_rate(bird, light, False)


def test_battery_depletion_forces_game_over():
    bird = BIRD_SPECS[0]
    bomb = BOMB_LOAD_SPECS[2]
    cap = BATTERY_CAP_SPECS[0]
    state = FlightState(battery=0.2, max_battery=cap.capacity, speed=50.0)

    step_elytra_physics(state, bird, bomb, cap, 0.0, 0.0, is_boosting=True, dt=0.05)
    assert state.battery == 0.0
    assert state.game_over is True
    assert "バッテリー切れ" in state.game_over_reason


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

    res_light = evaluate_strike(jumbo_target, bird, light_bomb, cap, impact_speed=40.0, hit_precision=0.7)
    res_heavy = evaluate_strike(jumbo_target, bird, heavy_bomb, cap, impact_speed=95.0, hit_precision=1.2)

    assert res_light.outcome == "EMERGENCY_LANDING"
    assert res_light.rating_delta < 0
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
    res_max = evaluate_strike(high_storm_city, bird, heavy_bomb, cap, impact_speed=95.0, hit_precision=1.2)
    assert res_max.total_points > res_heavy.total_points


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


def test_panda3d_offscreen_smoke():
    from main import BirdStrikerApp

    app = BirdStrikerApp(window_type="offscreen")
    try:
        assert app.mode == "HANGAR"
        app._select_bird(1)
        app._select_bomb(2)
        app._select_battery(0)
        app.start_mission()
        assert app.mode == "FLIGHT"
        assert app.target is not None

        # Step a few frames in flight
        app.is_boosting = True
        for _ in range(5):
            app.taskMgr.step()

        # Skip target -> wake turbulence
        app._skip_current_target(manual_skip=True)
        assert app.state.skipped_planes == 1 or app.mode == "GAME_OVER"

        if app.mode == "FLIGHT":
            app._trigger_strike(hit_precision=1.1)
            assert app.mode == "STRIKE_RESULT"
            app._continue_after_strike()
            assert app.mode == "FLIGHT"

        app.enter_hangar()
        assert app.mode == "HANGAR"
    finally:
        app.destroy()
