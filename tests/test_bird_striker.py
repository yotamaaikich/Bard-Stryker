"""Unit and Panda3D offscreen integration tests for Bird Striker."""

from __future__ import annotations

import math
import random
from unittest.mock import Mock

from panda3d.core import (
    DataGraphTraverser,
    KeyboardButton,
    LQuaterniond,
    MouseWatcher,
    NodePath,
    PerspectiveLens,
    Point2,
    Quat,
    Vec2,
    Vec3,
    VirtualMouse,
    WindowProperties,
)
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
            step_elytra_physics(state, bird, load, cap, 0, 0.5, False, 0.05)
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
    foam_bird = BIRD_SPECS[0]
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
    state = FlightState(durability=20.0, max_durability=foam_bird.max_durability)
    dmg, shake = apply_wake_turbulence(state, foam_bird, jumbo, lateral_distance=10.0, rng=random.Random(42))
    assert dmg > 0
    assert shake > 0
    assert state.durability == 0.0
    assert state.game_over is True


def mouse_window():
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
    return win, props, move


def test_absolute_stick_warps_only_at_launch():
    bird = BIRD_SPECS[0]
    win, props, move = mouse_window()
    controls = FlightInput(win)
    controls.begin_flight()
    request = win.request_properties.call_args.args[0]
    assert request.get_cursor_hidden() and request.get_mouse_mode() == WindowProperties.M_confined
    assert controls.center == (640, 360)
    move(0, 652, 345)
    assert controls.read(None, 1, False, bird)[:2] == (0, 0)
    move(0, 740, 252)
    yaw, pitch, *_ = controls.read(None, 1, False, bird)
    assert yaw < 0 and pitch > 0
    for _ in range(60):
        controls.capture(True)
        assert controls.read(None, 1, False, bird)[:2] == (yaw, pitch)
    assert controls.read(None, 1, True, bird)[:2] == (yaw, -pitch)
    watcher = Mock()
    keys = {KeyboardButton.ascii_key(k) for k in "sdq"} | {KeyboardButton.space()}
    watcher.is_button_down.side_effect = keys.__contains__
    assert controls.read(watcher, 1, True, bird)[:4] == (0.52, 1, 1, True)
    keys.clear()
    assert controls.read(watcher, 1, False, bird)[:2] == (0, 0)
    props.set_foreground(False)
    controls.capture(True)
    assert controls.center is None
    request = win.request_properties.call_args.args[0]
    assert not request.get_cursor_hidden() and request.get_mouse_mode() == WindowProperties.M_absolute
    props.set_foreground(True)
    move(0, 1100, 255)
    controls.capture(True)
    assert controls.read(None, 1, False, bird)[:2] == (0, 0)
    props.set_size(1600, 900)
    controls.capture(True)
    controls.capture(False)
    controls.capture(True)
    win.move_pointer.assert_called_once_with(0, 640, 360)
    controls.begin_flight()
    assert win.move_pointer.call_count == 2 and controls.center == (800, 450)


def test_mouse_precision_across_birds_and_window_sizes():
    from flight_input import MOUSE_GAIN

    for width, height in ((1280, 720), (1920, 1080)):
        win, props, move = mouse_window()
        props.set_size(width, height)
        controls = FlightInput(win)
        controls.begin_flight()
        cx, cy = controls.center
        ox = 160 * width // 1280
        oy = 100 * height // 720
        for bird in BIRD_SPECS:
            move(0, cx - ox, cy - oy)
            low_x, std_x, high_x = [controls.read(None, s, False, bird)[0] for s in range(3)]
            low_y, std_y, high_y = [controls.read(None, s, False, bird)[1] for s in range(3)]
            assert 0 < low_x < std_x < high_x < 0.04
            assert 0 < low_y < std_y < high_y < 0.04
            # Calm micro-aiming near center (< 1.5 deg/s at 100 px vertical offset on 720p)
            assert 0.3 < std_y * bird.turn_rate < 1.5
            move(0, cx + ox, cy + oy)
            assert controls.read(None, 1, False, bird)[:2] == (-std_x, -std_y)
            move(0, cx, 1)
            for s in range(3):
                assert abs(controls.read(None, s, False, bird)[1] - MOUSE_GAIN[s]) < 1e-6


def test_fine_corrections_and_short_taps_at_different_frame_rates():
    bird = BIRD_SPECS[0]
    for fps in (30, 60, 120, 240):
        state = FlightState(speed=bird.base_speed, pitch_deg=0, free_flight=True)

        def steer(command):
            step_elytra_physics(
                state, bird, BOMB_LOAD_SPECS[1], BATTERY_CAP_SPECS[1], command, 0, False, 1 / fps
            )

        for _ in range(fps):
            steer(0.01)
        assert 0.48 < state.heading_deg < 0.56
        for _ in range(fps // 10):
            steer(1)
        assert 0.5 < state.yaw_input < 0.6
        for _ in range(fps // 10):
            steer(0)
        assert state.yaw_input < 0.025


def test_s_or_mouse_alone_loops_from_cruise():
    for keyboard in (True, False):
        vm = VirtualMouse("input")
        vm.set_window_size(1280, 720)
        root = NodePath("test")
        watcher = MouseWatcher("keys")
        root.attach_new_node(vm).attach_new_node(watcher)
        if keyboard:
            vm.press_button(KeyboardButton.ascii_key("s"))
        DataGraphTraverser().traverse(root.node())
        win, _, move = mouse_window()
        controls = FlightInput(win)
        controls.begin_flight()
        move(0, 880 if keyboard else 645, 85 if keyboard else 20)
        sens = 1 if keyboard else 2
        expected_pitch = 1.0 if keyboard else 0.72
        for free in (True, False):
            for bird in BIRD_SPECS:
                for fps in (30, 120):
                    state = FlightState(speed=bird.base_speed, pitch_deg=0 if free else -5, free_flight=free)
                    last = LQuaterniond()
                    last.set_hpr((0, state.pitch_deg, 0))
                    inverted = helped = descending = False
                    for _ in range(11 * fps):
                        yaw, pitch, roll, boost, _ = controls.read(watcher, sens, False, bird)
                        assert not boost and yaw == 0 and roll == 0 and abs(pitch - expected_pitch) < 1e-6
                        step_elytra_physics(
                            state,
                            bird,
                            BOMB_LOAD_SPECS[1],
                            BATTERY_CAP_SPECS[1],
                            yaw,
                            pitch,
                            boost,
                            1 / fps,
                            WEATHER_SPECS["STORM"],
                            roll,
                        )
                        q = LQuaterniond()
                        q.set_hpr((state.heading_deg, state.pitch_deg, state.roll_deg))
                        assert abs(q.dot(last)) > 0.998
                        last = q
                        helped |= state.auto_boost and state.pitch_deg > 45
                        inverted |= q.get_up().z < -0.99
                        descending |= inverted and q.get_forward().z < -0.95 and not state.is_boosting
                        if descending and q.get_forward().y > 0.999 and q.get_up().z > 0.999:
                            break
                    assert helped and inverted and descending and q.get_up().z > 0.999
                    if free:
                        assert abs(state.pos[2] - 220) < (8 if keyboard else 20)
                    assert (state.battery == state.max_battery) == free
                    assert not state.game_over
        # Verify default "標準" mouse sensitivity never accidentally flips into an auto-boost loop!
        if not keyboard:
            calm_state = FlightState(speed=BIRD_SPECS[0].base_speed, pitch_deg=0, free_flight=True)
            for _ in range(180):
                yaw, pitch, roll, boost, _ = controls.read(watcher, 1, False, BIRD_SPECS[0])
                assert abs(pitch - 0.45) < 1e-6
                step_elytra_physics(
                    calm_state,
                    BIRD_SPECS[0],
                    BOMB_LOAD_SPECS[1],
                    BATTERY_CAP_SPECS[1],
                    yaw,
                    pitch,
                    boost,
                    1 / 60,
                    WEATHER_SPECS["STORM"],
                    roll,
                )
            assert not calm_state.auto_boost and calm_state.pitch_deg < 45
        win.move_pointer.assert_called_once_with(0, 640, 360)


def test_automatic_boost_must_be_held_and_requires_power():
    bird = BIRD_SPECS[0]
    state = FlightState(speed=bird.base_speed, pitch_deg=0)

    def pull(value):
        step_elytra_physics(state, bird, BOMB_LOAD_SPECS[1], BATTERY_CAP_SPECS[1], 0, value, False, 0.05)

    pull(1)
    pull(1)
    assert not state.is_boosting
    pull(1)
    assert state.is_boosting and state.auto_boost
    pull(0)
    assert not state.is_boosting and not state.auto_boost
    state.battery = 0
    for _ in range(45):
        pull(1)
        assert not state.is_boosting and not state.auto_boost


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


def test_buildings_clear_the_road_and_balconies_fit_their_block():
    from city import CROSSINGS, PERIOD, STREETS, lots

    rng = random.Random(415)
    assert STREETS[-1][0] - STREETS[0][0] == CROSSINGS[-1][0] - CROSSINGS[0][0] == PERIOD
    assert (0, 11.2) in STREETS
    for left, right in zip(STREETS, STREETS[1:]):
        for bottom, top in zip(CROSSINGS, CROSSINGS[1:]):
            for lot in lots(rng, left, right, bottom, top):
                overhang = 2.25 if lot.apartment else 0
                assert left[0] + left[1] < lot.x - lot.w / 2 - overhang
                assert right[0] - right[1] > lot.x + lot.w / 2 + overhang
                assert bottom[0] + bottom[1] < lot.y - lot.d / 2 - overhang
                assert top[0] - top[1] > lot.y + lot.d / 2 + overhang


def test_chase_bank_settles_without_affecting_first_person():
    from takeoff import ChaseMotion, follow_camera

    world = NodePath("flight")
    cam, bird = world.attach_new_node("camera"), world.attach_new_node("bird")
    eye = Vec3(5, 10, 160)
    for side in (-1, 1):
        motion = ChaseMotion()
        for frame in range(61):
            hpr = (side * frame * 0.75, 0, 0)
            follow_camera(cam, bird, eye, hpr, 1, motion, 1 / 60)
        bank = side * bird.get_quat(cam).get_right().z
        assert 0.12 < bank < 0.35
        follow_camera(cam, bird, eye, hpr, 1, motion, 1 / 60)
        assert 0.7 * bank < side * bird.get_quat(cam).get_right().z < bank
        follow_camera(cam, bird, eye, hpr, 0, motion, 1 / 60)
        assert bird.is_hidden() and bird.get_pos() == eye == cam.get_pos()
        assert (cam.get_hpr() - Vec3(*hpr)).length() < 0.001
        for _ in range(120):
            follow_camera(cam, bird, eye, hpr, 1, motion, 1 / 60)
        assert abs(bird.get_quat(cam).get_right().z) < 0.001 and motion.pullback < 0.05

    motion = ChaseMotion()
    for angle in range(0, 361, 2):
        q = Quat()
        q.set_hpr((0, angle, 0))
        previous = cam.get_quat()
        follow_camera(cam, bird, eye, q.get_hpr(), 1, motion, 1 / 45)
        if angle:
            assert abs(previous.dot(cam.get_quat())) > 0.999
        if angle in (90, 270):
            assert bird.get_quat(cam).get_right().z * (1 if angle == 90 else -1) > 0.05


def test_both_wakes_curve_on_screen_in_a_turn_and_loop():
    from takeoff import ChaseMotion, follow_camera
    from wing_fx import WingEffects

    spec = BIRD_SPECS[0]
    for fps in (30, 120):
        for yaw, pitch in ((0.52, 0), (0, 1)):
            world = NodePath("flight")
            cam, bird = world.attach_new_node("camera"), world.attach_new_node("bird")
            motion, fx = ChaseMotion(), WingEffects(bird, spec.id, world)
            state = FlightState(speed=spec.base_speed, pitch_deg=0, free_flight=True)
            dt = 1 / fps
            for _ in range(2 * fps):
                step_elytra_physics(
                    state, spec, BOMB_LOAD_SPECS[1], BATTERY_CAP_SPECS[1], yaw, pitch, False, dt
                )
                hpr = (state.heading_deg, state.pitch_deg, state.roll_deg)
                follow_camera(cam, bird, Vec3(*state.pos), hpr, 1, motion, dt, state.is_boosting)
                fx.update(state, dt)
            fx.update(state, 0)  # Same simulation timestamp during a view update.
            lens = PerspectiveLens()
            lens.set_aspect_ratio(16 / 9)
            lens.set_fov(80 if state.is_boosting else 66)
            for tip, trail in fx.trails:
                assert not trail.node.is_hidden()
                assert state.flight_seconds - trail.samples[-1][0] > 1.55
                path = trail._curve(state.flight_seconds)
                assert path[0][0] == world.get_relative_point(bird, tip)
                assert len(path) <= trail.COUNT + trail.EXTRA
                # A curved world path can still look straight from behind.
                # Measure the bow of the visible portion in a 1280x720 frame.
                points = []
                for position, _, _ in path:
                    p = Point2()
                    if not lens.project(cam.get_relative_point(world, position), p):
                        break
                    points.append(Point2(p.x * 640, p.y * 360))
                assert len(points) >= 6
                chord = points[-1] - points[0]
                normal = Vec2(-chord.y, chord.x).normalized()
                assert max(abs(normal.dot(p - points[0])) for p in points) > 2.5
            fx.destroy()


def test_wings_lock_and_tip_trails_stay_in_world_space():
    from scene_builders import build_mechanical_bird
    from wing_fx import WingEffects

    for spec in BIRD_SPECS:
        world = NodePath("test flight")
        bird = build_mechanical_bird(spec, 0)
        bird.reparent_to(world)
        fx = WingEffects(bird, spec.id, world)
        pivots = [bird.find("**/wing_pivot_" + side) for side in ("L", "R")]
        assert all(pivots)
        initial = [p.get_transform() for p in pivots]
        closed = fx.upper.get_z()
        state = FlightState(free_flight=True)
        for i in range(40):
            state.flight_seconds = i / 60
            state.is_boosting = True
            bird.set_pos(0, i, 120)
            fx.update(state, 1 / 60)
        assert not fx.flames.is_hidden() and fx.flames.get_num_children() == 2
        assert fx.upper.get_z() > closed and fx.lower.get_z() == -fx.upper.get_z()
        for tip, trail in fx.trails:
            assert not trail.node.is_hidden()
            assert trail.samples[0][1] == world.get_relative_point(bird, tip)
            assert trail.samples[-1][1].y < 0 < trail.samples[0][1].y
        state.is_boosting = False
        state.pitch_input = 1
        for i in range(40, 80):
            state.flight_seconds = i / 60
            bird.set_pos(0, i, 120)
            fx.update(state, 1 / 60)
        assert fx.flames.is_hidden() and fx.upper.get_z() == closed
        assert all(trail.samples[0][2] == 1 for _, trail in fx.trails)
        assert [p.get_transform() for p in pivots] == initial
        state.pitch_input = 0
        state.flight_seconds += 2
        fx.update(state, 1 / 60)
        assert all(trail.node.is_hidden() for _, trail in fx.trails)
        fx.destroy()
        assert all(trail.node.is_empty() for _, trail in fx.trails)


def test_tip_tracks_remain_on_the_flown_path_after_turn_and_release():
    from wing_fx import WingEffects

    world = NodePath("flight")
    bird = world.attach_new_node("airframe")
    fx = WingEffects(bird, BIRD_SPECS[0].id, world)
    state = FlightState(free_flight=True)
    recorded = {trail: [] for _, trail in fx.trails}
    for frame in range(60):
        state.flight_seconds = frame / 60
        state.is_boosting = frame < 40
        angle = max(0, frame - 19)
        bird.set_pos(-angle * angle * 0.01, frame, 120)
        bird.set_hpr(angle, 0, -angle)
        fx.update(state, 1 / 60)
        for tip, trail in fx.trails:
            if state.is_boosting:
                recorded[trail].append(world.get_relative_point(bird, tip))
            if frame == 19:
                assert all(
                    p.x == recorded[trail][0].x and p.z == recorded[trail][0].z
                    for p, _, _ in trail._curve(state.flight_seconds)
                )
    for _, trail in fx.trails:
        path = trail._curve(state.flight_seconds)
        assert path[0][2] == 0
        for tip in recorded[trail]:
            assert any(p == tip and power > 0 for p, _, power in path)
    fx.destroy()


def test_panda3d_offscreen_smoke(tmp_path):
    from main import BirdStrikerApp

    hs_file = tmp_path / "highscore.json"
    app = BirdStrikerApp(window_type="offscreen", highscore_path=str(hs_file))
    try:
        assert app.mode == "HANGAR"
        assert app.hangar_step == 0
        assert app.selected_bird.id == "foam_bird"
        assert app.current_high_score == 0

        def press(key):
            app.messenger.send(key)

        press("arrow_down")
        press("enter")
        assert app.ui.popup == "free"
        press("escape")
        assert app.ui.popup is None
        press("arrow_up")
        press("enter")
        assert app.hangar_step == 1
        press("escape")
        assert app.hangar_step == 0
        press("enter")
        assert app.hangar_step == 1
        app._select_bomb(2)
        app._next_hangar_step()  # -> Step 2 (Battery)
        assert app.hangar_step == 2
        app._select_battery(0)
        app._next_hangar_step()  # -> Step 3 (Confirm)
        assert app.hangar_step == 3
        app._next_hangar_step()  # -> Launch!
        assert app.mode == "GOGGLE_TRANSITION"
        assert app.target is not None

        # Step through the 5.80 m long-rail catapult launch -> muzzle separation -> 1st-person FPV transition!
        rig = app.takeoff
        assert not rig.shuttle.is_empty() and rig.MUZZLE_EXIT_S > 4.0
        for _ in range(math.ceil(app.transition_duration / 0.05)):
            app._update_transition(0.05)
            if app.transition_t < rig.LIFTOFF:
                # Before muzzle exit, bird rides locked with the sliding catapult shuttle along +12.5 deg rail
                assert (app.chase_bird_np.get_pos(rig.room) - rig.shuttle.get_pos(rig.room)).length() < 0.01
            elif 1.6 < app.transition_t < 2.3:
                # After muzzle exit, shuttle stops at muzzle arrestor while legless bird blasts out hangar doors!
                assert app.chase_bird_np.get_y(rig.room) > rig.shuttle.get_y(rig.room) + 8.0
                assert app.chase_bird_np.get_z(rig.room) > rig.shuttle.get_z(rig.room) + 1.2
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
        win, _, _ = mouse_window()
        app.controls = FlightInput(win)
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
        watcher = app.mouseWatcherNode
        app.mouseWatcherNode = Mock()
        app.mouseWatcherNode.is_button_down.side_effect = lambda key: key == KeyboardButton.ascii_key("c")
        app._flight_camera(1 / 60)
        assert not app.third_person and not app.chase_bird_np.is_hidden()
        assert (app.cam.get_pos() - app.chase_bird_np.get_pos()).length() > 20
        app.mouseWatcherNode = watcher
        app._flight_camera(1 / 60)
        assert app.cam.get_pos() == app.chase_bird_np.get_pos() and app.chase_bird_np.is_hidden()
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
        win.move_pointer.assert_called_once_with(0, 640, 360)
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
        for _ in range(5):
            assert app.target.terrain.id == "CITY" and app.target.weather.id == "STORM"
            app._spawn_next_target()
    finally:
        app.destroy()
