"""Core game logic, physics, and scoring rules for Bird Striker (バードストライカー)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Literal

from panda3d.core import LQuaterniond


OutcomeType = Literal["CRASH", "EMERGENCY_LANDING"]
WeatherId = Literal["CLEAR", "RAIN_FOG", "STORM"]
TerrainId = Literal["PLAINS", "OCEAN", "MOUNTAIN", "CITY"]
HitPartId = Literal[
    "WINDSHIELD",
    "LEFT_ENGINE",
    "RIGHT_ENGINE",
    "LEFT_WING",
    "RIGHT_WING",
    "TAIL",
    "FUSELAGE",
]


@dataclass(frozen=True)
class HitPartSpec:
    id: HitPartId
    name_jp: str
    crash_bonus: float
    score_multiplier: float
    rating_bonus: float
    # Normalized local AABB ((min_x, max_x), (min_y, max_y), (min_z, max_z)) at scale=1.0
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    center: tuple[float, float, float]


HIT_PART_SPECS: dict[HitPartId, HitPartSpec] = {
    "WINDSHIELD": HitPartSpec(
        id="WINDSHIELD",
        name_jp="フロントガラス",
        crash_bonus=46.0,
        score_multiplier=1.55,
        rating_bonus=12.0,
        bounds=((-1.9, 1.9), (9.0, 13.8), (-1.1, 2.7)),
        center=(0.0, 11.4, 0.9),
    ),
    "LEFT_ENGINE": HitPartSpec(
        id="LEFT_ENGINE",
        name_jp="左エンジン",
        crash_bonus=28.0,
        score_multiplier=1.30,
        rating_bonus=5.0,
        bounds=((-10.8, -3.5), (-3.0, 3.4), (-3.2, 0.6)),
        center=(-6.0, 0.2, -1.3),
    ),
    "RIGHT_ENGINE": HitPartSpec(
        id="RIGHT_ENGINE",
        name_jp="右エンジン",
        crash_bonus=28.0,
        score_multiplier=1.30,
        rating_bonus=5.0,
        bounds=((3.5, 10.8), (-3.0, 3.4), (-3.2, 0.6)),
        center=(6.0, 0.2, -1.3),
    ),
    "TAIL": HitPartSpec(
        id="TAIL",
        name_jp="尾翼",
        crash_bonus=36.0,
        score_multiplier=1.40,
        rating_bonus=8.0,
        bounds=((-5.0, 5.0), (-14.0, -8.6), (-0.6, 6.6)),
        center=(0.0, -11.4, 2.5),
    ),
    "LEFT_WING": HitPartSpec(
        id="LEFT_WING",
        name_jp="左翼",
        crash_bonus=16.0,
        score_multiplier=1.15,
        rating_bonus=2.0,
        bounds=((-15.0, -2.1), (-4.5, 2.6), (-1.3, 1.6)),
        center=(-8.2, -0.8, 0.0),
    ),
    "RIGHT_WING": HitPartSpec(
        id="RIGHT_WING",
        name_jp="右翼",
        crash_bonus=16.0,
        score_multiplier=1.15,
        rating_bonus=2.0,
        bounds=((2.1, 15.0), (-4.5, 2.6), (-1.3, 1.6)),
        center=(8.2, -0.8, 0.0),
    ),
    "FUSELAGE": HitPartSpec(
        id="FUSELAGE",
        name_jp="胴体",
        crash_bonus=4.0,
        score_multiplier=1.00,
        rating_bonus=0.0,
        bounds=((-2.4, 2.4), (-8.4, 8.6), (-2.6, 2.6)),
        center=(0.0, 0.0, 0.0),
    ),
}


@dataclass(frozen=True)
class BirdSpec:
    id: str
    name_jp: str
    name_en: str
    description: str
    base_speed: float
    min_speed: float
    max_speed: float
    turn_rate: float
    mouse_slope: float  # Near center, angular sensitivity is turn_rate * mouse_slope.
    boost_accel: float
    max_durability: float
    energy_efficiency: float  # < 1.0 uses less energy
    color_rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class BombLoadSpec:
    level: int
    name_jp: str
    bomb_count: int
    energy_multiplier: float
    destructive_power: float
    mass_sink_penalty: float


@dataclass(frozen=True)
class BatteryCapSpec:
    id: str
    name_jp: str
    capacity: float
    weight_drag: float
    score_bonus: float


@dataclass(frozen=True)
class WeatherSpec:
    id: WeatherId
    name_jp: str
    score_multiplier: float
    wind_turbulence: float
    fog_density: float
    sky_color: tuple[float, float, float, float]


@dataclass(frozen=True)
class TerrainSpec:
    id: TerrainId
    name_jp: str
    score_multiplier: float
    crash_bonus: float
    ground_color: tuple[float, float, float, float]


@dataclass(frozen=True)
class PlaneSizeSpec:
    id: str
    name_jp: str
    scale: float
    min_passengers: int
    max_passengers: int
    crash_threshold: float
    turbulence_strength: float
    score_multiplier: float
    speed: float


BIRD_SPECS: list[BirdSpec] = [
    BirdSpec(
        id="falcon",
        name_jp="隼型・ファルコン Mk-I",
        name_en="FALCON MK-I",
        description="高速滑空と素早い旋回。バランス型。",
        base_speed=52.0,
        min_speed=22.0,
        max_speed=125.0,
        turn_rate=78.0,
        mouse_slope=0.18,
        boost_accel=46.0,
        max_durability=100.0,
        energy_efficiency=1.0,
        color_rgba=(0.25, 0.72, 0.95, 1.0),
    ),
    BirdSpec(
        id="eagle",
        name_jp="鷲型・イーグル Heavy",
        name_en="EAGLE HEAVY",
        description="高耐久装甲で後方乱気流に強い重機体。",
        base_speed=46.0,
        min_speed=20.0,
        max_speed=112.0,
        turn_rate=58.0,
        mouse_slope=0.23,
        boost_accel=40.0,
        max_durability=165.0,
        energy_efficiency=1.18,
        color_rgba=(0.95, 0.62, 0.22, 1.0),
    ),
    BirdSpec(
        id="swallow",
        name_jp="燕型・スワロー Aero",
        name_en="SWALLOW AERO",
        description="低消費エネルギー・高機動だが乱気流に脆い。",
        base_speed=56.0,
        min_speed=24.0,
        max_speed=138.0,
        turn_rate=96.0,
        mouse_slope=0.15,
        boost_accel=52.0,
        max_durability=68.0,
        energy_efficiency=0.78,
        color_rgba=(0.32, 0.92, 0.65, 1.0),
    ),
]


BOMB_LOAD_SPECS: list[BombLoadSpec] = [
    BombLoadSpec(
        level=1,
        name_jp="軽装 (1発)",
        bomb_count=1,
        energy_multiplier=0.80,
        destructive_power=38.0,
        mass_sink_penalty=0.0,
    ),
    BombLoadSpec(
        level=2,
        name_jp="標準 (2発)",
        bomb_count=2,
        energy_multiplier=1.05,
        destructive_power=64.0,
        mass_sink_penalty=1.4,
    ),
    BombLoadSpec(
        level=3,
        name_jp="重装 (4発)",
        bomb_count=4,
        energy_multiplier=1.40,
        destructive_power=95.0,
        mass_sink_penalty=3.0,
    ),
    BombLoadSpec(
        level=4,
        name_jp="過積載 (6発)",
        bomb_count=6,
        energy_multiplier=1.85,
        destructive_power=132.0,
        mass_sink_penalty=5.0,
    ),
]


BATTERY_CAP_SPECS: list[BatteryCapSpec] = [
    BatteryCapSpec(
        id="compact",
        name_jp="軽量 (160 Wh / +25%スコア)",
        capacity=160.0,
        weight_drag=0.0,
        score_bonus=1.25,
    ),
    BatteryCapSpec(
        id="standard",
        name_jp="標準 (260 Wh / +0%)",
        capacity=260.0,
        weight_drag=0.04,
        score_bonus=1.00,
    ),
    BatteryCapSpec(
        id="extended",
        name_jp="拡張 (380 Wh / 重負荷)",
        capacity=380.0,
        weight_drag=0.11,
        score_bonus=0.90,
    ),
]


WEATHER_SPECS: dict[WeatherId, WeatherSpec] = {
    "CLEAR": WeatherSpec(
        id="CLEAR",
        name_jp="快晴",
        score_multiplier=1.0,
        wind_turbulence=0.2,
        fog_density=0.00032,
        sky_color=(0.24, 0.48, 0.80, 1.0),
    ),
    "RAIN_FOG": WeatherSpec(
        id="RAIN_FOG",
        name_jp="雨天・濃霧",
        score_multiplier=1.25,
        wind_turbulence=0.65,
        fog_density=0.00105,
        sky_color=(0.22, 0.30, 0.38, 1.0),
    ),
    "STORM": WeatherSpec(
        id="STORM",
        name_jp="暴風・雷雨",
        score_multiplier=1.55,
        wind_turbulence=1.25,
        fog_density=0.00135,
        sky_color=(0.10, 0.13, 0.20, 1.0),
    ),
}


TERRAIN_SPECS: dict[TerrainId, TerrainSpec] = {
    "PLAINS": TerrainSpec(
        id="PLAINS",
        name_jp="平野",
        score_multiplier=0.90,
        crash_bonus=-6.0,
        ground_color=(0.24, 0.46, 0.22, 1.0),
    ),
    "OCEAN": TerrainSpec(
        id="OCEAN",
        name_jp="外洋",
        score_multiplier=1.15,
        crash_bonus=4.0,
        ground_color=(0.08, 0.24, 0.44, 1.0),
    ),
    "MOUNTAIN": TerrainSpec(
        id="MOUNTAIN",
        name_jp="山岳",
        score_multiplier=1.35,
        crash_bonus=10.0,
        ground_color=(0.34, 0.31, 0.28, 1.0),
    ),
    "CITY": TerrainSpec(
        id="CITY",
        name_jp="市街地",
        score_multiplier=1.60,
        crash_bonus=12.0,
        ground_color=(0.28, 0.30, 0.34, 1.0),
    ),
}


FLIGHT_TERRAIN = TERRAIN_SPECS["CITY"]
FLIGHT_WEATHER = WEATHER_SPECS["STORM"]


PLANE_SIZE_SPECS: list[PlaneSizeSpec] = [
    PlaneSizeSpec(
        id="regional",
        name_jp="小型輸送機",
        scale=0.85,
        min_passengers=65,
        max_passengers=110,
        crash_threshold=78.0,
        turbulence_strength=0.85,
        score_multiplier=0.90,
        speed=24.0,
    ),
    PlaneSizeSpec(
        id="narrow",
        name_jp="中型輸送機",
        scale=1.15,
        min_passengers=150,
        max_passengers=220,
        crash_threshold=105.0,
        turbulence_strength=1.15,
        score_multiplier=1.15,
        speed=27.0,
    ),
    PlaneSizeSpec(
        id="wide",
        name_jp="大型輸送機",
        scale=1.50,
        min_passengers=280,
        max_passengers=390,
        crash_threshold=135.0,
        turbulence_strength=1.55,
        score_multiplier=1.40,
        speed=30.0,
    ),
    PlaneSizeSpec(
        id="jumbo",
        name_jp="超大型輸送機",
        scale=1.90,
        min_passengers=420,
        max_passengers=560,
        crash_threshold=168.0,
        turbulence_strength=1.95,
        score_multiplier=1.75,
        speed=33.0,
    ),
]


@dataclass
class PlaneTarget:
    wave_index: int
    size: PlaneSizeSpec
    weather: WeatherSpec
    terrain: TerrainSpec
    altitude_m: float
    passengers: int
    pos: list[float]  # [x, y, z] in Panda3D world (Y forward, Z up)
    heading_deg: float
    skipped: bool = False
    turbulence_triggered: bool = False
    hit_radius: float = 14.0


@dataclass
class StrikeResult:
    outcome: OutcomeType
    hit_part_id: HitPartId
    hit_part_name: str
    part_multiplier: float
    casualties: int
    total_passengers: int
    altitude_m: float
    alt_multiplier: float
    terrain_name: str
    terrain_multiplier: float
    weather_name: str
    weather_multiplier: float
    plane_name: str
    size_multiplier: float
    outcome_multiplier: float
    battery_bonus: float
    total_points: int
    rating_delta: float
    rating_reason: str
    rating_grade: str


@dataclass
class FlightState:
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 220.0])
    heading_deg: float = 0.0
    pitch_deg: float = -4.0
    roll_deg: float = 0.0
    speed: float = 52.0
    battery: float = BATTERY_CAP_SPECS[1].capacity
    max_battery: float = BATTERY_CAP_SPECS[1].capacity
    durability: float = 100.0
    max_durability: float = 100.0
    last_strike_score: int = 0
    run_best_score: int = 0
    high_score: int = 0
    new_record: bool = False
    rating_score: float = 65.0
    strikes: int = 0
    crashes: int = 0
    emergency_landings: int = 0
    skipped_planes: int = 0
    birds_lost: int = 0
    total_casualties: int = 0
    turbulence_shake: float = 0.0
    is_boosting: bool = False
    auto_boost: bool = False
    pull_seconds: float = 0.0
    unpowered_seconds: float = 0.0
    game_over: bool = False
    game_over_reason: str = ""
    free_flight: bool = False
    flight_seconds: float = 0.0
    distance_m: float = 0.0
    yaw_input: float = 0.0
    pitch_input: float = 0.0
    roll_input: float = 0.0

    @property
    def flight_time(self) -> str:
        minutes, seconds = divmod(int(self.flight_seconds), 60)
        return f"{minutes:02d}:{seconds:02d}"


def compute_energy_drain_rate(
    bird: BirdSpec,
    bomb_load: BombLoadSpec,
    is_boosting: bool,
) -> float:
    """Return battery drain per second (Wh/s)."""
    # The flight computer idles while gliding. Only thrust draws motor power.
    return (26.0 if is_boosting else 0.8) * bird.energy_efficiency * bomb_load.energy_multiplier


def altitude_multiplier(altitude_m: float) -> float:
    """Higher altitude increases strike multiplier."""
    if altitude_m < 140.0:
        return 0.85
    if altitude_m < 240.0:
        return 1.05
    if altitude_m < 340.0:
        return 1.30
    return 1.55


def rating_grade_from_score(rating_score: float) -> str:
    if rating_score >= 92.0:
        return "S"
    if rating_score >= 78.0:
        return "A"
    if rating_score >= 60.0:
        return "B"
    if rating_score >= 40.0:
        return "C"
    return "D"


def rating_description(rating_score: float) -> str:
    grade = rating_grade_from_score(rating_score)
    labels = {
        "S": "S (完璧)",
        "A": "A (優秀)",
        "B": "B (標準)",
        "C": "C (低下)",
        "D": "D (低評価)",
    }
    return labels[grade]


def generate_plane_target(
    wave_index: int,
    origin_pos: list[float],
    heading_deg: float = 0.0,
    rng: random.Random | None = None,
) -> PlaneTarget:
    """Spawn an autonomous transport carrying escapees."""
    r = rng or random.Random()
    size = r.choice(PLANE_SIZE_SPECS)
    altitude_m = r.uniform(145.0, 350.0)
    passengers = r.randint(size.min_passengers, size.max_passengers)

    distance_ahead = r.uniform(820.0, 1020.0)
    lateral_offset = r.uniform(-65.0, 65.0)
    rad = math.radians(heading_deg)
    fwd_x = -math.sin(rad)
    fwd_y = math.cos(rad)
    right_x = math.cos(rad)
    right_y = math.sin(rad)

    px = origin_pos[0] + fwd_x * distance_ahead + right_x * lateral_offset
    py = origin_pos[1] + fwd_y * distance_ahead + right_y * lateral_offset
    pz = altitude_m

    # Approach head-on from the front (+180 degrees relative to player)
    head_on_heading = (heading_deg + 180.0 + r.uniform(-10.0, 10.0)) % 360.0

    return PlaneTarget(
        wave_index=wave_index,
        size=size,
        weather=FLIGHT_WEATHER,
        terrain=FLIGHT_TERRAIN,
        altitude_m=altitude_m,
        passengers=passengers,
        pos=[px, py, pz],
        heading_deg=head_on_heading,
        hit_radius=15.0 * size.scale,
    )


def world_to_plane_local(point: list[float] | tuple[float, float, float], target: PlaneTarget) -> tuple[float, float, float]:
    """Convert a world-space point into the transport's local space (+Y nose, +X right, +Z up)."""
    dx = point[0] - target.pos[0]
    dy = point[1] - target.pos[1]
    dz = point[2] - target.pos[2]
    rad = math.radians(target.heading_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    lz = dz
    return lx, ly, lz


def plane_local_to_world(local_pt: tuple[float, float, float], target: PlaneTarget) -> tuple[float, float, float]:
    """Convert a plane-local point (scaled by plane size) into world coordinates."""
    s_scale = target.size.scale
    lx = local_pt[0] * s_scale
    ly = local_pt[1] * s_scale
    lz = local_pt[2] * s_scale
    rad = math.radians(target.heading_deg)
    c = math.cos(rad)
    sn = math.sin(rad)
    wx = target.pos[0] + lx * c - ly * sn
    wy = target.pos[1] + lx * sn + ly * c
    wz = target.pos[2] + lz
    return wx, wy, wz


def detect_plane_hit_part(
    point: list[float] | tuple[float, float, float],
    target: PlaneTarget,
    pad_radius: float = 2.6,
) -> HitPartSpec | None:
    """Return the specific plane part hit at `point`, or None if outside all hitboxes."""
    lx, ly, lz = world_to_plane_local(point, target)
    s = target.size.scale

    # Priority order: critical sub-components checked before broader wings/fuselage
    priority: list[HitPartId] = [
        "WINDSHIELD",
        "LEFT_ENGINE",
        "RIGHT_ENGINE",
        "TAIL",
        "LEFT_WING",
        "RIGHT_WING",
        "FUSELAGE",
    ]
    best_part: HitPartSpec | None = None
    best_score = float("inf")

    for pid in priority:
        part = HIT_PART_SPECS[pid]
        (min_x, max_x), (min_y, max_y), (min_z, max_z) = part.bounds
        eff_pad = min(pad_radius, 1.15 * s) if pid in ("WINDSHIELD", "LEFT_ENGINE", "RIGHT_ENGINE") else pad_radius
        if (
            min_x * s - eff_pad <= lx <= max_x * s + eff_pad
            and min_y * s - eff_pad <= ly <= max_y * s + eff_pad
            and min_z * s - eff_pad <= lz <= max_z * s + eff_pad
        ):
            cx, cy, cz = part.center[0] * s, part.center[1] * s, part.center[2] * s
            d2 = (lx - cx) ** 2 + (ly - cy) ** 2 + (lz - cz) ** 2
            # Prioritize precision critical zones slightly when inside their tight box
            bias = 0.65 if pid in ("WINDSHIELD", "LEFT_ENGINE", "RIGHT_ENGINE", "TAIL") else 1.0
            score = d2 * bias
            if score < best_score:
                best_score = score
                best_part = part

    return best_part


def check_segment_plane_hit(
    prev_pos: list[float],
    curr_pos: list[float],
    target: PlaneTarget,
    pad_radius: float = 2.6,
    samples: int = 6,
) -> HitPartSpec | None:
    """Swept collision check along prev_pos -> curr_pos to avoid head-on tunneling."""
    for i in range(samples + 1):
        t = i / samples
        px = prev_pos[0] + (curr_pos[0] - prev_pos[0]) * t
        py = prev_pos[1] + (curr_pos[1] - prev_pos[1]) * t
        pz = prev_pos[2] + (curr_pos[2] - prev_pos[2]) * t
        hit = detect_plane_hit_part((px, py, pz), target, pad_radius=pad_radius)
        if hit is not None:
            return hit
    return None


def predict_aimed_part(
    bird_pos: list[float],
    heading_deg: float,
    pitch_deg: float,
    target: PlaneTarget,
) -> HitPartSpec | None:
    """Check which part of the oncoming plane lies closest to the player's forward sight ray."""
    h_rad = math.radians(heading_deg)
    p_rad = math.radians(pitch_deg)
    cos_p = math.cos(p_rad)
    dx = -math.sin(h_rad) * cos_p
    dy = math.cos(h_rad) * cos_p
    dz = math.sin(p_rad)

    rel_x = target.pos[0] - bird_pos[0]
    rel_y = target.pos[1] - bird_pos[1]
    rel_z = target.pos[2] - bird_pos[2]
    proj = rel_x * dx + rel_y * dy + rel_z * dz
    if proj <= 0.0:
        return None

    # Test points near the target plane distance along the sightline
    s = target.size.scale
    for offset in (-12.0 * s, -6.0 * s, 0.0, 6.0 * s, 12.0 * s):
        t = max(1.0, proj + offset)
        px = bird_pos[0] + dx * t
        py = bird_pos[1] + dy * t
        pz = bird_pos[2] + dz * t
        hit = detect_plane_hit_part((px, py, pz), target, pad_radius=2.2 * s)
        if hit is not None:
            return hit
    return None


def _stick(current: float, command: float, dt: float) -> float:
    """Short input ramp with a faster release to prevent overshoot."""
    command = max(-1.0, min(1.0, command))
    tau = 0.030 if abs(command) < abs(current) else 0.12
    value = command + (current - command) * math.exp(-dt / tau)
    # Only snap to neutral on release. At high frame rates the first step
    # of a small, sustained correction can be less than 0.001.
    return 0.0 if command == 0 and abs(value) < 0.001 else value


def _glide_limit(state, bird):
    return max(0.0, state.speed - bird.base_speed) * 1.6


def _steer(state, bird, yaw, pitch, roll, dt):
    state.yaw_input = _stick(state.yaw_input, yaw, dt)
    state.pitch_input = _stick(state.pitch_input, pitch, dt)
    state.roll_input = _stick(state.roll_input, roll, dt)

    # Pitch around the wing axis, even when vertical or upside down. The
    # mouse's assisted turn is around world up, independent of manual roll.
    angle = bird.turn_rate * dt
    attitude = LQuaterniond()
    attitude.set_hpr((state.heading_deg, state.pitch_deg, state.roll_deg))
    delta = LQuaterniond()
    delta.set_hpr((0, state.pitch_input * angle * 1.2, state.roll_input * angle * 2.1))
    heading, elevation, bank = (delta * attitude).get_hpr()
    state.heading_deg = (heading + state.yaw_input * angle) % 360.0

    # Never fight an ongoing loop or roll. With the stick released, take
    # the shortest way back to wings-level, limiting the recovery rate.
    assisted_turn = abs(state.yaw_input) > 0.1 and abs(bank) < 70 and abs(elevation) < 65
    if not state.roll_input and (not state.pitch_input or assisted_turn):
        error = (-state.yaw_input * 53.0 - bank + 180) % 360 - 180
        bank += max(-155 * dt, min(155 * dt, error * (1 - math.exp(-5.0 * dt))))
    if not state.pitch_input and not state.roll_input:
        trim = 0.0 if state.is_boosting or state.free_flight else -1.2
        elevation += (trim - elevation) * (1 - math.exp(-1.85 * dt))
    if not state.is_boosting:
        # Unpowered pull-ups spend surplus airspeed. Ease out if thrust is
        # released at a steep angle, without snapping the camera level.
        available = _glide_limit(state, bird)
        elevation = min(elevation, max(available, state.pitch_deg - 105.0 * dt))
    state.pitch_deg = elevation
    state.roll_deg = (bank + 180) % 360 - 180


def step_elytra_physics(
    state: FlightState,
    bird: BirdSpec,
    bomb_load: BombLoadSpec,
    battery_cap: BatteryCapSpec,
    steer_yaw_rate: float,
    steer_pitch_rate: float,
    is_boosting: bool,
    dt: float,
    weather: WeatherSpec | None = None,
    steer_roll_rate: float = 0.0,
) -> None:
    """Advance Elytra-like flight physics and battery consumption by dt seconds."""
    if state.game_over or dt <= 0.0:
        return

    dt = min(dt, 0.05)
    # A sustained pull requests thrust only on the uphill arc. Use any dive
    # speed first, then keep thrust steady through the vertical until the crest.
    state.pull_seconds = state.pull_seconds + dt if steer_pitch_rate >= 0.70 else 0.0
    climbing = state.pitch_deg > 0 or (state.pitch_deg >= -3 and abs(state.roll_deg) < 75)
    state.auto_boost = (
        not is_boosting
        and state.pull_seconds >= 0.14
        and climbing
        and (state.free_flight or state.battery > 0)
        and (state.auto_boost or state.pitch_deg + 5 >= _glide_limit(state, bird))
    )
    is_boosting = is_boosting or state.auto_boost
    # Free flight leaves the selected mission equipment and saved records alone.
    if state.free_flight:
        powered_dt = dt
        payload_sink = battery_drag = 0.0
    else:
        drain = compute_energy_drain_rate(bird, bomb_load, is_boosting)
        powered_dt = min(dt, state.battery / drain)
        state.battery = max(0.0, state.battery - drain * dt)
        state.unpowered_seconds += dt - powered_dt
        payload_sink = bomb_load.mass_sink_penalty
        battery_drag = battery_cap.weight_drag
    state.is_boosting = is_boosting and (state.free_flight or state.battery > 0.0)
    if not state.is_boosting:
        state.auto_boost = False

    _steer(state, bird, steer_yaw_rate, steer_pitch_rate, steer_roll_rate, dt)

    # Turbulence decay + ambient weather jitter
    if state.turbulence_shake > 0.0:
        state.turbulence_shake = max(0.0, state.turbulence_shake - 1.8 * dt)

    pitch_rad = math.radians(state.pitch_deg)
    heading_rad = math.radians(state.heading_deg)

    # Use average airspeed through the dive/pull-up so repeated pitch changes
    # cannot create energy. Do not restore lost airspeed with free thrust.
    entry_speed = state.speed
    climb = math.sin(pitch_rad)
    if not state.is_boosting:
        climb = min(climb, max(0.0, entry_speed - bird.base_speed) / (28.0 * dt))
    state.speed -= climb * 28.0 * dt
    if is_boosting:
        state.speed += bird.boost_accel * powered_dt

    # Drag & bomb/battery mass effect
    drag_coeff = 0.22 + battery_drag + payload_sink * 0.015
    if climb < 0 and not state.is_boosting:
        # Lift-induced drag tightens the descending arc. Without it the
        # accelerating dive needs far more height than the climb gained.
        drag_coeff += max(0.0, state.pitch_input) * (0.6 + 0.011 * bird.turn_rate)
    state.speed -= max(0.0, state.speed - bird.base_speed) * drag_coeff * dt
    state.speed = max(bird.min_speed, min(bird.max_speed, state.speed))

    # Forward movement vector in Panda3D coordinates (Y forward, X right, Z up)
    cos_p = math.cos(pitch_rad)
    vx = -math.sin(heading_rad) * cos_p * state.speed
    vy = math.cos(heading_rad) * cos_p * state.speed
    vz = climb * (entry_speed + state.speed) * 0.5

    # Sink persists with or without power. Banking uses up some lift.
    # Loss of lift stays bounded through a knife-edge or inverted pass.
    bank_loss = 1.0 - math.cos(math.radians(state.roll_deg))
    glide_sink = (0.0 if state.free_flight else 1.5 + payload_sink * 0.25) + 2.5 * bank_loss
    if state.is_boosting:
        glide_sink *= 0.2
    vz -= glide_sink

    if weather is not None and weather.wind_turbulence > 0.3:
        vx += math.sin(state.pos[1] * 0.03) * weather.wind_turbulence * 2.2

    state.pos[0] += vx * dt
    state.pos[1] += vy * dt
    state.pos[2] += vz * dt
    state.flight_seconds += dt
    state.distance_m += math.hypot(vx, vy, vz) * dt

    # Ground collision check
    if state.pos[2] <= 6.0:
        state.pos[2] = 6.0
        state.durability = 0.0
        state.game_over = True
        state.game_over_reason = "地表激突 (TERRAIN IMPACT)"


def compute_strike_power(
    target: PlaneTarget,
    bomb_load: BombLoadSpec,
    impact_speed: float,
    hit_precision: float,
    part: HitPartSpec,
) -> float:
    """Shared strike power calculation used by both live HUD analysis and strike resolution."""
    speed_bonus = max(0.0, (impact_speed - 55.0) * 0.35)
    precision_bonus = max(0.5, min(1.30, hit_precision)) * 8.0
    return (
        bomb_load.destructive_power
        + part.crash_bonus
        + speed_bonus
        + precision_bonus
        + target.terrain.crash_bonus
        + (target.altitude_m - 200.0) * 0.04
    )


def estimate_live_strike_prediction(
    target: PlaneTarget,
    bomb_load: BombLoadSpec,
    bird_speed: float,
    aimed_part: HitPartSpec | None,
) -> tuple[OutcomeType, float, float]:
    """Predict Crash vs Emergency Landing during live flight analysis."""
    part = aimed_part or HIT_PART_SPECS["FUSELAGE"]
    closing_speed = bird_speed + target.size.speed * 0.65
    power = compute_strike_power(
        target=target,
        bomb_load=bomb_load,
        impact_speed=closing_speed,
        hit_precision=1.0,
        part=part,
    )
    outcome: OutcomeType = "CRASH" if power >= target.size.crash_threshold else "EMERGENCY_LANDING"
    return outcome, power, target.size.crash_threshold


def evaluate_strike(
    target: PlaneTarget,
    bird: BirdSpec,
    bomb_load: BombLoadSpec,
    battery_cap: BatteryCapSpec,
    impact_speed: float,
    hit_precision: float = 1.0,
    hit_part: HitPartSpec | None = None,
) -> StrikeResult:
    """Resolve Crash vs Emergency Landing and compute points from part hit + spec factors."""
    part = hit_part or HIT_PART_SPECS["FUSELAGE"]
    strike_power = compute_strike_power(
        target=target,
        bomb_load=bomb_load,
        impact_speed=impact_speed,
        hit_precision=hit_precision,
        part=part,
    )

    if strike_power >= target.size.crash_threshold:
        outcome: OutcomeType = "CRASH"
        casualty_ratio = min(1.0, 0.72 + 0.04 * bomb_load.bomb_count + (part.score_multiplier - 1.0) * 0.25)
        outcome_mult = 1.25
        rating_delta = +8.0 + part.rating_bonus
        rating_reason = f"墜落+8 / {part.name_jp}+{part.rating_bonus:.0f}"
    else:
        outcome = "EMERGENCY_LANDING"
        casualty_ratio = max(0.06, 0.12 + 0.025 * bomb_load.bomb_count)
        outcome_mult = 0.25
        rating_delta = -26.0  # Emergency landing heavily lowers evaluation
        rating_reason = f"不時着-26 (威力{strike_power:.0f}<{target.size.crash_threshold:.0f})"

    casualties = max(1, int(round(target.passengers * casualty_ratio)))
    alt_mult = altitude_multiplier(target.altitude_m)
    terrain_mult = target.terrain.score_multiplier
    weather_mult = target.weather.score_multiplier
    size_mult = target.size.score_multiplier

    base_points = casualties * 10
    total_points = int(
        round(
            base_points
            * alt_mult
            * terrain_mult
            * weather_mult
            * size_mult
            * part.score_multiplier
            * outcome_mult
            * battery_cap.score_bonus
        )
    )

    return StrikeResult(
        outcome=outcome,
        hit_part_id=part.id,
        hit_part_name=part.name_jp,
        part_multiplier=part.score_multiplier,
        casualties=casualties,
        total_passengers=target.passengers,
        altitude_m=target.altitude_m,
        alt_multiplier=alt_mult,
        terrain_name=target.terrain.name_jp,
        terrain_multiplier=terrain_mult,
        weather_name=target.weather.name_jp,
        weather_multiplier=weather_mult,
        plane_name=target.size.name_jp,
        size_multiplier=size_mult,
        outcome_multiplier=outcome_mult,
        battery_bonus=battery_cap.score_bonus,
        total_points=total_points,
        rating_delta=rating_delta,
        rating_reason=rating_reason,
        rating_grade=rating_grade_from_score(65.0 + rating_delta),
    )


def apply_wake_turbulence(
    state: FlightState,
    bird: BirdSpec,
    target: PlaneTarget,
    lateral_distance: float,
    rng: random.Random | None = None,
) -> tuple[float, float]:
    """Apply wake turbulence damage, shake, and slight evaluation penalty when skipping a plane."""
    r = rng or random.Random()
    proximity = max(0.35, 1.45 - (lateral_distance / 80.0))
    weather_factor = 1.0 + target.weather.wind_turbulence * 0.40
    raw_damage = 28.0 * target.size.turbulence_strength * proximity * weather_factor
    variance = r.uniform(0.90, 1.25)
    damage = round(raw_damage * variance, 1)

    state.durability = max(0.0, state.durability - damage)
    state.rating_score = max(0.0, state.rating_score - 6.0)
    shake = min(2.6, 1.0 * target.size.turbulence_strength * proximity)
    state.turbulence_shake = max(state.turbulence_shake, shake)

    state.pitch_deg = max(-65.0, min(65.0, state.pitch_deg + r.uniform(-18.0, 16.0) * proximity))
    state.roll_deg = max(-55.0, min(55.0, state.roll_deg + r.uniform(-36.0, 36.0) * proximity))

    if state.durability <= 0.0:
        state.durability = 0.0
        state.game_over = True
        state.game_over_reason = "後方乱気流により機体大破 (WAKE TURBULENCE DESTRUCTION)"

    return damage, shake
