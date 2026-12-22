"""Edge-mounted flight instruments. All measurements are in aspect2d space."""

from __future__ import annotations
import math

from panda3d.core import LineSegs, Point2, TransparencyAttrib
from game_logic import (
    FLIGHT_TERRAIN,
    FLIGHT_WEATHER,
    compute_energy_drain_rate,
    estimate_live_strike_prediction,
    rating_grade_from_score,
)
from interface import CLEAR, GOLD, STEEL, WHITE, RIGHT, CENTER, fade, rect, word

ICE = (0.66, 0.878, 0.96, 1.0)
RED = (1.0, 0.37, 0.25, 1.0)


def strokes(parent, paths, width=1.65, color=WHITE):
    """A very thin keyline keeps the visor marks readable against sunlit clouds."""
    for weight, paint in ((width + 1.65, (0.01, 0.03, 0.05, 0.53)), (width, color)):
        ls = LineSegs("instrument")
        ls.set_thickness(weight)
        ls.set_color(*paint)
        for path in paths:
            ls.move_to(path[0][0], 0, path[0][1])
            for x, z in path[1:]:
                ls.draw_to(x, 0, z)
        node = parent.attach_new_node(ls.create())
        node.set_transparency(TransparencyAttrib.M_alpha)


class GoggleHUD:
    def __init__(self, base, font):
        self.base = base
        self.root = root = base.aspect2d.attach_new_node("flight instruments")
        self.left = left = root.attach_new_node("power")
        self.right = right = root.attach_new_node("speed and altitude")
        digits = base.ui.digits
        shade = base.render2d.attach_new_node("visor")
        shade.set_bin("fixed", -10)
        fade(shade, -1, 1, 0.60, 1.0, 0.0, 0.78, True)
        fade(shade, -1, 1, -1.0, -0.55, 0.89, 0.0, True)
        self.shade = shade
        self.flash = rect(base.render2d, -1, -1, 2, 2, CLEAR)
        self.flash.set_bin("fixed", 70)
        self.flash.hide()
        self.letterbox = base.render2d.attach_new_node("playback")
        self.letterbox.set_bin("fixed", 50)
        for h in (-1.0, 0.921):
            rect(self.letterbox, -1, h, 2, 0.079, (0.006, 0.009, 0.012, 1))
        self.letterbox.hide()

        self.subject = word(left, font, "", 0, 0.833, 0.055, WHITE, shadow=True)
        self.weather = word(left, font, "", 0, 0.752, 0.038, WHITE, shadow=True)
        self.grade = word(right, font, "", 0, 0.833, 0.049, WHITE, RIGHT, True)
        self.run = word(right, font, "", 0, 0.752, 0.036, WHITE, RIGHT, True)
        self.alert = word(root, font, "", 0, 0.683, 0.044, GOLD, CENTER, True)

        self.navigation = left.attach_new_node("free flight")
        self.heading = word(self.navigation, font, "", 0, -0.774, 0.048, WHITE, shadow=True)
        word(self.navigation, font, "電力無制限", 0, -0.879, 0.039, STEEL, shadow=True)
        self.supplies = left = self.left.attach_new_node("battery and hull")
        for i, label in enumerate(("電力", "耐久")):
            z = -0.772 - i * 0.104
            word(left, font, label, 0, z, 0.04, WHITE, shadow=True)
            rect(left, 0.128, z + 0.006, 0.405, 0.012, (0.80, 0.85, 0.88, 0.26))
        self.power = rect(left, 0.128, -0.766, 0.405, 0.012, ICE)
        self.hull = rect(left, 0.128, -0.870, 0.405, 0.012, ICE)
        self.battery = word(left, digits, "", 0.573, -0.775, 0.05, WHITE, shadow=True)
        self.integrity = word(left, digits, "", 0.573, -0.879, 0.05, WHITE, shadow=True)

        word(right, font, "速度", -0.472, -0.744, 0.036, STEEL, RIGHT)
        word(right, font, "高度", -0.058, -0.744, 0.036, STEEL, RIGHT)
        self.speed = word(right, digits, "", -0.495, -0.887, 0.115, WHITE, RIGHT, True)
        self.altitude = word(right, digits, "", -0.082, -0.887, 0.115, WHITE, RIGHT, True)
        word(right, digits, "m/s", -0.383, -0.882, 0.042, WHITE, RIGHT)
        word(right, digits, "m", 0, -0.882, 0.043, WHITE, RIGHT)
        rect(right, -0.342, -0.896, 0.003, 0.184, (0.8, 0.88, 0.9, 0.47))
        self.readout = word(root, font, "", 0, -0.792, 0.04, WHITE, CENTER, True)
        self.status = word(root, font, "", 0, -0.90, 0.036, STEEL, CENTER, True)
        self.horizon = root.attach_new_node("bank")
        strokes(
            self.horizon,
            [[(0.195 * s, 0), (0.315 * s, 0), (0.315 * s, 0.014)] for s in (-1, 1)],
            1.1,
            (0.94, 0.984, 1.0, 0.77),
        )
        strokes(
            root,
            [[(-0.069, 0), (-0.023, 0), (0, -0.02), (0.023, 0), (0.069, 0)], [(0, 0.012), (0, 0.024)]],
            1.7,
        )
        self.stick = root.attach_new_node("stick")
        strokes(
            self.stick,
            [[(0.012 * math.cos(i * math.pi / 10), 0.012 * math.sin(i * math.pi / 10)) for i in range(21)]],
            1.7,
            GOLD,
        )
        self.bracket = root.attach_new_node("frame")
        strokes(
            self.bracket,
            [
                [(sx * 0.032, sz * 0.047), (sx * 0.064, sz * 0.047), (sx * 0.064, sz * 0.022)]
                for sx in (-1, 1)
                for sz in (-1, 1)
            ],
            1.7,
            WHITE,
        )
        self.range = root.attach_new_node("range")
        rect(self.range, -0.092, -0.026, 0.184, 0.056, (0.024, 0.054, 0.077, 0.8))
        self.distance = word(self.range, digits, "", 0, -0.012, 0.042, WHITE, CENTER)
        self.set_visible(False)
        self.resize()

    def resize(self):
        w = self.base.get_aspect_ratio()
        k = min(1.0, w / 1.42)
        self.left.set_scale(k)
        self.right.set_scale(k)
        self.left.set_x(-w + 0.102 * k)
        self.right.set_x(w - 0.102 * k)
        self.readout.setScale(0.04 * k)
        self.status.setScale(0.036 * k)

    def set_visible(self, visible):
        for n in (self.root, self.shade):
            n.show() if visible else n.hide()

    def opacity(self, alpha):
        self.root.set_alpha_scale(alpha)
        self.shade.set_alpha_scale(alpha)

    def transition(self, value, color=(0.015, 0.021, 0.035)):
        if value <= 0.001:
            self.flash.hide()
        else:
            self.flash.show()
            self.flash.set_color(*color, min(value, 1.0))

    def reset_effects(self):
        self.opacity(1.0)
        self.letterbox.hide()
        self.transition(0.0)

    def update(
        self,
        state,
        bird,
        bomb_load,
        battery_cap,
        target,
        target_np,
        mouse_norm,
        alert_msg="",
        aimed_part=None,
    ):
        aspect = self.base.get_aspect_ratio()
        self.horizon.set_r(-state.roll_deg)
        self.horizon.set_z(max(-0.32, min(0.32, -state.pitch_deg * 0.005)))
        self.stick.set_pos(mouse_norm[0] * aspect * 0.65, 0, mouse_norm[1] * 0.65)
        if math.hypot(*mouse_norm) < 0.06:
            self.stick.hide()
        else:
            self.stick.show()
        self.speed.setText(f"{state.speed:.0f}")
        self.speed.setFg(GOLD if state.is_boosting else WHITE)
        self.altitude.setText(f"{state.pos[2]:.0f}")
        if state.free_flight:
            self.supplies.hide()
            self.navigation.show()
            self.bracket.hide()
            self.range.hide()
            self.subject.setText(f"自由飛行    {bird.name_en}")
            self.weather.setText(f"{FLIGHT_TERRAIN.name_jp}    {FLIGHT_WEATHER.name_jp}")
            self.heading.setText(f"方位    {round(-state.heading_deg) % 360:03d}°")
            self.grade.setText(f"飛行時間    {state.flight_time}")
            self.run.setText(f"飛行距離    {state.distance_m / 1000:.2f} km")
            self.alert.setText("")
            self.readout.setText("自動ブースト" if state.auto_boost else "ブースト" if state.is_boosting else "")
            self.status.setText("V  視点変更      C 長押し  軌跡      Esc  一時停止")
            return
        self.navigation.hide()
        self.supplies.show()
        self.subject.setText(
            f"{target.wave_index:02d}    {target.size.name_jp}    脱獄犯 {target.passengers} 名"
        )
        self.weather.setText(
            f"{target.terrain.name_jp}   ×{target.terrain.score_multiplier:.2f}     "
            f"{target.weather.name_jp}   ×{target.weather.score_multiplier:.2f}"
        )
        grade = rating_grade_from_score(state.rating_score)
        self.grade.setText(
            f"最高記録   {state.high_score:,} pt      評価   {grade}  {state.rating_score:.0f}"
        )
        self.run.setText(
            f"墜落 {state.crashes}    不時着 {state.emergency_landings}    通過 {state.skipped_planes}"
        )

        v = self.base.cam.get_relative_point(self.base.render, target_np.get_pos(self.base.render))
        p = Point2()
        dist = v.length()
        if v.y > 1.0 and self.base.camLens.project(v, p):
            x, z = p.x * aspect, p.y
        else:
            mag = max(0.001, abs(v.x) / aspect, abs(v.z))
            x, z = v.x / mag, v.z / mag
        bx = max(0.14 - aspect, min(aspect - 0.14, x))
        bz = max(-0.61, min(0.56, z))
        scale = max(0.9, min(2.55, 180.0 / max(1.0, dist)))
        self.bracket.set_pos(bx, 0, bz)
        self.bracket.set_scale(scale)
        if dist < 65.0:
            self.bracket.hide()
            self.range.hide()
        else:
            self.bracket.show()
            self.range.show()
            self.range.set_pos(bx, 0, bz + 0.047 * scale + 0.053)
            self.distance.setText(f"{dist:.0f} m")

        energy = max(0.0, min(1.0, state.battery / max(1.0, state.max_battery)))
        hull = max(0.0, min(1.0, state.durability / max(1.0, state.max_durability)))
        self.power.set_sx(energy)
        self.hull.set_sx(hull)
        self.power.set_color(RED if energy < 0.2 else GOLD if energy < 0.45 else ICE)
        self.hull.set_color(RED if hull < 0.3 else ICE)
        self.battery.setText(f"{state.battery:.0f} / {battery_cap.capacity:.0f} Wh")
        self.integrity.setText(f"{hull * 100:.0f}%")
        power_alert = "電力残量低下" if energy < 0.2 else ""
        if energy == 0.0:
            power_alert = "電力切れ　滑空中"
        self.alert.setText(alert_msg or power_alert)
        if aimed_part:
            _, power, required = estimate_live_strike_prediction(target, bomb_load, state.speed, aimed_part)
            self.readout.setText(f"{aimed_part.name_jp}    {power:.0f} / {required:.0f}")
        else:
            self.readout.setText(f"輸送機の高度    {target.altitude_m:.0f} m")
        if energy == 0.0:
            self.status.setText(f"無動力滑空   {state.unpowered_seconds:.1f} 秒      ブースト不可")
        elif state.is_boosting:
            drain = compute_energy_drain_rate(bird, bomb_load, True)
            label = "自動ブースト" if state.auto_boost else "ブースト"
            self.status.setText(f"{label}残り    約 {state.battery / drain:.1f} 秒")
        elif energy < 0.2:
            drain = compute_energy_drain_rate(bird, bomb_load, False)
            self.status.setText(f"消費電力    {drain:.2f} Wh/s")
        else:
            self.status.setText("左長押し・Space  ブースト      右クリック  通過")
