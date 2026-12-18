"""Position-controlled flight stick. Only the active game window owns the cursor."""

import math

from panda3d.core import KeyboardButton, WindowProperties

# Fractions of the window's half-axes + explicit mouse authority gain per preset
# ("低め", "標準", "高め") so normal mouse movements stay calm and finely controllable.
DEAD_ZONE = 0.075
FULL_TRAVEL = (0.98, 0.92, 0.80)
MOUSE_GAIN = (0.28, 0.45, 0.72)


class FlightInput:
    def __init__(self, window):
        self.window = window
        self.center = None
        self._center_pending = False
        self._parked = None

    def begin_flight(self):
        self._center_pending = True
        self.capture(True)

    def _pointer(self):
        pointer = self.window.get_pointer(0)
        return pointer.get_x(), pointer.get_y()

    def capture(self, active):
        if self.window is None:
            return
        props = self.window.get_properties()
        active = active and props.get_foreground() and not props.get_minimized()
        center = (props.get_x_size() // 2, props.get_y_size() // 2) if active else None
        if center == self.center and not (active and self._center_pending):
            return
        self.center = center
        request = WindowProperties()
        request.set_cursor_hidden(active)
        request.set_mouse_mode(WindowProperties.M_confined if active else WindowProperties.M_absolute)
        self.window.request_properties(request)
        if active and self._center_pending:
            self._center_pending = False
            self._parked = None if self.window.move_pointer(0, *center) else self._pointer()
        else:
            # A pause-menu click or focus change is not a steering command.
            self._parked = self._pointer() if active else None

    def _stick(self, sensitivity, keyboard_pitch):
        if self.center is None:
            return 0.0, 0.0
        p = self._pointer()
        if keyboard_pitch:
            self._parked = p
        if self._parked is not None and math.dist(self._parked, p) < 5:
            return 0.0, 0.0
        self._parked = None
        cx, cy = self.center
        reach = FULL_TRAVEL[sensitivity]

        def axis(delta, half_span):
            distance = abs(delta) / max(1, half_span)
            travel = min(1.0, max(0.0, (distance - DEAD_ZONE) / (reach - DEAD_ZONE)))
            return math.copysign(travel, delta)

        return axis(p[0] - cx, cx), axis(cy - p[1], cy)

    def read(self, watcher, sensitivity, invert, bird):
        def down(key):
            return watcher is not None and watcher.is_button_down(KeyboardButton.ascii_key(key))

        gain = MOUSE_GAIN[sensitivity]

        def response(travel):
            # Keep the HUD marker on the stick while strongly softening center & mid-range mouse input.
            slope = bird.mouse_slope
            return gain * travel * (slope + (1.0 - slope) * abs(travel) ** 2.1)

        keyboard_pitch = down("s") - down("w")
        x, y = self._stick(sensitivity, keyboard_pitch)
        yaw = (down("q") - down("e")) * 0.52 or -response(x)
        pitch = keyboard_pitch or response(-y if invert else y)
        roll = down("d") - down("a")
        boost = watcher is not None and watcher.is_button_down(KeyboardButton.space())
        return yaw, pitch, roll, boost, (x, y)
