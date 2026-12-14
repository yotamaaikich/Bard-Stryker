"""Relative flight stick. Only the active game window owns the cursor."""

import math

from panda3d.core import KeyboardButton, WindowProperties


class FlightInput:
    def __init__(self, window):
        self.window = window
        self.center = None
        self.stick = (0.0, 0.0)

    def capture(self, active):
        if self.window is None:
            return
        props = self.window.get_properties()
        active = active and props.get_foreground() and not props.get_minimized()
        center = (props.get_x_size() // 2, props.get_y_size() // 2) if active else None
        if center == self.center:
            return
        self.center = center
        self.stick = (0.0, 0.0)
        request = WindowProperties()
        request.set_cursor_hidden(active)
        request.set_mouse_mode(WindowProperties.M_confined if active else WindowProperties.M_absolute)
        self.window.request_properties(request)
        if active:
            self.recenter()

    def recenter(self):
        if self.center is not None:
            self.window.move_pointer(0, *self.center)

    def read(self, watcher, dt, sensitivity, invert):
        def down(key):
            return watcher is not None and watcher.is_button_down(KeyboardButton.ascii_key(key))

        if self.center and dt > 0:
            p = self.window.get_pointer(0)
            dx, dy = p.get_x() - self.center[0], self.center[1] - p.get_y()
            self.recenter()
            # Convert pixel motion to a sprung stick. Filter in seconds so
            # a given mouse sweep produces the same turn at 30 and 120 fps.
            gain = (0.65, 1.0, 1.5)[sensitivity] / (dt * 680)
            mix = 1 - math.exp(-dt / 0.105)
            self.stick = tuple(
                max(-1.0, min(1.0, x + (v * gain - x) * mix)) for x, v in zip(self.stick, (dx, dy))
            )
        x, y = self.stick
        yaw = (down("q") - down("e")) * 0.52 or -x
        pitch = down("s") - down("w") or (-y if invert else y)
        roll = down("d") - down("a")
        boost = watcher is not None and watcher.is_button_down(KeyboardButton.space())
        return yaw, pitch, roll, boost, self.stick
