"""The moving camera and articulated bird share one continuous launch path."""

from functools import lru_cache
import math

from panda3d.core import NodePath, Quat, TransparencyAttrib, Vec3

from environment import COLOR, shader, texture
from scene_builders import RAIL_PITCH_DEG, RAIL_PIVOT_Z, make_box

CHASE_PITCH = -6.0


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


class ChaseMotion:
    """Secondary motion for the airframe and the third-person camera."""

    def __init__(self):
        self.previous = None
        self.rate = Vec3(0)
        self.pullback = 0.0
        self.track_heading = None

    def show_track(self, cam, bird, held):
        """Keep a level, world-fixed bearing while the pilot watches a pass."""
        if not held:
            self.track_heading = None
            return
        if self.track_heading is None:
            self.track_heading = bird.get_h() + 62.0
        # Leave room behind the aircraft without disturbing its transform
        # or any of the wingtip samples on the two trails.
        # Limit the offset to keep a vertical climb in frame on wide monitors.
        vfov = cam.node().get_lens().get_fov().y
        lead = min(7.5, 20.0 * math.tan(math.radians(vfov * 0.5)))
        target = bird.get_pos() - bird.get_quat().get_forward() * lead
        cam.set_hpr(self.track_heading, -14, 0)
        cam.set_pos(target - cam.get_quat().get_forward() * 31.0)
        bird.show()

    def update(self, attitude, boosting, dt):
        # Resolve the actual change of direction about the bird's local axes.
        # Heading and bank both wrap by 180 degrees when crossing vertical.
        if self.previous is not None and dt > 0:
            delta = attitude * self.previous.conjugate()
            forward = delta.get_forward()
            rates = Vec3(forward.x / 1.25, forward.z / 1.6, -delta.get_right().z / 3.0) / dt
            rates = Vec3(*(max(-1.0, min(1.0, r)) for r in rates))
            self.rate += (rates - self.rate) * (1 - math.exp(-dt / 0.115))
        self.previous = Quat(attitude)
        turn, pull, spin = self.rate
        activity = math.hypot(turn, pull, spin * 0.72)
        target = min(7.0, 7.5 * activity + (2.0 if boosting else 0.0))
        self.pullback += (target - self.pullback) * (1 - math.exp(-dt / 0.32))

    def pose(self, attitude, amount):
        turn, pull, spin = self.rate
        # The airframe banks into the turn and pitches up against the load.
        # A slight wing dip reverses as the bird comes down the other side.
        lean = 5 * turn - 4.5 * pull * attitude.get_forward().z
        body = Quat()
        body.set_hpr((-3 * turn, 6 * pull, lean))
        chase = Quat()
        chase.set_hpr((6 * turn * amount, 2 * pull * amount, -(15 * turn + 21 * spin) * amount))
        return body * attitude, chase * attitude


def follow_camera(cam, bird, eye, hpr, amount, motion=None, dt=0.0, boosting=False):
    """Lift the camera over the bird's shoulders on the way to eye level."""
    q = Quat()
    q.set_hpr(hpr)
    body = chase = q
    lift = 1.58 * amount + 1.2 * math.sin(math.pi * amount) ** 0.75
    if motion is not None:
        motion.update(q, boosting, dt)
        body, chase = motion.pose(q, amount)
        # Rise clear of the head before retreating. Moving the bird during a
        # view switch would leave a kink in both world-space ribbons.
        travel = amount * amount
        # Leave enough flight path in view to see both tip tracks through a turn.
        distance = (9.5 + motion.pullback) * travel
        lift += (0.35 + motion.pullback * 0.16) * travel
        bird.set_pos(eye)
        visible = amount > 0.26
    else:
        distance = 6.5 * amount
        bird.set_pos(eye + q.xform(Vec3(0, -1.55 * (1 - amount), 0)))
        visible = amount > 0.09
    down = Quat()
    down.set_hpr((0, CHASE_PITCH * amount, 0))
    cam.set_pos(eye + chase.xform(Vec3(0, -distance, lift)))
    cam.set_quat(down * chase)
    bird.set_quat(body)
    if visible:
        bird.show()
    else:
        bird.hide()


VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec4 p3d_Color;
in vec3 p3d_Normal;
out vec3 local;
out vec3 paint;
out vec3 normal;
void main(){
    local=p3d_Vertex.xyz;
    paint=p3d_Color.rgb;
    normal=p3d_Normal;
    gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex;
}
"""

FRAG = (
    """#version 130
in vec3 local;
in vec3 paint;
in vec3 normal;
uniform sampler2D plate;
uniform float opening;
uniform float travel;
"""
    + COLOR
    + """
float line(float d, float w) {
    return 1.-smoothstep(w, w+max(fwidth(d),.002), abs(d));
}
void main(){
    vec3 p=local;
    vec3 blue=vec3(.62,.78,.95);
    float x=abs(p.x);
    vec3 c=paint;
    if(p.z < -.195 && normal.z>.9){
        // Polished concrete, expansion joints and chipped paint.
        vec2 uv=abs(fract(p.xy*vec2(.048,.066))-.5);
        vec3 floorTex=texture(plate,vec2(.46+.68*uv.x,.011+uv.y*.37)).rgb;
        float mottling=floorTex.g-.135;
        float shine=exp(-pow(x*.165,2.))*(.14+.86*smoothstep(-4.,22.,p.y));
        c=vec3(.037,.044,.055)+floorTex*.54+blue*shine*opening*(.57+mottling*1.65);
        float slots=abs(fract(p.y*.25+.5)-.5);
        float rail=line(x-3.85,.094)+line(x-4.10,.019);
        float marks=line(x-2.19,.089)*line(slots-.23,.124);
        c=mix(c,vec3(.73,.485,.183),(.45+mottling)*(rail+marks));
        c*=1.-.52*max(line(slots,.002),line(fract(x*.22)-.5,.001));
        c+=blue*exp(-abs(x-4.58)*3.)*(.34+mottling)*(.64+.36*cos(p.y*1.57));
        c+=vec3(.68,.37,.13)*exp(-abs(x-9.6)*1.3)*(.14+mottling)*(.55+.45*cos(p.y*1.57));
        c*=1.-.85*exp(-max(0.,length(p.xy)-1.14)*5.);
        vec2 shadow=vec2(x*.72,(p.y-travel+.25)*1.05);
        c*=1.-.46*exp(-dot(shadow,shadow));
    }else if (paint.r < .54) {
        vec2 uv=vec2((p.x+p.y)*.06,p.z*.064);
        vec3 steel=texture(plate,vec2(.258,.32)+abs(fract(uv)-.5)*vec2(.64,.71)).rgb;
        float relief=.5+.5*abs(dot(normal,normalize(vec3(.41,-.74,.65))));
        c=paint*relief*.65+steel*.35;
        c+=blue*.105*opening*smoothstep(12.,22.,p.y);
        c+=vec3(.61,.37,.164)*exp(-abs(p.z-2.43)*1.87)*exp(-abs(fract(p.y*.25+.5)-.5)*10.);
        c*=.56+.44*smoothstep(-.21,1.2,p.z);
    }
    gl_FragColor=vec4(linearLight(c),1.);
}
"""
)


def _beam(root, pos, size, rgb, roll=0):
    node = make_box("structure", *size, (*rgb, 1))
    node.reparent_to(root)
    node.set_pos(*pos)
    node.set_r(roll)


@lru_cache(maxsize=1)
def _bay():
    """Batch static trusses, walls and runway separately from sliding doors."""
    deck = NodePath("flight deck")
    steel, dark = (0.206, 0.241, 0.28), (0.072, 0.086, 0.108)
    white, amber = (0.9, 0.953, 1.0), (1.0, 0.68, 0.27)
    _beam(deck, (0, 6, -0.31), (23, 36, 0.21), dark)
    _beam(deck, (0, 6, 11), (23, 36, 0.5), dark)
    _beam(deck, (0, -11, 5), (23, 0.5, 12), steel)
    for x in range(-10, 11, 2):
        _beam(deck, (x, -10.6, 5), (0.19, 0.31, 11), dark)
    _beam(deck, (0, 22, 9.68), (23, 1.0, 2.8), steel)
    _beam(deck, (0, 21.25, 8.44), (17, 0.45, 0.35), dark)
    for side in (-1, 1):
        _beam(deck, (11 * side, 6, 5.2), (0.36, 36, 11), steel)
        _beam(deck, (9.5 * side, 22, 4.1), (4, 0.75, 8.8), steel)
        _beam(deck, (7.77 * side, 21.3, 4.1), (0.47, 0.7, 8.6), dark)
        for z in (0.32, 0.7, 5.75, 6.0, 9.2):
            _beam(deck, (10.62 * side, 6, z), (0.21, 35, 0.155), dark)
        for y in range(-8, 22, 4):
            _beam(deck, (10.36 * side, y, 5), (0.48, 0.42, 10.5), dark)
            _beam(deck, (10.05 * side, y, 5), (0.16, 0.73, 10.5), steel)
            _beam(deck, (5.4 * side, y, 10.06), (10.95, 0.37, 0.5), steel)
            _beam(deck, (8.94 * side, y, 8.42), (0.34, 0.38, 4.19), steel, -45 * side)
            _beam(deck, (5.58 * side, y, 9.67), (3.1, 0.75, 0.32), dark)
            _beam(deck, (5.58 * side, y, 9.48), (2.92, 0.55, 0.12), white)
            _beam(deck, (10.76 * side, y + 2.0, 7.48), (0.12, 3.67, 2.7), (0.56, 0.68, 0.785))
            for i in range(4):
                _beam(deck, (10.59 * side, y + i, 7.48), (0.12, 0.086, 2.76), dark)
            _beam(deck, (10.58 * side, y + 2, 7.18), (0.16, 4, 0.074), dark)
            _beam(deck, (4.58 * side, y, -0.189), (0.23, 1.52, 0.05), dark)
            _beam(deck, (4.58 * side, y, -0.157), (0.097, 1.33, 0.026), white)
            _beam(deck, (9.87 * side, y, 2.43), (0.11, 0.11, 0.42), amber)
            for z in (1.1, 3.24, 4.87):
                _beam(deck, (10.58 * side, y + 2, z), (0.093, 4.0, 0.063), dark)
        for z in range(8):
            _beam(deck, (7.48 * side, 21.02, z + 0.28), (0.079, 0.21, 0.45), amber)
    deck.flatten_strong()

    door = NodePath("door")
    _beam(door, (0, 0, 4.1), (7.56, 0.21, 8.6), steel)
    for i in range(17):
        _beam(door, (0, -0.159, i * 0.5), (7.55, 0.17, 0.074), dark)
    for x in (-3.59, -1.59, 1.59, 3.59):
        _beam(door, (x, -0.29, 4.12), (0.19, 0.18, 8.52), dark)
    for x in (-3.58, 3.58):
        for z in range(4):
            _beam(door, (x, -0.4, z * 2 + 1), (0.09, 0.07, 1.17), amber)
    door.flatten_strong()
    return deck, door


class Takeoff:
    """5.80 m Long-Rail UAV Catapult Launch (`発射口レール`) with C1-continuous flight & FPV camera merge."""

    DURATION = 3.80
    COCK_START = 0.12
    COCK_END = 0.62
    FIRE_START = 0.76
    LIFTOFF = 1.14
    COCK_OFFSET = -0.34
    MUZZLE_EXIT_S = 4.38
    ACCEL_SPAN = 1.35
    END_HEIGHT = 5.60

    def __init__(self, app):
        self.cam = app.cam
        self.lens = app.camLens
        self.bird = app.chase_bird_np
        self.effects = app.wing_fx
        self.state = app.state
        bay = app.bay
        self.start_h = -bay.heading
        self.lamps = app.lamp_rig
        self.scale = self.bird.get_sx()
        self.pitch_rad = math.radians(RAIL_PITCH_DEG)
        self.rail_dir = Vec3(0.0, math.cos(self.pitch_rad), math.sin(self.pitch_rad))
        self.pivot_h = RAIL_PIVOT_Z * self.scale
        self.y_exit = self.MUZZLE_EXIT_S * self.scale * math.cos(self.pitch_rad)
        self.z_exit = self.pivot_h + self.MUZZLE_EXIT_S * self.scale * math.sin(self.pitch_rad)

        stroke = self.MUZZLE_EXIT_S - self.COCK_OFFSET
        rail_dt = self.LIFTOFF - self.FIRE_START
        self.v_rail_exit = (stroke * 1.84 / rail_dt) * self.scale
        self.vy_exit = self.v_rail_exit * math.cos(self.pitch_rad)
        self.vz_exit = self.v_rail_exit * math.sin(self.pitch_rad)

        # Integrate forward run backwards from first playable position so mode swap never teleports.
        self.room = app.world_root.attach_new_node("launch")
        self.room.set_pos(0, -self._travel(self.DURATION), self.state.pos[2] - self.END_HEIGHT)
        self.table = bay.table.copy_to(self.room)
        self.table.set_bin("fixed", 6)

        self.launcher = bay.launcher.copy_to(self.room)
        self.launcher.set_scale(self.scale)
        self.launcher.set_bin("fixed", 6)
        self.shuttle = self.launcher.find("**/launcher_shuttle")
        self.shuttle_origin = self.shuttle.get_pos() if not self.shuttle.is_empty() else Vec3(0, 0, RAIL_PIVOT_Z)

        self.bird.set_bin("fixed", 7)
        self.effects.flames.set_bin("fixed", 8)
        self.back = bay.back.copy_to(self.room)
        self.back.set_bin("fixed", 4)
        self.back.set_transparency(TransparencyAttrib.M_alpha)
        self.back.set_shader_input("aspect", app.get_aspect_ratio())
        self.start_fov = math.degrees(2 * math.atan(0.265 * max(app.get_aspect_ratio(), 1.78)))
        self.lens.set_near_far(0.08, 8500)
        self.hall = self.room.attach_new_node("hall")
        deck, door = _bay()
        deck.copy_to(self.hall)
        self.doors = [door.copy_to(self.hall) for _ in range(2)]
        self.hall.set_shader(shader(VERT, FRAG), 10)
        self.hall.set_shader_input("plate", texture("hangar"))

    def _rail_s(self, t: float) -> float:
        """Catapult shuttle displacement along the 5.80 m steel guide rails (meters, unscaled)."""
        if t < self.COCK_START:
            return 0.0
        if t < self.FIRE_START:
            cock = smooth((t - self.COCK_START) / (self.COCK_END - self.COCK_START))
            return self.COCK_OFFSET * cock
        if t <= self.LIFTOFF:
            u = (t - self.FIRE_START) / (self.LIFTOFF - self.FIRE_START)
            # Initial pneumatic breech pop (0.16*u) + sustained linear EM rail acceleration (0.84*u^2)
            return self.COCK_OFFSET + (self.MUZZLE_EXIT_S - self.COCK_OFFSET) * (0.16 * u + 0.84 * u * u)
        # Shuttle slams into front hydraulic muzzle arrestors (+0.05 m compression) and recoils to rest
        over = t - self.LIFTOFF
        crush = 0.055 * math.sin(over * 18.0) * math.exp(-over * 6.5)
        settle_back = 0.08 * smooth(over / 0.55)
        return self.MUZZLE_EXIT_S + crush - settle_back

    def _travel(self, t: float) -> float:
        """C1 velocity-continuous Y position of the bird in `self.room` across rail stroke -> cruise."""
        if t <= self.LIFTOFF:
            return self._rail_s(t) * self.scale * math.cos(self.pitch_rad)
        dt = t - self.LIFTOFF
        span = self.ACCEL_SPAN
        if dt <= span:
            u = dt / span
            ramp_int = span * (u**3 - 0.5 * u**4)
        else:
            ramp_int = 0.5 * span + (dt - span)
        return self.y_exit + self.vy_exit * dt + (self.state.speed - self.vy_exit) * ramp_int

    def _height(self, t: float, rail_s: float) -> float:
        """C1 slope-continuous Z altitude matching the +12.5 deg rail exit tangent and leveling off cleanly."""
        if t <= self.LIFTOFF:
            return self.pivot_h + rail_s * self.scale * math.sin(self.pitch_rad)
        fly = t - self.LIFTOFF
        span = self.DURATION - self.LIFTOFF
        w = min(1.0, max(0.0, fly / span))
        h00 = 2.0 * w**3 - 3.0 * w**2 + 1.0
        h10 = w**3 - 2.0 * w**2 + w
        h01 = -2.0 * w**3 + 3.0 * w**2
        return h00 * self.z_exit + h10 * (span * self.vz_exit) + h01 * self.END_HEIGHT

    def _thruster(self, t: float) -> None:
        if t < self.COCK_START:
            self.effects.drive.hide()
            return
        self.effects.drive.show()
        if t < self.FIRE_START:
            spool = 0.30 * smooth((t - self.COCK_START) / (self.FIRE_START - self.COCK_START))
            self.effects.set_power(spool, t)
        else:
            burn = smooth((t - self.FIRE_START) / 0.10) * (1.0 - smooth((t - 2.65) / 0.65))
            self.effects.set_power(burn, t)

    def pose(self, t: float) -> float:
        rail_s = self._rail_s(t)
        if not self.shuttle.is_empty():
            self.shuttle.set_pos(self.shuttle_origin + self.rail_dir * rail_s)

        travel = self._travel(t)
        opening = smooth((t - 0.04) / 1.25)
        outside = smooth((travel - 13.0) / 16.0)
        self.hall.set_shader_input("opening", opening)
        self.hall.set_shader_input("travel", travel)
        for side, door in zip((-1, 1), self.doors):
            door.set_pos(side * (3.78 + 7.75 * opening), 22, 0)
        self.back.set_shader_input("opacity", 1.0 - smooth((t - 0.05) / 0.42))
        if t > 0.48:
            self.back.hide()

        height = self._height(t, rail_s)
        fly = max(0.0, t - self.LIFTOFF)
        if t <= self.LIFTOFF:
            pitch = RAIL_PITCH_DEG
            spool_buzz = 0.24 * math.sin(t * 54.0) * smooth((t - self.COCK_END) / 0.14)
            bank = spool_buzz
        else:
            # Aerodynamic nose-settle off the rail -> crisp booster climb -> smooth trim into cruise pitch
            nose_dip = -4.6 * (smooth(fly / 0.26) - smooth((fly - 0.34) / 0.62))
            trim = smooth((fly - 0.52) / 1.55)
            pitch = RAIL_PITCH_DEG * (1.0 - trim) + self.state.pitch_deg * trim + nose_dip
            # Natural damped roll oscillation as foam gull-wings catch free air off the muzzle
            bank = 4.4 * math.sin(fly * 6.4) * math.exp(-fly * 2.2)

        eye = self.room.get_pos() + Vec3(0.0, travel, height)
        self.table.set_shader_input("heading", 0.0)
        self.table.set_shader_input("contact", 1.0 - smooth((t - self.FIRE_START) / 0.35))
        self._thruster(t)

        # Single C1-continuous camera trajectory from Hangar framing -> low rail chase -> head DJI FPV lens!
        orbit = smooth(t / 0.74)
        self.lamps.set_h(self.start_h * (1.0 - orbit))
        g_surge = smooth((t - self.FIRE_START) / 0.22) * (1.0 - smooth((t - 1.55) / 0.85))
        fpv = smooth((t - 2.36) / (self.DURATION - 2.44))

        self.bird.set_pos(eye)
        self.bird.set_hpr(0.0, pitch, bank * (1.0 - fpv))
        if fpv < 0.86:
            self.bird.show()
        else:
            self.bird.hide()

        h = self.start_h * (1.0 - orbit) * (1.0 - fpv)
        rail_rumble = (
            0.026 * math.sin(t * 68.0) * smooth((t - self.FIRE_START) / 0.08)
            if self.FIRE_START < t < self.LIFTOFF
            else 0.0
        )
        chase_dist = (4.45 + 1.45 * orbit + 2.25 * g_surge) * (1.0 - fpv)
        over_crest = 0.64 * (math.sin(math.pi * fpv) ** 0.85)
        chase_lift = (
            (1.20 - self.pivot_h) * (1.0 - orbit) + 1.38 * orbit - 0.26 * g_surge
        ) * (1.0 - fpv) + over_crest + rail_rumble
        lateral_x = -0.47 * (1.0 - orbit) * (1.0 - fpv)

        aim_q = Quat()
        aim_q.set_hpr((h, pitch * 0.45 * orbit * (1.0 - fpv) + self.state.pitch_deg * fpv, 0.0))
        self.cam.set_pos(eye + aim_q.xform(Vec3(lateral_x, -chase_dist, chase_lift)))

        rail_glance = 5.4 * (smooth((t - 0.35) / 0.45) - smooth((t - 1.45) / 0.80))
        chase_p = -7.74 * (1.0 - orbit) + (CHASE_PITCH + pitch * 0.72) * orbit + rail_glance
        cam_p = chase_p * (1.0 - fpv) + self.state.pitch_deg * fpv
        cam_r = -bank * 0.32 * (1.0 - fpv)
        self.cam.set_hpr(h, cam_p, cam_r)

        chase_fov = self.start_fov + (66.0 - self.start_fov) * orbit + 8.5 * g_surge
        self.lens.set_fov(chase_fov * (1.0 - fpv) + 78.0 * fpv)
        return outside

    def destroy(self):
        self.lamps.set_h(0)
        self.effects.drive.show()
        self.effects.set_power(0.0, 0.0)
        self.bird.clear_bin()
        self.effects.flames.set_bin("transparent", 24)
        self.room.remove_node()
