"""The moving camera and articulated bird share one continuous launch path."""

from functools import lru_cache
import math

from panda3d.core import NodePath, Quat, TransparencyAttrib, Vec3

from environment import COLOR, shader, texture
from scene_builders import make_box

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
        distance = (6.5 + motion.pullback) * travel
        lift += motion.pullback * 0.16 * travel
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


class LandingGear:
    """Two rigid leg segments per side, driven together on a level perch."""

    def __init__(self, bird, height):
        self.root = bird.attach_new_node("hips")
        self.hip = Vec3(0, -0.02, 0.82 * height)
        self.hock = Vec3(0, -0.18, 0.40 * height)
        self.ankle = Vec3(0, 0.02, 0.038)
        self.upper, self.lower = self.hock - self.hip, self.ankle - self.hock
        self.thigh, self.shin, self.foot = [self.root.attach_new_node(k) for k in ("upper", "lower", "toes")]
        self.mounts = []
        for part, pivot in zip((self.thigh, self.shin, self.foot), (self.hip, self.hock, self.ankle)):
            mount = part.attach_new_node("pivot")
            mount.set_pos(-pivot)
            self.mounts.append(mount)
        self.height = height

    def attach(self, piece):
        name = piece.get_name()
        if name.startswith("thigh"):
            piece.copy_to(self.mounts[0])
        elif name.startswith(("shin", "pist_", "Cylinder.")):
            piece.copy_to(self.mounts[1])
        elif name.startswith(("t1_", "t2_", "cl_", "Sphere")):
            piece.copy_to(self.mounts[2])

    def bend(self, pitch, forward, rise, tuck):
        # Solve the knee triangle in the bird's sagittal plane. The feet stay
        # planted as the body moves forward and down, right up to toe-off.
        self.root.set_p(-pitch)
        self.root.set_pos(-self.root.get_quat().xform(Vec3(0, 0, self.height)))
        d = self.ankle - self.hip - Vec3(0, forward, rise)
        a, b, c = self.upper.length(), self.lower.length(), d.length()
        angle = math.atan2(d.y, -d.z)
        cos_knee = (a * a + c * c - b * b) / (2 * a * c)
        upper = angle - math.acos(min(1, max(-1, cos_knee)))
        lower = math.atan2(d.y - a * math.sin(upper), -d.z - a * math.cos(upper))
        upper += (-2.10 - upper) * tuck
        lower += (-1.18 - lower) * tuck
        self.thigh.set_pos(self.hip)
        self.thigh.set_p(math.degrees(upper - math.atan2(self.upper.y, -self.upper.z)))
        self.shin.set_pos(self.hip + self.thigh.get_quat().xform(self.upper))
        self.shin.set_p(math.degrees(lower - math.atan2(self.lower.y, -self.lower.z)))
        self.foot.set_pos(self.shin.get_pos() + self.shin.get_quat().xform(self.lower))
        self.foot.set_p(-155 * tuck)


class Takeoff:
    DURATION = 5.0
    LIFTOFF = 1.36

    def __init__(self, app):
        self.cam = app.cam
        self.lens = app.camLens
        self.bird = app.chase_bird_np
        self.effects = app.wing_fx
        self.state = app.state
        bay = app.bay
        self.start_h = -bay.bird.get_h()
        self.lamps = app.lamp_rig
        # Integrate the accelerating run backwards from the first playable
        # position so swapping modes never teleports the player or the sky.
        self.room = app.world_root.attach_new_node("launch")
        self.room.set_pos(0, -self._travel(self.DURATION), self.state.pos[2] - 3.8)
        self.table = bay.table.copy_to(self.room)
        self.table.set_bin("fixed", 6)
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
        self._rig(bay.bird, app.selected_bird.id)

    def _rig(self, perched, species):
        # Keep the flight torso throughout. Borrow the standing gear and
        # folded wing covers from the selected model, about its actual hip.
        self.fold = self.bird.attach_new_node("wing covers")
        self.fold.set_p(-16)
        self.joints = []
        self.tail = []
        self.panels = []
        self.head = self.bird.find(f"**/{species}_head")
        # Head pivots from the same skeletal frame as generate_blender_birds.
        self.neck = Vec3(
            0, *{"falcon": (0.61, 0.315), "eagle": (0.64, 0.335), "swallow": (0.695, 0.227)}[species]
        )
        body = perched.find(f"**/{species}_body")
        self.height = body.get_z() if body else 0.66
        self.scale = self.bird.get_sx()
        self.gear = LandingGear(self.bird, self.height)
        if not body:
            return
        covers = self.fold.attach_new_node("covers")
        covers.set_z(-self.height)
        for piece in body.get_parent().get_children():
            name = piece.get_name()
            if "_fold_wing_" in name or "_led_" in name or name in ("Cylinder", "Cylinder.001"):
                piece.copy_to(covers)
            else:
                self.gear.attach(piece)
        for feather in self.bird.find_all_matches(f"**/{species}_tail_*"):
            self.tail.append((feather, feather.get_h()))
        for side, suffix in ((-1, "L"), (1, "R")):
            shoulder = self.bird.find("**/wing_pivot_" + suffix)
            elbow = self.bird.find("**/elbow_pivot_" + suffix)
            if shoulder and elbow:
                self.joints.append((side, shoulder, elbow, shoulder.get_pos(), elbow.get_pos()))
                for prefix in ("win_", "fled_", "wout_"):
                    self.panels.append(self.bird.find("**/" + prefix + suffix))

    def _travel(self, t):
        # The initial kick and a short burn bring the bird to cruise.
        dt = max(0.0, t - self.LIFTOFF)
        u = min(1.0, dt / 2)
        return 3.0 * dt + (self.state.speed - 3.0) * (2 * u**3 - u**4 + max(0.0, dt - 2))

    def _wings(self, t):
        # One mechanical deployment. Both spars lock before ignition.
        lift = smooth((t - 0.84) / 0.44)
        reach = smooth((t - 0.88) / 0.46)
        spread = smooth((t - 0.76) / 0.48)
        if reach < 1:
            self.effects.drive.hide()
        else:
            self.effects.drive.show()
            fuel = smooth((t - 1.34) / 0.27) * (1 - smooth((t - 2.81) / 0.67))
            self.effects.set_power(fuel, t)
        for panel in self.panels:
            panel.set_sy(0.042 + 0.958 * spread)
        for side, shoulder, elbow, root, wrist in self.joints:
            shoulder.set_x(root.x * (0.55 + 0.45 * spread))
            elbow.set_y(wrist.y * (0.042 + 0.958 * spread))
            sweep = (-94 + 21 * spread) * (1 - lift)
            shoulder.set_hpr(side * sweep, 12 * (1 - lift), side * 10 * (1 - lift))
            tip_sweep = 87 * (1 - reach) - 34 * math.sin(reach * math.pi)
            tip_lift = 3 * (1 - reach)
            elbow.set_hpr(self.bird, side * tip_sweep, 0, -side * tip_lift)
        fan = smooth((t - 0.9) / 0.46) - smooth((t - 1.78) / 1.25)
        for feather, base in self.tail:
            feather.set_h(base + (base + 90) * 0.28 * fan)

    def pose(self, t):
        travel = self._travel(t)
        opening = smooth((t - 0.39) / 1.98)
        outside = smooth((travel - 11.0) / 18.0)
        self.hall.set_shader_input("opening", opening)
        self.hall.set_shader_input("travel", travel)
        for side, door in zip((-1, 1), self.doors):
            door.set_pos(side * (3.78 + 7.75 * opening), 22, 0)
        self.back.set_shader_input("opacity", 1 - smooth((t - 0.09) / 0.50))
        if t > 0.59:
            self.back.hide()

        crouch = smooth((t - 0.77) / 0.45)
        push = min(1, max(0, (t - 1.22) / 0.14)) ** 2
        rise = -0.189 * crouch + 0.206 * push
        forward = -0.027 * crouch + 0.21 * push
        fly = max(0.0, t - self.LIFTOFF)
        climb = 1 - max(0, 1 - fly / 1.84) ** 2
        tuck = smooth(fly / 0.64)
        settle = smooth((t - 2.12) / 1.05)
        pitch = (
            16 - 18 * crouch + 15 * smooth((t - 1.2) / 0.34) - 9 * tuck + (self.state.pitch_deg - 4) * settle
        )
        if self.head:
            # Keep the bill level as the legs compress, then look into the glide.
            self.head.set_p((6 - pitch) * (1 - tuck))
            self.head.set_pos(self.neck - self.head.get_quat().xform(self.neck))
        bank = 3.8 * (smooth(fly / 0.64) - smooth((fly - 0.64) / 0.77))
        height = (self.height + rise) * self.scale
        height += (3.8 - height) * climb
        eye = self.room.get_pos() + Vec3(0, travel + forward * self.scale * (1 - tuck), height)
        self.table.set_shader_input("heading", 0.0)
        self.table.set_shader_input("contact", 1.0 - smooth(fly / 0.17))
        self.gear.bend(pitch, forward, rise, tuck)
        self._wings(t)

        # Circle the perch, not the feet. Let the bird move ahead of the
        # camera on takeoff, then settle into the same chase rig as free flight.
        orbit = smooth(t / 1.97)
        self.lamps.set_h(self.start_h * (1 - orbit))
        amount = 1 - smooth((t - 3.42) / (self.DURATION - 3.42))
        self.lens.set_fov(self.start_fov + (66 - self.start_fov) * orbit + 12 * (1 - amount))
        if t < 3.2:
            self.bird.set_pos(eye)
            self.bird.set_hpr(0, pitch, bank)
            h = self.start_h * (1 - orbit)
            look_up = smooth((t - 0.76) / 0.62) - smooth((t - 1.38) / 0.94)
            p = -7.74 * (1 - settle) + (CHASE_PITCH + self.state.pitch_deg) * settle + 4.3 * look_up
            q = Quat()
            q.set_hpr((h, self.state.pitch_deg * settle, 0))
            lag = smooth(fly / 0.55) - smooth((fly - 0.55) / 1.28)
            offset = Vec3(
                -0.47 * (1 - orbit),
                -4.45 - 2.05 * orbit - 0.71 * lag,
                (1.2 - height) * (1 - orbit) + 1.58 * orbit - 0.52 * lag,
            )
            self.cam.set_pos(eye + q.xform(offset))
            self.cam.set_hpr(h, p, 0)
        else:
            follow_camera(self.cam, self.bird, eye, (0, self.state.pitch_deg, 0), amount)
        return outside

    def destroy(self):
        self.lamps.set_h(0)
        self.effects.drive.show()
        self.effects.set_power(0., 0.)
        if self.head:
            self.head.set_pos_hpr(0, 0, 0, 0, 0, 0)
        self.bird.clear_bin()
        self.effects.flames.set_bin("transparent", 24)
        self.gear.root.remove_node()
        self.fold.remove_node()
        self.room.remove_node()
        for panel in self.panels:
            panel.set_sy(1)
        for _, shoulder, elbow, root, wrist in self.joints:
            shoulder.set_pos(root)
            elbow.set_pos(wrist)
            shoulder.set_hpr(0, 0, 0)
            elbow.set_hpr(0, 0, 0)
        for feather, base in self.tail:
            feather.set_h(base)
