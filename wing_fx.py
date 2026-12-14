"""Sliding wing panels, blue flames and world-space condensation ribbons."""

from array import array
from collections import deque
import math

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTristrips,
    GeomVertexData,
    GeomVertexFormat,
    OmniBoundingVolume,
    Point3,
    TransparencyAttrib,
    Vec3,
)

from environment import shader
from scene_builders import make_box


# Local coordinates on the outermost primary and two runs of trailing edge
# from each flight GLB. The bird's transform supplies scale, attitude and bank.
WINGS = {
    "falcon": ((2.883, -0.418, 0.345), ((0.52, -0.405, 0.14), (1.52, -0.364, 0.238), (2.52, -0.417, 0.333))),
    "eagle": ((3.385, -0.248, 0.345), ((0.61, -0.516, 0.127), (1.80, -0.41, 0.242), (2.99, -0.276, 0.337))),
    "swallow": ((3.282, -0.93, 0.345), ((0.51, -0.321, 0.143), (1.64, -0.454, 0.246), (2.77, -0.79, 0.337))),
}

# Trace one continuous translucent volume per wing. The two halves of the
# sliding edge share an emission surface so no individual jets are visible.
FIRE_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrixInverse;
in vec4 p3d_Vertex;
out vec3 surface;
out vec3 eye;
void main() {
    surface=p3d_Vertex.xyz*2.;
    eye=p3d_ModelViewMatrixInverse[3].xyz*2.;
    gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex;
}
"""

FIRE_FRAG = """#version 130
uniform float seconds;
uniform float power;
uniform float side;
uniform vec3 back;
uniform vec3 lift;
in vec3 surface;
in vec3 eye;

void main() {
    vec3 ray=normalize(surface-eye);
    vec3 exitPlane=(sign(ray)-surface)/(ray+vec3(.000001));
    float stepSize=min(exitPlane.x,min(exitPlane.y,exitPlane.z))/36.;
    vec3 p=surface+.5*ray*stepSize;
    float mist=0., core=0.;
    for(int i=0;i<36;++i){
        float x=side*p.x;
        vec3 weights=vec3(max(0.,-x),1.-abs(x),max(x,0.));
        float y=dot(weights,back)-.065-(p.y-1.)*1.775;
        float z=p.z*.45+.235-dot(weights,lift);
        float s=seconds*9.-y*6.+side;
        float ripple=sin(6.*x+s)+.45*sin(19.*x-s*1.2)+.24*sin(32.*x+s*2.);
        float lengthScale=power*(1.92-.35*x+.114*ripple-.29*x*x);
        float t=y/max(.015,lengthScale);
        float mask=(1.-smoothstep(.87,1.,abs(x)))*smoothstep(-.035,.018,y);
        float v=abs(z+t*(.021*ripple+.042));
        float fade=mask*(1.-smoothstep(.05,1.,t));
        float w=.098+.143*clamp(t,0.,1.);
        mist+=exp(-v*v/(w*w))*fade*(1.+.094*ripple);
        core+=exp(-v*v/.0025)*mask*(1.-smoothstep(.032,.44,t));
        p+=ray*stepSize;
    }
    float intensity=1.-exp(-core*stepSize*4.8);
    float density=1.-exp(-mist*stepSize*1.95);
    vec3 blue=mix(vec3(.052,.157,.315),vec3(.11,.365,.815),density);
    vec3 light=mix(blue,vec3(.65,1.61,2.34),intensity*intensity);
    gl_FragColor=vec4(light,power*(.72*density+.27*intensity));
}
"""

TRAIL_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform vec3 camera_world_position;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec2 p3d_MultiTexCoord0;
out vec3 ribbon;
void main(){
    float wing=sign(p3d_MultiTexCoord0.x);
    float age=p3d_MultiTexCoord0.y;
    vec3 across=cross(p3d_Normal,camera_world_position-p3d_Vertex.xyz);
    across/=max(length(across),.00001);
    vec4 v=p3d_Vertex;
    v.xyz+=across*wing*(.027+.31*age);
    ribbon=vec3(wing,age,abs(p3d_MultiTexCoord0.x)-1.);
    gl_Position=p3d_ModelViewProjectionMatrix*v;
}
"""

TRAIL_FRAG = """#version 130
in vec3 ribbon;
void main(){
    float x=abs(ribbon.x);
    float density=.72*exp(-x*x*14.)+.28*(1.-smoothstep(.15,1.,x));
    float alpha=density*pow(max(0.,1.-ribbon.y),1.65)*ribbon.z;
    gl_FragColor=vec4(.98,1.04,1.18,alpha*.82);
}
"""


class Condensation:
    LIFE = 1.35
    COUNT = 96

    def __init__(self, world):
        self.samples = deque(maxlen=self.COUNT)
        self.data = GeomVertexData("vapor", GeomVertexFormat.get_v3n3t2(), Geom.UH_dynamic)
        self.data.set_num_rows(2 * self.COUNT)
        strip = GeomTristrips(Geom.UH_static)
        strip.add_next_vertices(2 * self.COUNT)
        strip.close_primitive()
        geom = Geom(self.data)
        geom.add_primitive(strip)
        node = GeomNode("wingtip vapor")
        node.add_geom(geom)
        # The points move in world space and the shader extrudes their width.
        # Do not cull against the initial zero-sized buffer at the origin.
        node.set_bounds(OmniBoundingVolume())
        node.set_final(True)
        self.node = world.attach_new_node(node)
        self.node.set_shader(shader(TRAIL_VERT, TRAIL_FRAG), 20)
        self.node.set_transparency(TransparencyAttrib.M_alpha)
        self.node.set_depth_write(False)
        self.node.set_two_sided(True)
        self.node.hide()

    def update(self, tip, seconds, active):
        while self.samples and seconds - self.samples[-1][0] > self.LIFE:
            self.samples.pop()
        if active or self.samples:
            if len(self.samples) > 1 and seconds - self.samples[1][0] < self.LIFE / (self.COUNT - 1):
                self.samples.popleft()
            self.samples.appendleft((seconds, Point3(tip), float(active)))
        if len(self.samples) < 2 or not any(s[2] for s in self.samples):
            if not active:
                self.samples.clear()
            self.node.hide()
            return

        points = array("f")
        last = len(self.samples) - 1
        for i, (born, point, strength) in enumerate(self.samples):
            age = (seconds - born) / self.LIFE
            axis = self.samples[max(0, i - 1)][1] - self.samples[min(last, i + 1)][1]
            for edge in (-1, 1):
                points.extend((*point, *axis, edge * (1 + strength), age))
        # Degenerate triangles fill the unused tail of the persistent buffer.
        points.extend(points[-8:] * (2 * (self.COUNT - len(self.samples))))
        self.data.modify_array(0).modify_handle().set_data(points.tobytes())
        self.node.show()


class WingEffects:
    def __init__(self, bird, species, world):
        self.bird = bird
        self.world = world
        self.drive = bird.attach_new_node("trailing edge")
        self.upper = self.drive.attach_new_node("upper vanes")
        self.lower = self.drive.attach_new_node("lower vanes")
        self.flames = self.drive.attach_new_node("burners")
        self.flames.set_shader(shader(FIRE_VERT, FIRE_FRAG), 20)
        self.flames.set_depth_write(False)
        self.flames.set_bin("transparent", 24)
        self.flames.set_transparency(TransparencyAttrib.M_alpha)
        self.power = 0.0
        self.trails = []
        tip, run = WINGS[species]
        self.flames.set_shader_input("back", Vec3(*(p[1] for p in run)))
        self.flames.set_shader_input("lift", Vec3(*(p[2] for p in run)))
        for side in (-1, 1):
            self.trails.append((Point3(side * tip[0], *tip[1:]), Condensation(world)))
            for a, b in zip(run, run[1:]):
                self._bank(side, Vec3(*a), Vec3(*b))
            volume = make_box("blue flame", 1, 1, 1, (1, 1, 1, 1))
            volume.reparent_to(self.flames)
            volume.set_shader_input("side", float(side))
            volume.set_pos(side * run[1][0], -1.775, 0.235)
            volume.set_scale(run[-1][0] - run[0][0], 3.55, 0.9)
        self.set_power(0.0, 0.0)

    def _bank(self, side, a, b):
        # Both covers translate in opposite directions along Z. The
        # opening remains parallel along the complete edge of each bank.
        edge = b - a
        h = math.degrees(math.atan2(side * edge.y, edge.x))
        r = -side * math.degrees(math.atan2(edge.z, math.hypot(edge.x, edge.y)))
        mid = (a + b) / 2
        for parent, thickness, depth, y, color in (
            (self.upper, 0.032, 0.217, 0.022, (0.117, 0.163, 0.226, 1)),
            (self.lower, 0.032, 0.217, 0.022, (0.078, 0.116, 0.172, 1)),
            (self.drive, 0.094, 0.09, 0.021, (0.019, 0.035, 0.054, 1)),
        ):
            part = make_box("edge cover", edge.length() * 0.976, depth, thickness, color)
            part.reparent_to(parent)
            part.set_pos(side * mid.x, mid.y + y, mid.z)
            part.set_hpr(h, 0, r)

    def set_power(self, power, seconds):
        self.power = power
        self.upper.set_z(0.019 + power * 0.06)
        self.lower.set_z(-self.upper.get_z())
        if power <= 0.008:
            self.flames.hide()
            return
        self.flames.show()
        self.flames.set_shader_input("power", power)
        self.flames.set_shader_input("seconds", seconds)

    def update(self, state, dt):
        power = self.power + (float(state.is_boosting) - self.power) * (1.0 - math.exp(-dt * 13.0))
        self.set_power(power if power > 0.008 else 0.0, state.flight_seconds)
        active = state.is_boosting or state.pitch_input > 0.65
        for tip, trail in self.trails:
            trail.update(self.world.get_relative_point(self.bird, tip), state.flight_seconds, active)

    def destroy(self):
        for _, trail in self.trails:
            trail.node.remove_node()
        self.drive.remove_node()
