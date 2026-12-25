"""Scenery rendered into the same linear framebuffer as the glTF models."""

from functools import lru_cache
import math
from pathlib import Path

from panda3d.core import (
    OmniBoundingVolume,
    CardMaker,
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Quat,
    Shader,
    Texture,
    TexturePool,
    TransparencyAttrib,
    Vec3,
)

from scene_builders import RAIL_PITCH_DEG, RAIL_PIVOT_Z, build_launch_port, build_mechanical_bird, make_box

ASSETS = Path(__file__).resolve().parent / "assets" / "environment"


@lru_cache(maxsize=6)
def texture(name):
    tex = TexturePool.load_texture(Filename.from_os_specific(str(ASSETS / (name + ".png"))))
    tex.set_minfilter(Texture.FT_linear_mipmap_linear)
    tex.set_magfilter(Texture.FT_linear)
    tex.set_anisotropic_degree(4)
    return tex


# Inverse of the simplepbr filmic display curve at exposure = 0. The source
# plates are already graded. Blend them with the 3D geometry in linear light.
COLOR = """
vec3 linearLight(vec3 color) {
    vec3 y = clamp(color, vec3(0.0), vec3(0.991));
    vec3 a = 6.2 * (1.0 - y);
    vec3 b = 0.5 - 1.7 * y;
    return 0.004 + (sqrt(b*b + 0.24*a*y) - b) / (2.0*a);
}
"""

SCREEN_VERT = """#version 130
uniform mat4 p3d_ProjectionMatrixInverse;
uniform mat4 p3d_ViewMatrixInverse;
in vec4 p3d_Vertex;
out vec3 ray;
out vec2 uv;
void main() {
    vec2 xy = p3d_Vertex.xz;
    gl_Position = vec4(xy, 1.0, 1.0);
    uv = xy * 0.5 + 0.5;
    ray = mat3(p3d_ViewMatrixInverse) * (p3d_ProjectionMatrixInverse * vec4(xy,0.0,1.0)).xyz;
}
"""

SKY = (
    """#version 130
uniform sampler2D clouds;
uniform vec3 haze;
uniform float wet;
in vec3 ray;
"""
    + COLOR
    + """
void main() {
    vec3 d = normalize(ray);
    float elevation = asin(clamp(d.z,-1.,1.));
    float v = elevation/0.84 + 0.035;
    float u = atan(d.x,d.y)/3.141593 + 0.24;
    vec2 coord = vec2(fract(u), clamp(v,0.004,0.996));
    // A short crossfade on the back of each hemisphere masks the panorama seam.
    coord.x = coord.x * 0.944 + 0.055;
    vec3 sampleA = textureLod(clouds,coord,0.).rgb;
    vec3 sampleB = textureLod(clouds,vec2(max(0.0,coord.x-0.944),coord.y),0.).rgb;
    vec3 c = mix(sampleA, sampleB, smoothstep(0.944,0.999,coord.x));
    c = mix(c, mix(vec3(0.105,0.325,0.57),vec3(0.105,0.155,0.21),wet),
            smoothstep(0.74,1.25,v));
    if (wet==0.5) c = mix(c,vec3(0.54,0.63,0.72),0.38);
    c = mix(haze,c,smoothstep(-0.035,0.106,elevation));
    gl_FragColor=vec4(linearLight(c),1.0);
}
"""
)

# The sky, ground and distance fog share a horizon color.
WEATHER = {
    "CLEAR": ((0.753, 0.821, 0.875), 0.0),
    "RAIN_FOG": ((0.60, 0.676, 0.734), 0.5),
    "STORM": ((0.466, 0.525, 0.585), 1.0),
}


@lru_cache(maxsize=16)
def shader(vert, frag):
    return Shader.make(Shader.SL_GLSL, vert, frag)


def screen(parent, name, frag, overlay=False):
    cm = CardMaker(name)
    cm.set_frame(-1, 1, -1, 1)
    node = parent.attach_new_node(cm.generate())
    node.node().set_bounds(OmniBoundingVolume())
    node.node().set_final(True)
    node.set_shader(shader(SCREEN_VERT, frag), 10)
    node.set_depth_write(False)
    node.set_depth_test(False)
    if overlay:
        node.set_bin("fixed", 45)
        node.set_transparency(TransparencyAttrib.M_alpha)
    else:
        node.set_bin("background", 0)
    return node


def build_sky(parent, weather):
    sky = screen(parent, "sky", SKY)
    haze, wet = WEATHER[weather]
    sky.set_shader_input("haze", haze)
    sky.set_shader_input("wet", wet)
    sky.set_shader_input("clouds", texture("storm" if wet else "day"))
    return sky


HANGAR_DOOR_IDLE = 0.42
HANGAR_HEADING_IDLE = -24.0
HANGAR_CAM_LATERAL = -0.52
HANGAR_CAM_DIST = 4.95
HANGAR_CAM_LIFT = 1.30
HANGAR_CAM_PITCH = -6.8


METAL_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
out vec3 local;
void main() {
    local=p3d_Vertex.xyz;
    gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex;
}
"""

METAL = (
    """#version 130
in vec3 local;
uniform float heading;
uniform float contact;
"""
    + COLOR
    + """
float hash(vec2 p) {
    vec3 q=fract(p.xyx*vec3(.1031,.11369,.13787));
    q+=dot(q,q.yzx+19.19);
    return fract((q.x+q.y)*q.z);
}
float vnoise(vec2 p) {
    vec2 i=floor(p);
    vec2 f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),
               mix(hash(i+vec2(0.,1.)),hash(i+vec2(1.,1.)),f.x),f.y);
}
float line(float v, float center,float size) {
    return 1.-smoothstep(size,size+max(0.001,fwidth(v)),abs(v-center));
}
void main() {
    vec2 p=local.xy;
    float r=length(p);
    float a=atan(p.x,-p.y);
    float z=local.z;
    float grain=hash(floor(gl_FragCoord.xy));
    float wear=vnoise(p*5.5)*0.65+vnoise(p*17.0)*0.35;
    vec3 steel=vec3(0.115,0.118,0.124)*(0.86+0.28*wear);
    vec3 c=steel;
    if(z>=-0.0001){
        // Matte bolted steel deck plate with worn perimeter seam and subtle grime.
        c*=0.94+0.06*vnoise(vec2(p.x*14.0,p.y*2.5));
        float seam=line(r,0.92,0.006)+line(r,1.085,0.008);
        c*=1.-0.58*seam;
        float bolt=length(vec2(r-1.005,fract(a*1.90986+0.5)-0.5));
        c=mix(c,vec3(0.045,0.047,0.05),line(bolt,0.,0.024));
        // Subtle worn yellow safety paint tick marks on outer flange.
        float warn=line(r,1.11,0.018)*step(0.45,fract(a*2.54648));
        c=mix(c,vec3(0.42,0.33,0.14)*(0.75+0.4*wear),warn*0.45);
        // Contact shadow from the launcher frame.
        vec2 q=mat2(cos(heading),-sin(heading),sin(heading),cos(heading))*p;
        c*=1.-0.72*contact*exp(-dot(q*vec2(2.6,1.75),q*vec2(2.6,1.75)));
        // Gentle directional fill from overhead work lamp & open bay door.
        c*=0.82+0.24*smoothstep(-1.1,1.1,p.y);
    } else {
        float bevel=0.65+0.35*smoothstep(-0.21,-0.02,z);
        c=steel*0.62*bevel;
        c*=1.-0.5*line(z,-0.06,0.012);
    }
    gl_FragColor=vec4(linearLight(c+0.010*(grain-0.5)),1.);
}
"""
)


def turntable():
    """Heavy octagonal bolted steel base plate anchored to the concrete floor."""
    profile = (
        (0.0, 0.0),
        (1.12, 0.0),
        (1.16, -0.025),
        (1.16, -0.18),
        (1.20, -0.195),
        (1.20, -0.21),
    )
    data = GeomVertexData("lathe", GeomVertexFormat.get_v3(), Geom.UH_static)
    write = GeomVertexWriter(data, "vertex")
    tris = GeomTriangles(Geom.UH_static)
    segs = 8
    for i in range(segs + 1):
        a = math.tau * (i + 0.5) / segs
        for j, (r, z) in enumerate(profile):
            write.add_data3(r * math.cos(a), r * math.sin(a), z)
            if i and j:
                n = i * len(profile) + j
                k = n - len(profile)
                tris.add_vertices(k - 1, k, n)
                tris.add_vertices(k - 1, n, n - 1)
    geom = Geom(data)
    geom.add_primitive(tris)
    node = GeomNode("turntable")
    node.add_geom(geom)
    result = NodePath(node)
    result.set_shader(shader(METAL_VERT, METAL), 10)
    result.set_shader_input("heading", 0.0)
    result.set_shader_input("contact", 1.0)
    return result


BAY_VERT = """#version 130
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

BAY_FRAG = (
    """#version 130
in vec3 local;
in vec3 paint;
in vec3 normal;
uniform float opening;
uniform float travel;
"""
    + COLOR
    + """
float hash(vec2 p){
    vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float vnoise(vec2 p){
    vec2 i=floor(p);
    vec2 f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),
               mix(hash(i+vec2(0.,1.)),hash(i+vec2(1.,1.)),f.x),f.y);
}
float fbm(vec2 p){
    return vnoise(p)*0.55+vnoise(p*2.3+vec2(7.1,3.4))*0.30+vnoise(p*5.7+vec2(1.9,8.2))*0.15;
}
float line(float d, float w) {
    return 1.-smoothstep(w, w+max(fwidth(d),.003), abs(d));
}
void main(){
    vec3 p=local;
    float x=abs(p.x);
    vec3 c=paint;
    vec3 skyTint=vec3(0.43,0.49,0.56);
    vec3 lampTint=vec3(0.96,0.88,0.74);

    // Overhead work lamp bulb faces.
    if (paint.r > 0.92 && paint.g > 0.85) {
        gl_FragColor=vec4(linearLight(paint*1.12),1.);
        return;
    }
    // Clerestory daylight panes.
    if (paint.b > 0.62 && paint.r < 0.56) {
        float grad=smoothstep(4.2,7.2,p.z);
        vec3 pane=mix(vec3(0.36,0.42,0.49),vec3(0.56,0.63,0.71),grad);
        gl_FragColor=vec4(linearLight(pane),1.);
        return;
    }

    if (p.z < -0.195 && normal.z > 0.85) {
        // Matte poured concrete slab with expansion joints and subtle oil/rain wear.
        float coarse=fbm(p.xy*0.24);
        float fine=vnoise(p.xy*3.4);
        c=vec3(0.145,0.149,0.155)*(0.74+0.42*coarse+0.12*fine);

        // Concrete expansion joints every 3.5 m.
        float jx=line(fract(p.x/3.5+0.5)-0.5, 0.005);
        float jy=line(fract(p.y/3.5+0.5)-0.5, 0.005);
        c*=1.-0.36*max(jx,jy);

        // Worn safety paint lanes flanking the launch axis.
        float wear=smoothstep(0.28,0.78,fbm(p.xy*0.85+vec2(4.2,1.7)));
        float railLine=line(x-3.85,0.085)+line(x-4.08,0.022);
        float dash=step(0.25,fract(p.y*0.28));
        float innerMark=line(x-2.15,0.075)*dash;
        c=mix(c,vec3(0.52,0.41,0.17),clamp(railLine+innerMark,0.,1.)*0.50*wear);

        // Warm overhead work-lamp pools at y = -4, 3.5, 11, 18.5.
        float lampPool=0.0;
        for (int i=0; i<4; i++) {
            float ly=-4.0+float(i)*7.5;
            float d2=(x-4.2)*(x-4.2)+(p.y-ly)*(p.y-ly);
            lampPool+=exp(-d2*0.030);
        }
        c+=lampTint*lampPool*(0.14+0.04*coarse);

        // Cool overcast daylight spilling through the open bay door.
        float spill=exp(-pow(x*0.18,2.))*smoothstep(-2.0,22.0,p.y)*opening;
        float rainWet=smoothstep(8.0,22.0,p.y)*opening;
        c*=1.-0.18*rainWet*(0.5+0.5*coarse);
        c+=skyTint*spill*(0.30+0.16*rainWet*coarse);

        // Ground contact shadows under base plate & bird.
        c*=1.-0.76*exp(-max(0.,length(p.xy)-1.12)*4.2);
        vec2 shadow=vec2(x*0.75,(p.y-travel+0.25)*0.95);
        c*=1.-0.35*exp(-dot(shadow,shadow));

        // Darker edge near side walls.
        c*=0.68+0.32*smoothstep(10.8,7.2,x);
    } else {
        // Walls, corrugated siding, steel trusses, roof, doors and garage props.
        vec2 uv=vec2((p.x+p.y)*0.32,p.z*0.32);
        float tex=fbm(uv);
        vec3 n=normalize(normal);
        float key=0.58+0.42*max(0.0,dot(n,normalize(vec3(0.32,-0.55,0.77))));
        float fill=0.30+0.32*max(0.0,dot(n,normalize(vec3(-0.35,0.85,0.38))));
        c=paint*(0.65*key+0.35*fill)*(0.95+0.38*tex);

        // Subtle vertical corrugation on upper side walls & sliding doors.
        if (abs(n.x) > 0.75 && p.z > 2.2) {
            c*=0.91+0.09*sin(p.y*14.0);
        }
        if (abs(n.y) > 0.75 && p.y > 20.5) {
            c*=0.92+0.08*sin(p.x*12.0);
        }
        // Subtle warm wash from overhead lamps and cool sky bounce near gate.
        float yGlow=exp(-abs(fract((p.y+4.0)/7.5+0.5)-0.5)*3.0)*smoothstep(1.5,9.5,p.z);
        c+=lampTint*0.065*yGlow;
        c+=skyTint*0.18*opening*smoothstep(8.0,22.5,p.y);
        // Grime / floor contact AO.
        c*=0.72+0.28*smoothstep(-0.20,1.6,p.z);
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
def _bay_geometry():
    """Concrete and steel workshop hangar shared by title screen and launch."""
    deck = NodePath("flight deck")
    concrete = (0.20, 0.205, 0.215)
    siding = (0.165, 0.175, 0.188)
    steel = (0.105, 0.112, 0.122)
    roof_col = (0.095, 0.102, 0.112)
    crate = (0.31, 0.24, 0.16)
    toolbox = (0.36, 0.13, 0.11)
    drum = (0.16, 0.19, 0.22)
    lamp_face = (0.97, 0.90, 0.76)
    window_col = (0.48, 0.56, 0.66)

    # Floor slab, closed roof slab, and rear wall.
    _beam(deck, (0, 6, -0.31), (23.6, 36, 0.21), concrete)
    _beam(deck, (0, 6, 10.65), (23.6, 36, 0.40), roof_col)
    _beam(deck, (0, -11.5, 5.2), (23.6, 0.5, 11.4), siding)
    _beam(deck, (0, -11.2, 1.0), (23.0, 0.35, 2.4), concrete)
    for x in range(-10, 11, 2):
        _beam(deck, (x, -11.1, 5.2), (0.22, 0.32, 10.8), steel)

    # Front gable header and gate frame.
    _beam(deck, (0, 22.0, 9.55), (23.6, 0.9, 2.6), siding)
    _beam(deck, (0, 21.35, 8.32), (16.4, 0.45, 0.34), steel)

    # Roof purlins running lengthwise.
    for x in (-7.2, -3.6, 0.0, 3.6, 7.2):
        _beam(deck, (x, 6.0, 10.35), (0.18, 35.0, 0.24), steel)

    for side in (-1, 1):
        # Side walls: concrete dado lower wall + corrugated upper wall.
        _beam(deck, (11.2 * side, 6, 5.3), (0.36, 36, 11.2), siding)
        _beam(deck, (10.95 * side, 6, 1.0), (0.28, 35.6, 2.4), concrete)
        # Front flanking walls around the 15 m launch gate.
        _beam(deck, (9.45 * side, 22.0, 4.1), (4.1, 0.75, 8.8), siding)
        _beam(deck, (7.62 * side, 21.35, 4.1), (0.44, 0.65, 8.6), steel)

        # Horizontal steel girts along side wall.
        for z in (2.25, 5.65, 9.15):
            _beam(deck, (10.72 * side, 6, z), (0.20, 35.2, 0.16), steel)

        # Structural steel bays every 4 m.
        for y in range(-8, 22, 4):
            _beam(deck, (10.50 * side, y, 5.1), (0.44, 0.38, 10.6), steel)
            _beam(deck, (5.4 * side, y, 10.0), (10.8, 0.34, 0.44), steel)
            _beam(deck, (8.95 * side, y, 8.50), (0.28, 0.30, 3.9), steel, -45 * side)
            # Clerestory workshop windows along the upper wall.
            _beam(deck, (10.92 * side, y + 2.0, 5.85), (0.10, 3.45, 2.35), window_col)
            for i in range(4):
                _beam(deck, (10.78 * side, y + 0.3 + i * 1.12, 5.85), (0.12, 0.08, 2.42), steel)
            _beam(deck, (10.78 * side, y + 2.0, 5.85), (0.14, 3.55, 0.08), steel)

        # Industrial hanging pendant work lamps (no neon floor bars or amber LEDs).
        for y in (-4.0, 3.5, 11.0, 18.5):
            _beam(deck, (4.35 * side, y, 9.55), (0.07, 0.07, 0.95), steel)
            _beam(deck, (4.35 * side, y, 9.02), (1.35, 0.62, 0.18), steel)
            _beam(deck, (4.35 * side, y, 8.91), (1.18, 0.48, 0.06), lamp_face)

    # Workshop props tucked along the side walls (well outside |x| < 6 launch lane).
    # Left wall (visible softly behind the title menu): workbench, toolbox, wooden crates, drums.
    _beam(deck, (-9.4, 3.2, 0.34), (1.35, 3.6, 0.08), crate)
    for dy in (-1.65, 1.65):
        for dx in (-0.58, 0.58):
            _beam(deck, (-9.4 + dx, 3.2 + dy, -0.02), (0.08, 0.08, 0.72), steel)
    _beam(deck, (-9.3, 4.1, 0.54), (0.68, 0.95, 0.32), toolbox)
    _beam(deck, (-9.3, 7.6, 0.38), (1.45, 1.55, 1.16), crate)
    _beam(deck, (-9.2, 9.4, 0.26), (1.25, 1.25, 0.92), crate)
    _beam(deck, (-9.2, 7.6, 1.32), (1.05, 1.15, 0.74), crate)
    _beam(deck, (-9.1, 12.2, 0.28), (0.62, 0.62, 0.96), drum)
    _beam(deck, (-9.2, 13.1, 0.28), (0.62, 0.62, 0.96), drum)
    _beam(deck, (-8.4, 12.6, 0.28), (0.62, 0.62, 0.96), toolbox)
    # Steel shelving frame along far left wall.
    for dy in (15.4, 18.2):
        for dx in (-9.7, -8.7):
            _beam(deck, (dx, dy, 1.15), (0.08, 0.08, 2.7), steel)
    for z in (0.45, 1.35, 2.25):
        _beam(deck, (-9.2, 16.8, z), (1.1, 2.9, 0.07), steel)
    _beam(deck, (-9.2, 16.3, 0.80), (0.75, 0.95, 0.62), crate)

    # Right wall props for balance during launch.
    _beam(deck, (9.3, 6.2, 0.38), (1.4, 1.8, 1.16), crate)
    _beam(deck, (9.2, 8.4, 0.28), (0.62, 0.62, 0.96), drum)
    _beam(deck, (9.3, 14.5, 0.42), (1.5, 2.1, 1.24), crate)
    _beam(deck, (9.1, 14.4, 1.36), (1.1, 1.2, 0.66), crate)

    deck.set_two_sided(True)
    deck.flatten_strong()

    # Heavy sliding steel hangar doors (no glowing amber LED strips).
    door = NodePath("door")
    _beam(door, (0, 0, 4.15), (7.6, 0.24, 8.7), siding)
    for z in (0.5, 2.4, 4.3, 6.2, 8.0):
        _beam(door, (0, -0.17, z), (7.56, 0.16, 0.14), steel)
    for x in (-3.62, -1.22, 1.22, 3.62):
        _beam(door, (x, -0.24, 4.15), (0.20, 0.18, 8.62), steel)
    door.set_two_sided(True)
    door.flatten_strong()
    return deck, door


def build_hangar_hall(parent, opening: float = HANGAR_DOOR_IDLE):
    """Attach the shared 3D workshop hangar and its sliding doors."""
    hall = parent.attach_new_node("hall")
    deck, door = _bay_geometry()
    deck.copy_to(hall)
    doors = [door.copy_to(hall) for _ in range(2)]
    hall.set_shader(shader(BAY_VERT, BAY_FRAG), 10)
    hall.set_shader_input("opening", float(opening))
    hall.set_shader_input("travel", 0.0)
    for side, panel in zip((-1, 1), doors):
        panel.set_pos(side * (3.78 + 7.75 * opening), 22.0, 0.0)
    return hall, doors


class Hangar:
    def __init__(self, parent):
        self.root = parent.attach_new_node("hangar")
        self.sky = build_sky(self.root, "STORM")
        self.hall, self.doors = build_hangar_hall(self.root, opening=HANGAR_DOOR_IDLE)
        self.stage = self.root.attach_new_node("stage")
        self.table = turntable()
        self.table.reparent_to(self.stage)
        self.mount = self.stage.attach_new_node("launch_mount")
        self.launcher = build_launch_port()
        self.launcher.reparent_to(self.mount)
        self.bird = None
        self.model_id = None
        self.heading = HANGAR_HEADING_IDLE
        self._camera = None

    def select(self, spec, bomb_count):
        if self.model_id != spec.id:
            if self.bird:
                self.bird.remove_node()
            self.model_id = spec.id
            self.bird = build_mechanical_bird(spec, bomb_count, perched=False)
            self.bird.reparent_to(self.mount)
            self.bird.set_pos(0.0, 0.0, RAIL_PIVOT_Z)
            self.bird.set_p(RAIL_PITCH_DEG)
            self.mount.set_scale(0.88)
            self.mount.set_h(0.0)
            self.turn(HANGAR_HEADING_IDLE)

    def _apply_camera(self):
        if self._camera is None:
            return
        h = -self.heading
        aim_q = Quat()
        aim_q.set_hpr((h, 0.0, 0.0))
        self._camera.set_pos(
            Vec3(0.0, 0.0, HANGAR_CAM_LIFT)
            + aim_q.xform(Vec3(HANGAR_CAM_LATERAL, -HANGAR_CAM_DIST, 0.0))
        )
        self._camera.set_hpr(h, HANGAR_CAM_PITCH, 0.0)

    def turn(self, angle):
        self.heading = angle
        self.table.set_shader_input("heading", 0.0)
        self._apply_camera()

    def layout(self, aspect, camera, lens):
        self._camera = camera
        self._apply_camera()
        lens.set_near_far(0.08, 8500)
        lens.set_fov(math.degrees(2 * math.atan(0.265 * max(aspect, 1.78))))


RAIN = """#version 130
in vec2 uv;
uniform float seconds;
uniform float wet;
float random2(vec2 cell) {
    vec3 q=fract(cell.xyx*.1031);
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float drops(vec2 p, float t, vec2 grid) {
    p.x-=p.y*.136;
    p*=grid;
    p.y+=t+random2(vec2(floor(p.x),.0));
    vec2 tile=floor(p);
    vec2 local=fract(p);
    float seed=random2(tile);
    float width=max(.055,fwidth(local.x)*.6);
    float body=1.-smoothstep(.018,width,abs(local.x-seed));
    return body*smoothstep(.24,.56,local.y)*(1.-smoothstep(.56,.67,local.y))*step(.887,seed);
}
void main(){
    float a = drops(uv,seconds*13.,vec2(130,11))*.12;
    a += drops(uv,seconds*17.,vec2(243,19))*.078;
    gl_FragColor=vec4(.72,.84,1.,a*wet);
}
"""


def build_rain(parent, weather):
    if weather == "CLEAR":
        return None
    rain = screen(parent, "rain", RAIN, overlay=True)
    rain.set_shader_input("seconds", 0.0)
    rain.set_shader_input("wet", WEATHER[weather][1])
    return rain


# Resolve high-contrast geometric edges while preserving HUD and type. This
# replaces only the final fullscreen pass. simplepbr still handles HDR and MSAA.
RESOLVE_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec2 uv;
void main() {
    uv=p3d_MultiTexCoord0;
    gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex;
}
"""

RESOLVE = """#version 130
in vec2 uv;
uniform sampler2D tex;
vec3 film(vec3 hdr){
    vec3 x=max(vec3(0.),hdr-.004);
    return x*(6.2*x+.5)/(x*(6.2*x+1.7)+.06);
}
float luma(vec3 c) {return dot(c,vec3(.22,.71,.07));}
void main(){
    vec2 px=1./vec2(textureSize(tex,0));
    vec3 hdr=texture(tex,uv).rgb;
    vec3 c=film(hdr);
    vec3 n=film(texture(tex,uv+vec2(0.,px.y)).rgb);
    vec3 s=film(texture(tex,uv-vec2(0.,px.y)).rgb);
    vec3 e=film(texture(tex,uv+vec2(px.x,0.)).rgb);
    vec3 w=film(texture(tex,uv-vec2(px.x,0.)).rgb);
    vec2 edge=vec2(luma(e-w),luma(n-s));
    float sharp=smoothstep(.08,.42,length(edge));
    vec3 mean=(n+s+e+w)*.25;
    c=mix(c,mean,.36*sharp+.18*smoothstep(.08,.23,abs(luma(mean-c))));
    // Restrained halation around the brightest reflections, never on menus.
    vec3 glow=vec3(0.);
    for(int i=0;i<8;i++){
        float a=float(i)*2.4;
        vec2 stepUV=vec2(cos(a),sin(a))*px*(1.6+float(i)*.95);
        glow+=clamp(texture(tex,uv+stepUV).rgb-1.22,0.,3.);
    }
    c+=glow*.0038;
    float vignette=dot(uv-.5,uv-.5);
    c*=1.-.32*vignette;
    c=(c-.43)*1.045+.43;
    float dither=fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.005838))));
    gl_FragColor=vec4(c+.009*(dither-.5),1.);
}
"""


def apply_finish(pipeline):
    # A different simplepbr backend can still use its native tonemapper.
    quad = getattr(pipeline, "_post_process_quad", None)
    if quad:
        quad.set_shader(shader(RESOLVE_VERT, RESOLVE))
