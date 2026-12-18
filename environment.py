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
    Shader,
    Texture,
    TexturePool,
    TransparencyAttrib,
)

from scene_builders import RAIL_PITCH_DEG, RAIL_PIVOT_Z, build_launch_port, build_mechanical_bird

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

BACK = (
    """#version 130
uniform sampler2D plate;
uniform float aspect;
uniform float opacity;
in vec3 ray;
in vec2 uv;
"""
    + COLOR
    + """
void main() {
    vec2 p = (uv - 0.5) * min(vec2(1.0), vec2(aspect/1.778,1.778/aspect)) + 0.5;
    vec2 d = vec2(0.0010,0.0018);
    vec3 c = texture(plate,p).rgb * 0.24;
    // Defocus the far wall, leaving the foreground and the subject sharp.
    d *= smoothstep(0.04,0.42,p.y);
    c += (texture(plate,p+d).rgb + texture(plate,p-d).rgb
        + texture(plate,p+vec2(-d.x,d.y)).rgb + texture(plate,p+vec2(d.x,-d.y)).rgb)*0.19;
    c *= 0.60 + 0.40*smoothstep(0.20,0.58,uv.x);
    c *= 0.66 + 0.34*smoothstep(0.0,0.22,uv.y);
    vec2 floorPos=vec2(-.47,-4.45)-1.41*ray.xy/min(ray.z,-.0001);
    c*=1.-.83*exp(-max(0.,length(floorPos)-1.14)*5.6);
    gl_FragColor = vec4(linearLight(c),opacity);
}
"""
)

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
uniform sampler2D plate;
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
float line(float v, float center,float size) {
    return 1.-smoothstep(size,size+max(0.001,fwidth(v)),abs(v-center));
}
void main() {
    vec2 p=local.xy;
    float r=length(p);
    float a=atan(p.x,-p.y);
    float z=local.z;
    float grain=hash(floor(gl_FragCoord.xy));
    vec3 c=vec3(0.085,0.104,0.124);
    vec3 blue=vec3(0.65,0.78,0.90);
    float gloss=0.25+0.75*pow(abs(sin(a*5.+0.3)),12.);
    if(z>=-0.0001){
        vec3 reflection=texture(plate,vec2(0.67+p.x*0.25,0.78+p.y*0.27),4.).rgb;
        c+=reflection*(0.39+0.055*grain);
        c+=blue*(0.15+grain*0.03)*smoothstep(-0.96,1.,p.y);
        c*=0.96+0.04*hash(vec2(floor(r*430.)));
        c*=1.-0.77*(line(r,0.82,0.006)+line(r,1.068,0.007));
        c+=blue*0.4*gloss*(line(r,0.829,0.003)+line(r,1.08,0.004));
        float bolt=length(vec2(r-0.945,fract(a*3.81972+0.5)-0.5));
        c=mix(c,vec3(0.04),line(bolt,0.,0.019));
        c+=blue*line(bolt,0.021,0.003)*gloss;
        vec2 q=mat2(cos(heading),-sin(heading),sin(heading),cos(heading))*p;
        c*=1.-0.81*contact*exp(-dot(q*vec2(2.75,1.85),q*vec2(2.75,1.85)));
        vec2 foot=vec2(abs(q.x)-0.12,q.y-0.04)*vec2(11.,6.);
        c*=1.-0.9*contact*exp(-dot(foot,foot));
        c+=blue*0.60*gloss*line(r,1.115,0.006);
    } else {
        c*=0.47+0.85*gloss;
        c+=blue*gloss*(0.55*line(z,-0.012,0.007)+0.32*line(z,-0.088,0.005));
        c*=1.-0.75*line(z,-0.057,0.016);
        float stripe=line(z,-0.056,0.003)*smoothstep(0.08,0.11,abs(sin(5.*a)));
        c+=vec3(.6,.8,0.97)*stripe;
        c*=0.28+0.72*smoothstep(-0.20,-0.11,z);
    }
    gl_FragColor=vec4(linearLight(c+0.018*(grain-0.5)),1.);
}
"""
)


def turntable():
    profile = (
        (0.0, 0.0),
        (1.12, 0.0),
        (1.135, -0.015),
        (1.135, -0.04),
        (1.115, -0.045),
        (1.115, -0.073),
        (1.14, -0.085),
        (1.14, -0.18),
        (1.16, -0.19),
        (1.16, -0.21),
    )
    data = GeomVertexData("lathe", GeomVertexFormat.get_v3(), Geom.UH_static)
    write = GeomVertexWriter(data, "vertex")
    tris = GeomTriangles(Geom.UH_static)
    for i in range(161):
        a = math.tau * i / 160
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
    result.set_shader_input("plate", texture("hangar"))
    result.set_shader_input("contact", 1.0)
    return result


class Hangar:
    def __init__(self, parent):
        self.root = parent.attach_new_node("hangar")
        self.back = screen(self.root, "maintenance bay", BACK)
        self.back.set_shader_input("plate", texture("hangar"))
        self.back.set_shader_input("opacity", 1.0)
        self.stage = self.root.attach_new_node("stage")
        self.table = turntable()
        self.table.reparent_to(self.stage)
        self.mount = self.stage.attach_new_node("launch_mount")
        self.launcher = build_launch_port()
        self.launcher.reparent_to(self.mount)
        self.bird = None
        self.model_id = None
        self.heading = 119.0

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
            self.turn(119.0)

    def turn(self, angle):
        self.heading = angle
        self.mount.set_h(angle)
        self.table.set_shader_input("heading", math.radians(angle))

    def layout(self, aspect, camera, lens):
        self.back.set_shader_input("aspect", aspect)
        self.stage.set_x(0.47)
        camera.set_pos(0, -4.45, 1.20)
        camera.look_at(0, 0, 0.595)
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
