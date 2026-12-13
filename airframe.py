"""Aircraft finish, window reflections and localized scorch marks."""

import math
from environment import COLOR, WEATHER, shader
from flight_ground import NOISE

VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform mat3 p3d_NormalMatrix;
uniform mat4 p3d_ViewMatrixInverse;
uniform mat4 worldToPlane;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
out vec3 pos;
out vec3 local;
out vec3 normal;
void main() {
    vec4 p=p3d_ModelMatrix*p3d_Vertex;
    pos=p.xyz;
    local=(worldToPlane*p).xyz;
    normal=mat3(p3d_ViewMatrixInverse)*p3d_NormalMatrix*p3d_Normal;
    gl_Position=p3d_ModelViewProjectionMatrix*p3d_Vertex;
}
"""

FRAG = (
    """#version 130
uniform struct {
    vec4 baseColor;
    vec4 emission;
    float metallic;
    float roughness;
} p3d_Material;
uniform vec3 camera_world_position;
uniform vec4 contact;
uniform vec3 haze;
uniform float wet;
uniform float scale;
in vec3 pos;
in vec3 local;
in vec3 normal;
"""
    + COLOR
    + NOISE
    + """
float seam(float value, float width) {
    return 1.-smoothstep(width, width+fwidth(value), abs(value));
}
void main() {
    vec3 n=normalize(normal);
    vec3 v=normalize(camera_world_position-pos);
    vec3 r=reflect(-v,n);
    vec3 p=local/scale;
    vec3 sun=normalize(vec3(-.423,.86,.295));
    vec3 halfVec=normalize(v+sun);
    vec3 albedo=p3d_Material.baseColor.rgb;
    float metal=p3d_Material.metallic;
    float rough=p3d_Material.roughness;
    float fresnel=pow(1.-clamp(dot(v,n),0.,1.),4.);
    float lit=max(0.,dot(n,sun));
    float spec=pow(max(dot(n,halfVec),0.),mix(370.,54.,rough));
    float daylight=1.-.58*wet;
    vec3 env=mix(vec3(.12,.155,.19),vec3(.67,.765,.885),smoothstep(-.45,.55,r.z));
    vec3 sky=mix(vec3(.079,.104,.136),vec3(.69,.77,.875),smoothstep(-.72,.98,n.z));
    float glint=exp(-abs(r.z-.13)*20.);
    vec3 finish=albedo*sky*mix(.88,.49,wet);
    finish+=albedo*vec3(1.,.884,.762)*lit*daylight*.72;
    finish+=vec3(1.,.92,.79)*spec*daylight*.96;
    finish+=env*(.05+.54*fresnel+.07*metal+glint*.135)*(.89-rough);
    if(rough<.12) finish=env*(.07+.17*fresnel+.12*glint)+spec*.7;

    // Contact shadows at the root and panel breaks across the outer wings.
    float x=abs(p.x);
    float chord=p.y-.5+.409*(x-1.45);
    float recess=exp(-pow(abs(x-1.65)*1.61,2.)-chord*chord*.08-abs(p.z+.42)*1.29);
    finish*=1.-.53*recess;
    if (x>2. && abs(p.z+.45-.08*(x-1.45))<.49 && abs(chord)<3.2) {
        float y=chord/max(.9,6.2-.34*(x-1.45));
        float trim=seam(y+.19,.0014)+seam(y-.344,.0016);
        trim+=seam(fract(x*.33)-.5,.0012)*step(y,-.19);
        finish*=1.-.24*clamp(trim,0.,1.);
    }

    vec2 uv=vec2(p.y,p.z+.37*p.x);
    float dirt=noise(uv*11.)*.61+.39*noise(uv*38.);
    finish*=.94+.104*dirt;
    if (contact.w>0.) {
        vec3 delta=p-contact.xyz;
        float trail=clamp(-delta.y*.15,0.,1.);
        delta.y*=mix(1.,.29,trail);
        float burn=length(delta)+noise(uv*1.15)*.84+dirt*.42;
        float s=contact.w;
        float soot=1.-smoothstep(1.1*s,2.97*s,burn);
        finish=mix(finish,vec3(.009,.011,.015)*(.28+dirt),soot*.98);
        finish+=vec3(1.,.253,.032)*s*max(0.,1.-burn/4.8)*(.3+.57*dirt);
    }
    finish+=p3d_Material.emission.rgb*2.;
    float d=length(camera_world_position-pos);
    float fog=1.-exp(-max(0.,d-98.)*(.00057+.00028*wet));
    gl_FragColor=vec4(linearLight(mix(sqrt(max(finish,0.)),haze,fog)),1.);
}
"""
)


def paint(plane, size, weather):
    haze, wet = WEATHER[weather]
    plane.set_shader(shader(VERT, FRAG), 10)
    plane.set_shader_input("wet", wet)
    plane.set_shader_input("scale", float(size.scale))
    plane.set_shader_input("haze", haze)
    plane.set_shader_input("contact", 0.0, 0.0, 0.0, 0.0)


def pose(plane, world, anchor=None, time=0.0, crash=False, scale=1.0):
    plane.set_shader_input("worldToPlane", world.get_mat(plane))
    if anchor is not None:
        heat = (1.0 if crash else 0.67) * min(1.0, time * 4.0) * (0.958 + 0.042 * math.sin(33.0 * time))
        plane.set_shader_input("contact", *(anchor / scale), heat)
