"""Continuous ground surface, distant ridgelines and batched urban geometry."""

from array import array
from functools import lru_cache
import math
import random

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    OmniBoundingVolume,
    TransparencyAttrib,
)
from environment import COLOR, WEATHER, shader, texture

# Sample in world coordinates so the map never slides underneath the camera.
NOISE = """
float hash(vec2 p){
    vec3 q=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    q+= dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
float noise(vec2 p){
    vec2 i=floor(p);
    vec2 f=fract(p);
    f=f*f*(3.-2.*f);
    return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),
               mix(hash(i+vec2(0.,1.)),hash(i+vec2(1.)),f.x),f.y);
}
"""

SURFACE_VERT = (
    """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform vec3 camera_world_position;
in vec4 p3d_Vertex;
out vec3 pos;
"""
    + NOISE
    + """
void main() {
    vec4 local=p3d_Vertex;
    vec2 w=(p3d_ModelMatrix*local).xy;
    float d=length(w-camera_world_position.xy);
#ifndef OCEAN
    vec2 q=w*0.0016;
    float small=noise(q*6.3)*.075+noise(q*14.)*.038;
    float mountain=noise(q*.68)*.64+noise(q*1.83)*.25+small;
    float nearField=smoothstep(710.,2340.,d);
    // Distant ridges are decorative. Keep the playable airspace clear.
    #ifdef MOUNTAIN
        local.z = 3.+(95.+nearField*535.)*pow(mountain,1.64);
    #elif defined(PLAINS)
        local.z = 13.*mountain+smoothstep(1100.,3000.,d)*490.*mountain*mountain;
    #else
        local.z = smoothstep(1750.,3300.,d)*560.*mountain*mountain;
    #endif
    local.z *= smoothstep(0., 70.,camera_world_position.z)+smoothstep(95.,150.,d)
               *(1.-smoothstep(0.,70.,camera_world_position.z));
#endif
    pos=(p3d_ModelMatrix*local).xyz;
    gl_Position=p3d_ModelViewProjectionMatrix*local;
}
"""
)

AIR = """
in vec3 pos;
uniform sampler2D detail;
uniform vec3 haze;
uniform float wet;
uniform vec3 camera_world_position;
float shadow(vec2 p) {
    float f=noise(p*.0018)+noise(p*.0053)*.35;
    return .69+.31*smoothstep(.27,.88,f);
}
vec3 atmosphere(vec3 c,float d){
    c*=mix(vec3(1.04,1.01,.984), vec3(.49,.58,.71),wet)*shadow(pos.xy);
    float fog = 1.-exp(-pow(d*(0.00047+0.00032*wet),1.37));
    return linearLight(mix(c,haze,fog));
}
"""

SURFACE = (
    """#version 130
uniform float seconds;
"""
    + COLOR
    + NOISE
    + AIR
    + """
float swell(vec2 u) {
    u.y*=2.8;
    float w=noise(u+seconds*.4)+.44*noise(u*2.45-seconds*.74);
    return w+.24*noise(u*5.56+seconds*1.1);
}
void main(){
    vec3 view=camera_world_position-pos;
    float d=length(view);
    vec2 p=pos.xy;
    vec3 c;
#ifdef OCEAN
    vec2 q=p*0.083;
    float h=swell(q);
    vec2 grad=vec2(swell(q+vec2(.04,0)),swell(q+vec2(0,.04)))-h;
    vec3 n=normalize(vec3(grad,0.54));
    vec3 r=reflect(-normalize(view),n);
    float spec=max(dot(r,normalize(vec3(-.423,.86,.295))),0.);
    float edge=pow(1.-max(dot(n,normalize(view)),0.),3.);
    c=mix(vec3(.032,.188,.248), vec3(.125,.332,.39),smoothstep(.2,1.4,h));
    c=mix(c,haze,edge*.85)+vec3(.84,.74,.58)*(pow(spec,140.)*.48+pow(spec,580.)*1.02);
#else
    vec2 uv=p/1110.+vec2(.612,.425);
    #ifdef CITY
        c=texture(detail,uv).rgb;
        c=mix(c,vec3(.119,.182,.21),.14);
    #else
        float mask=smoothstep(.24,.79,noise(p*.0019));
        vec3 base=texture(detail,uv).rgb;
        vec3 second=texture(detail,mat2(.63,.53,-.53,.63)*uv+0.181).rgb;
        c=mix(base,second,mask);
        #ifdef MOUNTAIN
            c=mix(c,vec3(.072,.164,.118),.58);
            c+=.095*(noise(p*.12)-.5);
        #else
            c=mix(c,vec3(.19,.245,.25),.25);
        #endif
    #endif
    vec3 n=normalize(cross(dFdx(pos),dFdy(pos)));
    c*=.64+.66*max(dot(n,vec3(-.54,.67,.51)),0.);
#endif
    gl_FragColor=vec4(atmosphere(c,d),1.);
}
"""
)

CITY_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform vec3 camera_world_position;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
out vec3 side;
out vec3 pos;
void main() {
    vec4 v=p3d_Vertex;
    float dist=length((p3d_ModelMatrix*v).xy-camera_world_position.xy);
    v.z*=(1.-smoothstep(1370.,1720.,dist))*smoothstep(5.,55.,camera_world_position.z+dist*.40);
    pos = (p3d_ModelMatrix*v).xyz;
    side=p3d_Normal;
    gl_Position = p3d_ModelViewProjectionMatrix*v;
}
"""

CITY_FRAG = (
    """#version 130
in vec3 side;
"""
    + COLOR
    + NOISE
    + AIR
    + """
void main() {
    float d=distance(pos,camera_world_position);
    float shade=side.z;
    vec3 c;
    if(side.x==0. && side.y==0.) {
        c=vec3(.34,.365,.397)+shade*.29;
        c*=.57+.82*texture(detail,pos.xy/310.).rgb;
    } else {
        vec2 uv=vec2(dot(pos.xy,side.yx)/2.75,pos.z/3.7);
        vec2 f=abs(fract(uv)-.5);
        float lights=hash(floor(uv));
        float shine=max(0.,dot(side.xy,vec2(-.52,.84)));
        float windows=(1.-smoothstep(.24+.20*shade,.31+.20*shade,f.x))*
                       (1.-smoothstep(.20+.11*shade,.26+.11*shade,f.y));
        vec3 glass=mix(vec3(.07,.112,.158),haze,.1+lights*.36);
        if(lights>.912 && wet>.4) glass=vec3(1.,.756,.402);
        c=mix(mix(vec3(.258,.247,.23),vec3(.676,.68,.644),shade),glass,windows);
        c*=(.55+.7*shine)*(.36+.64*smoothstep(0.,19.,pos.z));
    }
    gl_FragColor=vec4(atmosphere(c,d),1.);
}
"""
)

SHADOW = """#version 130
in vec3 pos;
uniform vec3 camera_world_position;
void main(){
    float dist=distance(pos,camera_world_position);
    gl_FragColor=vec4(.008,.011,.016,.59*(1.-smoothstep(240.,1390.,dist)));
}
"""


def mesh(name, data, indices, normals=False):
    fmt = GeomVertexFormat.get_v3n3() if normals else GeomVertexFormat.get_v3()
    buf = GeomVertexData(name, fmt, Geom.UH_static)
    buf.modify_array(0).modify_handle().set_data(data.tobytes())
    tris = GeomTriangles(Geom.UH_static)
    tris.set_index_type(Geom.NT_uint32)
    tris.modify_vertices().modify_handle().set_data(indices.tobytes())
    geom = Geom(buf)
    geom.add_primitive(tris)
    node = GeomNode(name)
    node.add_geom(geom)
    return node


@lru_cache(maxsize=1)
def ground_grid():
    points, indices = array("f"), array("I")
    n = 241
    axis = [math.sinh((i / (n - 1) - 0.5) * 5.6) * 661 for i in range(n)]
    for i, y in enumerate(axis):
        for j, x in enumerate(axis):
            points.extend((x, y, 0))
            if i and j:
                k = i * n + j
                indices.extend((k - n - 1, k - n, k, k - n - 1, k, k - 1))
    node = mesh("heightfield", points, indices)
    node.set_bounds(OmniBoundingVolume())
    node.set_final(True)
    return node


@lru_cache(maxsize=1)
def blocks():
    # One shared block of low office buildings and taller clusters. Vertex
    # normal XY records the facade direction, Z carries a per-building tint.
    rng = random.Random(415)
    positions, indices = array("f"), array("I")
    shadows, shadow_indices = array("f"), array("I")

    def quad(target, faces, corners, attrib):
        n = len(target) // 6
        for point in corners:
            target.extend((*point, *attrib))
        faces.extend((n, n + 1, n + 2, n, n + 2, n + 3))

    def building(x, y, w, h, z, height, tint):
        corners = ((x - w, y - h), (x + w, y - h), (x + w, y + h), (x - w, y + h))
        roof = [(a, b, z + height) for a, b in corners]
        quad(positions, indices, roof, (0, 0, tint))
        for i, (nx, ny) in enumerate(((-1, 0), (0, -1), (1, 0), (0, 1))):
            pts = ((*corners[i - 1], z), (*corners[i], z), roof[i], roof[i - 1])
            quad(positions, indices, pts, (nx, ny, tint))
            if z == 0 and (ny < 0 or nx > 0):
                a, b = pts[0], pts[1]
                projection = [(xx + height * 0.64, yy - height * 1.23, 0.04) for xx, yy, _ in (b, a)]
                quad(shadows, shadow_indices, [(*a[:2], 0.04), (*b[:2], 0.04), *projection], (0, 0, 1))

    # The photographed roads are laid out in UV space. Divide the strips
    # between streets into varied lots and leave the intersections clear.
    streets = (0.0, 0.124, 0.264, 0.441, 0.549, 0.752, 0.902, 1.0)
    cross = (0.0, 0.075, 0.257, 0.405, 0.61, 0.724, 0.915, 1.0)
    for u0, u1 in zip(streets, streets[1:]):
        for v0, v1 in zip(cross, cross[1:]):
            density = rng.uniform(0.42, 0.99)
            cols = max(2, round((u1 - u0) * rng.uniform(21, 36)))
            rows = max(2, round((v1 - v0) * rng.uniform(20, 32)))
            x0 = 1110 * (u0 - 0.612) + (21 if u0 == 0.752 else 10)
            x1 = 1110 * (u1 - 0.612) - (21 if u1 == 0.752 else 10)
            y0 = 1110 * (v0 - 0.425) + (20 if v0 == 0.405 else 10)
            y1 = 1110 * (v1 - 0.425) - (20 if v1 == 0.405 else 10)
            sx, sy = (x1 - x0) / cols, (y1 - y0) / rows
            for i in range(cols):
                for j in range(rows):
                    if rng.random() > density:
                        continue
                    x = x0 + sx * (i + rng.uniform(0.45, 0.55))
                    y = y0 + sy * (j + rng.uniform(0.45, 0.55))
                    center = math.exp(-((x - 130) ** 2 + (y - 366) ** 2) / 34400)
                    w, h = sx * rng.uniform(0.22, 0.441), sy * rng.uniform(0.26, 0.44)
                    floors = rng.choice((2, 3, 3, 4, 4, 5, 6, 8, 11))
                    if min(w, h) > 7:
                        floors += int(center * rng.uniform(2, 31))
                    height = 3.32 * floors
                    tint = rng.uniform(0.01, 0.99)
                    building(x, y, w, h, 0, height, tint)
                    if height > 20:
                        building(x + w * 0.22, y - h * 0.23, w * 0.37, h * 0.30, height, 3.05, tint * 0.86)
                    if height > 38:
                        building(x - w * 0.52, y + h * 0.36, w * 0.30, h * 0.36, height, 1.4, 0.24)
    return (mesh("facades", positions, indices, True), mesh("cast shadows", shadows, shadow_indices, True))


class Terrain:
    def __init__(self, parent, region, weather, origin):
        self.root = parent.attach_new_node("terrain")
        haze, wet = WEATHER[weather]
        self.root.set_shader_input("haze", haze)
        self.root.set_shader_input("wet", wet)
        self.root.set_shader_input("seconds", 0.0)
        self.root.set_shader_input("detail", texture("city" if region == "CITY" else "fields"))
        self.surface = self.root.attach_new_node(ground_grid().make_copy())
        define = f"#version 130\n#define {region}"
        self.surface.set_shader(
            shader(SURFACE_VERT.replace("#version 130", define), SURFACE.replace("#version 130", define)), 10
        )
        self.tiles = []
        self.anchor = None
        if region == "CITY":
            walls, shadows = blocks()
            for i in range(-2, 3):
                for j in range(-2, 3):
                    tile = self.root.attach_new_node("city")
                    wall = tile.attach_new_node(walls.make_copy())
                    wall.set_shader(shader(CITY_VERT, CITY_FRAG), 10)
                    shade = tile.attach_new_node(shadows.make_copy())
                    shade.set_shader(shader(CITY_VERT, SHADOW), 10)
                    shade.set_depth_write(False)
                    shade.set_transparency(TransparencyAttrib.M_alpha)
                    shade.set_two_sided(True)
                    self.tiles.append((tile, i, j))
        self.update(origin, 0.0)

    def update(self, pos, seconds):
        self.surface.set_pos(pos[0], pos[1], 0)
        self.root.set_shader_input("seconds", float(seconds))
        anchor = round(pos[0] / 1110.0), round(pos[1] / 1110.0)
        if self.tiles and self.anchor != anchor:
            self.anchor = anchor
            for tile, i, j in self.tiles:
                tile.set_pos((i + anchor[0]) * 1110, (j + anchor[1]) * 1110, 0)

    def destroy(self):
        self.root.remove_node()
