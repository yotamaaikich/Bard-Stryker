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
out vec3 slopeNormal;
"""
    + NOISE
    + """
#ifndef OCEAN
float ridge(vec2 p) {
    return 1.-abs(2.*noise(p)-1.);
}
float elevation(vec2 w){
    float d=length(w-camera_world_position.xy);
    // Distort the watershed before adding smaller spurs. Keep the approach
    // flat enough for the buildings and flight path on each map.
    vec2 p=w*.00065;
    p+=.22*vec2(noise(p*1.71),noise(p*1.63+7.3));
    mat2 turn=mat2(.8,.6,-.6,.8);
    float mass=noise(p*1.04+.21);
    float folds=.48*ridge(p*1.62)+.27*ridge(turn*p*3.7)
                +.16*ridge(p*7.8)+.09*ridge(turn*p*16.2);
    float relief=(.21+.79*mass)*(.24+.76*folds);
    #ifdef MOUNTAIN
        float z=3.+(110.+smoothstep(820.,3150.,d)*850.)*relief;
    #elif defined(PLAINS)
        float z=10.*mass+smoothstep(1550.,3550.,d)*435.*relief;
    #else
        float z=smoothstep(1800.,3270.,d)*605.*relief;
    #endif
    z*=1.-smoothstep(3960.,5600.,d);
    return z*mix(smoothstep(0.,75.,camera_world_position.z),1.,smoothstep(90.,165.,d));
}
#endif
void main() {
    vec4 local=p3d_Vertex;
    vec2 w=(p3d_ModelMatrix*local).xy;
#ifdef OCEAN
    slopeNormal=vec3(0.,0.,1.);
#else
    local.z=elevation(w);
    vec2 h=vec2(25.,0.);
    slopeNormal=normalize(vec3(elevation(w-h)-elevation(w+h),
                               elevation(w-h.yx)-elevation(w+h.yx), 2.*h.x));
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
uniform sampler2D woodland;
in vec3 slopeNormal;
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
// Two small tracts of uninterrupted canopy in fields.png. Mirror and rotate
// them at different scales so a forest never inherits streets or farm plots.
float canopy(vec2 p,float grove){
    vec2 a=abs(fract(p/153.)*2.-1.);
    vec2 b=abs(fract(mat2(.8,.6,-.6,.8)*p/219.)*2.-1.);
    float pine=texture(woodland,vec2(.105,.562)+a*.081,-.65).g;
    float leaf=texture(woodland,vec2(.253,.408)+b*.072,-.65).g;
    return mix(pine,leaf,smoothstep(.18,.84,grove));
}
vec3 hillside(vec3 n,float d) {
    vec2 p=pos.xy;
    float grove=.68*noise(p*.009)+.32*noise(p*.028);
    float grain=canopy(p,grove);
    float crag=.59*noise(p*.063+pos.z*.019)+.41*noise(p*.181+pos.z*.17);
    float exposed=1.-n.z+.33*(crag-.48)+pos.z*.00048;
    float stone=smoothstep(.26,.46,exposed+.25*(grain-.25));
    vec3 trees=mix(vec3(.038,.103,.092),vec3(.218,.248,.117),grove);
    vec3 rock=mix(vec3(.12,.135,.151),vec3(.53,.51,.47),crag);
    vec3 land=mix(trees*(.36+2.46*grain),rock*(.65+grain),stone);
    float sun=max(dot(n,normalize(vec3(-.73,.22,.59))),0.);
    land*=mix(vec3(.45,.59,.82),vec3(1.45,1.36,1.10),sun)*shadow(p);
    land*=mix(vec3(1.),vec3(.53,.64,.77),wet);
    float fog=1.-exp(-pow(d*(.000305+.00016*wet),1.83));
    fog+=.29*(1.-fog)*(1.-smoothstep(65.,260.,pos.z))*smoothstep(300.,1800.,d);
    vec3 mist=mix(haze*vec3(.82,.91,.99),haze,smoothstep(2100.,5700.,d));
    return linearLight(mix(mix(land,mist,fog),haze,smoothstep(4350.,5640.,d)));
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
    gl_FragColor=vec4(atmosphere(c,d),1.);
#elif defined(MOUNTAIN)
    gl_FragColor=vec4(hillside(normalize(slopeNormal),d),1.);
#else
    vec2 uv=p/1110.+vec2(.612,.425);
    float extent=length(view.xy)+(noise(p*.0039)-.5)*220.;
    #ifdef CITY
        c=texture(detail,uv).rgb;
        c=mix(c,vec3(.119,.182,.21),.14);
        float forest=smoothstep(1390.,1680.,extent);
    #else
        float mask=smoothstep(.24,.79,noise(p*.0019));
        vec3 base=texture(detail,uv).rgb;
        vec3 second=texture(detail,mat2(.63,.53,-.53,.63)*uv+0.181).rgb;
        c=mix(mix(base,second,mask),vec3(.19,.245,.25),.25);
        float forest=smoothstep(1070.,1440.,extent);
    #endif
    vec3 n=normalize(slopeNormal);
    c*=.64+.66*max(dot(n,vec3(-.54,.67,.51)),0.);
    gl_FragColor=vec4(mix(atmosphere(c,d),hillside(n,d),forest),1.);
#endif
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
    v.z*=smoothstep(5.,55.,camera_world_position.z+dist*.40);
    // Sink the whole building. Flattening only its height left a white roof
    // drawn at ground level among the trees.
    v.z-=175.*smoothstep(1290.,1650.,dist);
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


GRID_STEP = 32


@lru_cache(maxsize=1)
def ground_grid():
    points, indices = array("f"), array("I")
    n = 361
    axis = [(i - n // 2) * GRID_STEP for i in range(n)]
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
        self.surface.set_shader_input("woodland", texture("fields"))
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
        # Step by whole cells so the triangulation stays fixed as the camera moves.
        x = round(pos[0] / GRID_STEP) * GRID_STEP
        y = round(pos[1] / GRID_STEP) * GRID_STEP
        self.surface.set_pos(x, y, 0)
        self.root.set_shader_input("seconds", float(seconds))
        anchor = round(pos[0] / 1110.0), round(pos[1] / 1110.0)
        if self.tiles and self.anchor != anchor:
            self.anchor = anchor
            for tile, i, j in self.tiles:
                tile.set_pos((i + anchor[0]) * 1110, (j + anchor[1]) * 1110, 0)

    def destroy(self):
        self.root.remove_node()
