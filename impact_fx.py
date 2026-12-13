"""Short, time-based external replay. Positions live in render space."""

from dataclasses import dataclass
import math
import random

from panda3d.core import CardMaker, NodePath, TransparencyAttrib, Vec3

from environment import shader
from flight_ground import NOISE

# Particle quads face the lens in view space. Noise travels through each
# expanding cloud rather than rotating a fixed sprite towards the camera.
VERT = """#version 130
uniform mat4 p3d_ModelViewMatrix;
uniform mat4 p3d_ProjectionMatrix;
uniform vec4 puff;
in vec4 p3d_Vertex;
out vec2 coord;
void main(){
    vec4 c=p3d_ModelViewMatrix*vec4(0.,0.,0.,1.);
    coord=p3d_Vertex.xz;
    c.xy += coord*puff.xy;
    gl_Position=p3d_ProjectionMatrix*c;
}
"""

PLUME = (
    """#version 130
in vec2 coord;
uniform vec4 puff;
uniform vec3 heat;
"""
    + NOISE
    + """
float fbm(vec2 p) {
    mat2 turn=mat2(1.67,-1.26,1.26,1.67);
    float v=.52*noise(p);
    p=turn*p;
    v+=.262*noise(p);
    p=turn*p;
    v+=.126*noise(p);
    p=turn*p;
    v+=.061*noise(p);
    return v+.031*noise(turn*p);
}
void main(){
    float t=puff.z;
    vec2 q=coord;
    if (dot(q,q)>1.) discard;
    vec2 p=q*1.96+puff.w-vec2(.13*t,t*.78);
    vec2 drift=vec2(noise(p*1.21+t*.52),noise(p*1.73-t*.62));
    float n=fbm(p+drift*.97);
    float billow=fbm(p*1.91+drift+n+vec2(0.,-t));
    float d=length(q)+(n-.5)*.54+(billow-.5)*.25;
    float density=(1.-smoothstep(.34,.845,d))*(1.-smoothstep(.79,1.,length(q)));
    float rim=clamp(.62*q.y-.28*q.x+.45*billow+n*.43,0.,1.);
    vec3 smoke=mix(vec3(.005,.006,.009),vec3(.139,.157,.176),
                   pow(rim,2.4)*.83+.09*billow);
    smoke*=mix(.57,1.35,heat.z);
    float temp=heat.x*(1.23-d*.72+(billow-.55)*1.12+n*.16);
    vec3 fire=vec3(2.55,.16,.005)*smoothstep(.30,.89,temp);
    fire+=vec3(4.8,1.58,.065)*smoothstep(.78,1.38,temp);
    fire+=vec3(3.85,3.75,1.51)*smoothstep(1.15,1.6,temp);
    gl_FragColor=vec4(smoke+fire,heat.y*density);
}
"""
)

EMBER = """#version 130
in vec2 coord;
uniform vec3 heat;
void main(){
    float d=length(coord);
    gl_FragColor=vec4(heat.x*vec3(4.,.92,.095),heat.y*(1.-smoothstep(.24,.96,d)));
}
"""


@dataclass
class Particle:
    path: NodePath
    start: Vec3
    velocity: Vec3
    life: float
    radius: float
    seed: float
    heat: float
    spark: bool
    age: float = 0.0


class ExplosionEffect:
    def __init__(self, parent, origin_pos, is_crash, seed=101):
        self.rng = random.Random(seed)
        self.crash = is_crash
        self.root = parent.attach_new_node("replay fx")
        self.parts = []
        self.emission = 0.0
        self.previous = Vec3(*origin_pos)
        cm = CardMaker("turbulent plume")
        cm.set_frame(-1, 1, -1, 1)
        self.template = NodePath(cm.generate())
        self.template.set_depth_write(False)
        self.template.set_transparency(TransparencyAttrib.M_alpha)
        self.template.set_two_sided(True)
        self.template.set_shader(shader(VERT, PLUME), 10)
        self.ember = self.template.copy_to(NodePath("spark source"))
        self.ember.set_shader(shader(VERT, EMBER), 11)
        rnd = self.rng.uniform
        for _ in range(22 if is_crash else 10):
            direction = Vec3(rnd(-1, 1), rnd(-1, 1), rnd(-0.87, 1.1))
            self._spawn(
                self.previous,
                direction * rnd(6, 21),
                rnd(0.85, 1.95),
                rnd(3.0, 6.3) if is_crash else rnd(1.8, 3.1),
                rnd(1.38, 2.4),
            )
        for _ in range(88 if is_crash else 45):
            v = Vec3(rnd(-1, 1), rnd(-1, 1), rnd(-0.85, 1.0)) * rnd(11, 39)
            self._spawn(self.previous, v, rnd(0.39, 1.49), rnd(0.031, 0.109), 1.0, True)
        self.update(0.0, self.previous)

    def _spawn(self, pos, velocity, life, radius, temperature, spark=False):
        path = (self.ember if spark else self.template).copy_to(self.root)
        # Use the actual particle radius for frustum culling.
        path.set_scale(radius * 1.4)
        self.parts.append(
            Particle(
                path, Vec3(pos), velocity, life, radius, self.rng.uniform(1.0, 137.0), temperature, spark
            )
        )

    def update(self, dt, emit_pos):
        current = Vec3(*emit_pos)
        rnd = self.rng.uniform
        self.emission += dt
        interval = 0.03 if self.crash else 0.061
        while self.emission >= interval:
            self.emission -= interval
            pos = current + (self.previous - current) * (self.emission / max(0.00001, dt))
            v = Vec3(rnd(-1.1, 1.1), rnd(-0.9, 0.9), rnd(3.3, 6.2))
            self._spawn(pos, v, rnd(1.78, 2.86), rnd(2.35, 4.3) if self.crash else rnd(1.9, 3.1), 0.1)
            if self.crash:
                self._spawn(pos, v * 0.51, rnd(0.26, 0.54), rnd(1.8, 2.85), rnd(1.28, 1.81))
                self._spawn(pos, v * 4.7, 0.63, rnd(0.04, 0.095), 0.85, True)
        self.previous = current
        live = []
        for part in self.parts:
            part.age += dt
            t, u = part.age, part.age / part.life
            if u >= 1:
                part.path.remove_node()
                continue
            live.append(part)
            if part.spark:
                center = part.start + part.velocity * (t / (1.0 + 0.45 * t)) + Vec3(0.6, 0, -4.905) * t * t
                radius = part.radius
                width, height, alpha, temp = radius, radius * 1.6, 1.0 - u * u, part.heat * (1.0 - u)
            else:
                center = (
                    part.start
                    + part.velocity * ((1.0 - math.exp(-2.0 * t)) * 0.5)
                    + Vec3(1.24 * t, 0.0, 3.22 * t * t)
                )
                width = part.radius * (0.41 + 1.2 * math.sqrt(u))
                height = width * (0.91 + 0.22 * u)
                alpha = min(0.96, 1.68 * (1.0 - u))
                temp = part.heat * max(0.0, 1.0 - u * 1.67) ** 1.54
            part.path.set_pos(center)
            part.path.set_shader_input("puff", width, height, t, part.seed)
            part.path.set_shader_input("heat", temp, alpha, u)
        self.parts = live

    def destroy(self):
        self.root.remove_node()
        self.parts.clear()
