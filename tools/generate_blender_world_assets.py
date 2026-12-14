"""Blender 5.3 GLB generator for the autonomous transports and hangar.

Run via:
    "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe" --background --python tools/generate_blender_world_assets.py
"""

from __future__ import annotations

import math
import os
import sys

import bpy
import bmesh
from mathutils import Euler, Vector

OUT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "models")
)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.armatures, bpy.data.actions):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def make_mat(
    name: str,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.25,
    roughness: float = 0.35,
    emission_rgba: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_rgba is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def create_obj(name: str, bm: bmesh.types.BMesh, mats: list[bpy.types.Material], smooth: bool = True) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for m in mats:
        obj.data.materials.append(m)
    if smooth:
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj


def add_subsurf(obj: bpy.types.Object, levels: int = 2):
    mod = obj.modifiers.new("Subsurf", "SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def add_bevel(obj: bpy.types.Object, width: float = 0.04, segments: int = 2):
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = width
    mod.segments = segments
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    obj.select_set(False)


def build_lofted_tube(
    bm: bmesh.types.BMesh,
    rings: list[tuple[Vector, float, float]],
    seg: int = 24,
    cap_start: bool = True,
    cap_end: bool = True,
):
    ring_verts = []
    for c, rx, rz in rings:
        rv = []
        for j in range(seg):
            a = (j / seg) * math.tau
            rv.append(bm.verts.new(c + Vector((math.cos(a) * rx, 0.0, math.sin(a) * rz))))
        ring_verts.append(rv)
    for i in range(len(ring_verts) - 1):
        r0, r1 = ring_verts[i], ring_verts[i + 1]
        for j in range(seg):
            jn = (j + 1) % seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    if cap_start:
        bm.faces.new(list(reversed(ring_verts[0])))
    if cap_end:
        bm.faces.new(ring_verts[-1])


def make_swept_surface(
    name: str,
    side: int,
    root_pos: Vector,
    span: float,
    root_chord: float,
    tip_chord: float,
    sweep_y: float,
    dihedral_z: float,
    thickness: float,
    mat: bpy.types.Material,
    subsurf: int = 1,
) -> bpy.types.Object:
    """Create a realistic cambered airfoil wing/stabilizer/fin using multi-station bmesh."""
    bm = bmesh.new()
    stations = 5
    ring_verts = []
    for i in range(stations):
        t = i / (stations - 1)
        x = root_pos.x + side * span * t
        y_center = root_pos.y - sweep_y * t
        z_center = root_pos.z + dihedral_z * t
        chord = root_chord + (tip_chord - root_chord) * t
        th = thickness * (1.0 - 0.58 * t)
        pts = [
            Vector((x, y_center + chord * 0.50, z_center)),
            Vector((x, y_center + chord * 0.16, z_center + th * 0.62)),
            Vector((x, y_center - chord * 0.25, z_center + th * 0.42)),
            Vector((x, y_center - chord * 0.50, z_center - th * 0.05)),
            Vector((x, y_center - chord * 0.20, z_center - th * 0.34)),
            Vector((x, y_center + chord * 0.20, z_center - th * 0.40)),
        ]
        ring_verts.append([bm.verts.new(p) for p in pts])

    for i in range(stations - 1):
        r0, r1 = ring_verts[i], ring_verts[i + 1]
        n = len(r0)
        for j in range(n):
            jn = (j + 1) % n
            if side > 0:
                bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            else:
                bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bm.faces.new(list(reversed(ring_verts[0])) if side > 0 else ring_verts[0])
    bm.faces.new(ring_verts[-1] if side > 0 else list(reversed(ring_verts[-1])))

    obj = create_obj(name, bm, [mat], smooth=True)
    if subsurf > 0:
        add_subsurf(obj, levels=subsurf)
    return obj


def export_airliner(quad_engine: bool, out_path: str):
    clear_scene()
    white = make_mat("titanium", (0.32, 0.38, 0.44, 1.0), metallic=0.32, roughness=0.36)
    belly = make_mat("belly", (0.077, 0.094, 0.116, 1.0), metallic=0.32, roughness=0.34)
    navy = make_mat("graphite", (0.029, 0.038, 0.058, 1.0), metallic=0.30, roughness=0.30)
    stripe = make_mat("oxide", (0.84, 0.108, 0.014, 1.0), metallic=0.25, roughness=0.28)
    silver = make_mat("silver", (0.82, 0.86, 0.90, 1.0), metallic=0.92, roughness=0.18)
    glass = make_mat("glass", (0.009, 0.024, 0.044, 1.0), metallic=0.10, roughness=0.08)
    dark_core = make_mat("dark_core", (0.08, 0.10, 0.14, 1.0), metallic=0.72, roughness=0.36)
    red_led = make_mat("red_led", (1.0, 0.16, 0.16, 1.0), 0.0, 0.2, (1.0, 0.16, 0.16, 1.0), 3.0)
    grn_led = make_mat("grn_led", (0.16, 1.0, 0.34, 1.0), 0.0, 0.2, (0.16, 1.0, 0.34, 1.0), 3.0)

    # The fuselage, cabin trim and wraparound glazing share a single curved
    # surface. In particular, window frames cannot hover off a tapered body.
    trim = make_mat("aluminium", (.26, .29, .32, 1), metallic=.45, roughness=.38)
    seam = make_mat("join", (.38, .42, .47, 1), metallic=.34, roughness=.49)
    gold = make_mat("ochre", (.92, .43, .086, 1), metallic=.12)
    profile = [
        (-14.3, .03, .03, .61), (-13.9, .18, .18, .61),
        (-12.6, .59, .54, .59), (-11.1, 1.05, .91,.53), (-9.4, 1.49, 1.38,.35),
        (-7.4, 1.73, 1.72, .075), (-5.6, 1.8,1.855,0.),
        (6.75,1.8,1.855,0.), (9.34,1.784,1.82,-.02),
        (10.67,1.682,1.69,-.086), (11.57,1.55,1.50,-.151),
        (12.31,1.365,1.184,-.308), (12.81,1.175,.957,-.429),
        (13.46,.895,.709,-.512), (13.92,.552,.477,-.545),
        (14.16,.284,.26,-.545), (14.23,.132,.129,-.54), (14.245,.018,.018,-.54),
    ]

    def section(y):
        for i, (a,b) in enumerate(zip(profile,profile[1:])):
            if y <= b[0]:
                prev = profile[max(0,i-1)]
                nxt = profile[min(len(profile)-1,i+2)]
                span = b[0]-a[0]
                t = (y-a[0])/span
                for k in range(1,4):
                    s0 = (b[k]-prev[k])/(b[0]-prev[0])
                    s1 = (nxt[k]-a[k])/(nxt[0]-a[0])
                    yield (a[k]*(1+2*t)+s0*span*t)*(1-t)**2+(b[k]*(3-2*t)-s1*span*(1-t))*t*t
                break

    bm = bmesh.new()
    rings = []
    for a,b in zip(profile,profile[1:]):
        for k in range(6):
            y = a[0]+k*(b[0]-a[0])/6
            rx,rz,z = section(y)
            rings.append((Vector((0,y,z)),rx,rz))
    rings.append((Vector((0,14.245,-.54)),.018,.018))
    build_lofted_tube(bm, rings, seg=80)
    for f in bm.faces:
        if f.calc_center_median().z < -1.02:
            f.material_index = 1
    bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
    create_obj("fuselage",bm,[white,belly],smooth=True)

    skin = bmesh.new()
    def point(side,y,angle,lift):
        rx,rz,z = section(y)
        return skin.verts.new((side*(rx+lift)*math.cos(angle), y, z+(rz+lift)*math.sin(angle)))

    def panel(side, uv, mat, lift):
        verts = [point(side,y,angle,lift) for y,angle in uv]
        face = skin.faces.new(verts)
        face.material_index = mat
        face.normal_update()
        if face.normal.dot(Vector((side,0,0))) < 0:
            face.normal_flip()

    def pane(side, y, phi, width, height, slot, off):
        def rounded(value):
            return math.copysign(abs(value)**.66,value)

        body = []
        for j in range(24):
            angle = math.tau*j/24
            body.append((y+width*rounded(math.cos(angle)),phi+height*rounded(math.sin(angle))))
        panel(side,body,slot,off)

    for side in (-1,1):
        for width, desc, mat in ((.133,0,1),(.042,.17,2),(.013,.246,3)):
            prev = None
            for i in range(121):
                y = -13.+i/5.
                sweep = -.244 + .76*max(0.,(-y-3.)/10.)**2
                factor = min(1.,(11.1-y)*.38)
                here = [(y,sweep+desc*factor+d*width*factor) for d in (-1,1)]
                if prev:
                    panel(side, [prev[0],here[0],here[1],prev[1]],mat,.009)
                prev=here
        # Sealed loading hatches and three diagonal identification bars.
        for i in range(3):
            for j in range(18):
                a = .055 + j*.047
                y = -6.3 + i*.63 + a*.74
                panel(side, [(y,a),(y+.38,a),(y+.415,a+.047),(y+.035,a+.047)],2,.025)
        for y in (-8.54,5.7,9.84):
            width = 1.84 if y == 5.7 else .414
            # Door outline follows the cross section instead of a flat decal.
            for i in range(23):
                angle=-.49+i*.0475
                for edge in (y-width,y+width):
                    panel(side,[(edge,angle),(edge+.02,angle),(edge+.02,angle+.048),
                                (edge,angle+.048)],1,.018)
            for angle in (-.49,.601):
                panel(side,[(y-width,angle),(y+width+.02,angle),(y+width+.02,angle+.012),
                            (y-width,angle+.012)],1,.021)
            for latch in (-.26,.17,.48):
                pane(side,y-width+.09,latch,.073,.024,1,.028)
        # Split the cockpit glass into six panes with narrow ivory mullions.
        for edges in (
            ((10.64,.409,10.91,.742),(11.22,.424,11.41,.806)),
            ((11.28,.424,11.47,.82),(12.05,.668,11.99,1.047)),
            ((12.094,.702,12.02,1.072),(12.98,1.549,12.346,1.549)),
        ):
            def sample(u,v):
                a,b,c,d = [l+(r-l)*u for l,r in zip(*edges)]
                return a+(c-a)*v, b+(d-b)*v
            for i in range(10):
                for j in range(6):
                    coords=[sample((i+u)/10,(j+v)/6) for u,v in ((0,0),(1,0),(1,1),(0,1))]
                    panel(side,coords,0,.019)
        for y in (-10.,-6.58,-4.03,-1.48,1.07,3.62,6.17,8.72,10.4,13.16):
            for i in range(52):
                t=-1.56+i*.06
                panel(side,[(y,t),(y+.011,t),(y+.011,t+.06),(y,t+.06)],5,.01)
    create_obj("paint and glazing",skin,[glass,navy,stripe,gold,trim,seam],smooth=False)
    for side in (-1,1):
        # Swept Main Wing + Blended Upturned Winglet + Wingtip Strobe
        make_swept_surface(
            f"main_wing_{side}",
            side=side,
            root_pos=Vector((side * 1.45, 0.5, -0.45)),
            span=13.2,
            root_chord=6.2,
            tip_chord=1.7,
            sweep_y=5.4,
            dihedral_z=1.05,
            thickness=0.68,
            mat=belly,
            subsurf=1,
        )

        # Upturned Blended Winglet (pointing UP along +Z!)
        winglet = make_swept_surface(
            f"winglet_{side}",
            side=1,
            root_pos=Vector((0, 0, 0)),
            span=1.65,
            root_chord=1.60,
            tip_chord=0.68,
            sweep_y=0.95,
            dihedral_z=0.0,
            thickness=0.16,
            mat=navy,
            subsurf=1,
        )
        # Rotate +X span upward around Y by -90 deg (with slight outward cant)
        winglet.location = Vector((side * 14.55, -4.85, 0.60))
        winglet.rotation_euler = Euler((0.0, math.radians(-78 if side > 0 else -102), 0.0), "XYZ")

        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(side * 14.65, -4.85, 0.62))
        strobe = bpy.context.active_object
        strobe.scale = (0.34, 0.54, 0.24)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        strobe.data.materials.append(red_led if side == -1 else grn_led)

        # Swept Horizontal Tail Stabilizer
        make_swept_surface(
            f"h_stab_{side}",
            side=side,
            root_pos=Vector((side * 0.45, -11.4, 0.55)),
            span=4.6,
            root_chord=2.8,
            tip_chord=1.1,
            sweep_y=1.8,
            dihedral_z=0.28,
            thickness=0.26,
            mat=belly,
            subsurf=1,
        )

        # Twin or Quad High-Bypass Turbofans mounted cleanly UNDER wing
        eng_list = [(5.2, 0.6, -1.48, 1.0)]
        if quad_engine:
            eng_list.append((9.6, -1.35, -1.16, 0.85))
        for e_idx, (ex, ey, ez, es) in enumerate(eng_list):
            er = 0.98 * es
            # Aerodynamic Pylon strictly BELOW wing upper surface (z: -1.48 .. -0.35)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(side * ex, ey - 0.1 * es, ez + 0.62 * es))
            pyl = bpy.context.active_object
            pyl.scale = (0.34 * es, 2.4 * es, 0.82 * es)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            add_bevel(pyl, 0.05 * es, 2)
            pyl.data.materials.append(belly)

            # Subsurf nacelle cowling + polished silver intake lip
            nbm = bmesh.new()
            nrings = [
                (Vector((side * ex, ey - 1.95 * es, ez)), er * 0.66, er * 0.66),
                (Vector((side * ex, ey - 0.85 * es, ez)), er * 0.95, er * 0.95),
                (Vector((side * ex, ey + 0.55 * es, ez)), er * 1.02, er * 1.02),
                (Vector((side * ex, ey + 1.65 * es, ez)), er * 0.98, er * 0.98),
                (Vector((side * ex, ey + 1.92 * es, ez)), er * 0.95, er * 0.95),
                (Vector((side * ex, ey + 2.01 * es, ez)), er * 0.87, er * 0.87),
                (Vector((side * ex, ey + 1.91 * es, ez)), er * 0.80, er * 0.80),
                (Vector((side * ex, ey + 1.11 * es, ez)), er * 0.79, er * 0.79),
            ]
            build_lofted_tube(nbm, nrings, seg=48, cap_start=True, cap_end=False)
            for f in nbm.faces:
                f.material_index = 1 if f.calc_center_median().y > ey + 1.48 * es else 0
            nac = create_obj(f"nacelle_{side}_{e_idx}", nbm, [navy, silver], smooth=True)
            add_subsurf(nac, levels=1)

            # Dark intake core + 16 radial turbine blades + nose spinner cone
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=20,
                radius=er * 0.84,
                depth=0.45 * es,
                location=(side * ex, ey + 1.03 * es, ez),
            )
            core = bpy.context.active_object
            core.rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
            core.data.materials.append(dark_core)

            for b_i in range(16):
                ang = (b_i / 16.0) * math.tau
                bx = side * ex + math.cos(ang) * er * 0.44
                bz = ez + math.sin(ang) * er * 0.44
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(bx, ey + 1.35 * es, bz))
                bl = bpy.context.active_object
                bl.scale = (er * 0.64, 0.05 * es, 0.09 * es)
                bl.rotation_euler = Euler((math.radians(34), -ang, 0.0), "XYZ")
                bl.data.materials.append(trim)

            bpy.ops.mesh.primitive_cone_add(
                vertices=16,
                radius1=er * 0.28,
                radius2=0.02 * es,
                depth=0.58 * es,
                location=(side * ex, ey + 1.55 * es, ez),
            )
            spin = bpy.context.active_object
            spin.rotation_euler = Euler((math.radians(-90), 0, 0), "XYZ")
            spin.data.materials.append(trim)

    # Tall Swept Vertical Tail Fin (+Z upward via -90° roll around Y!)
    vtail = make_swept_surface(
        "vertical_tail",
        side=1,
        root_pos=Vector((0, 0, 0)),
        span=5.6,
        root_chord=4.6,
        tip_chord=1.8,
        sweep_y=2.8,
        dihedral_z=0.0,
        thickness=0.34,
        mat=navy,
        subsurf=1,
    )
    vtail.location = Vector((0.0, -11.4, 1.0))
    vtail.rotation_euler = Euler((0.0, math.radians(-90), 0.0), "XYZ")

    # High-visibility ID marks on both sides of the transport fleet.
    mark = bmesh.new()
    for side in (-1,1):
        for i in range(3):
            z=3.38+.54*i
            y=-12.59-.29*i
            x=.126*side
            face=mark.faces.new([mark.verts.new(v) for v in [
                (x,y+.33,z+.28),(x,y+.57,z-.09),(x,y-.49,z+.09),
                (x,y-.85,z+.47)]])
            face.normal_update()
            if face.normal.x*side<0:
                face.normal_flip()
            face.material_index = int(i==2)
    create_obj("fin insignia",mark,[stripe,gold],smooth=False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", export_yup=True)
    print(f"Exported Blender Airliner GLB: {out_path}")


def export_hangar(out_path: str):
    """Build detailed sci-fi Start Room / Hangar Bay (turntable, circular tunnel, console, VR goggles)."""
    clear_scene()
    # Linear PBR values calibrated for simplepbr gamma output -> deep moody dark steel hangar
    floor_m = make_mat("floor_m", (0.015, 0.020, 0.030, 1.0), metallic=0.68, roughness=0.32)
    wall_m = make_mat("wall_m", (0.020, 0.026, 0.038, 1.0), metallic=0.62, roughness=0.44)
    trim_m = make_mat("trim_m", (0.042, 0.055, 0.075, 1.0), metallic=0.78, roughness=0.28)
    desk_m = make_mat("desk_m", (0.018, 0.022, 0.032, 1.0), metallic=0.70, roughness=0.30)
    navy_m = make_mat("navy_m", (0.020, 0.052, 0.140, 1.0), metallic=0.30, roughness=0.45)
    screen_m = make_mat("screen_m", (0.01, 0.06, 0.12, 1.0), 0.1, 0.15, (0.04, 0.24, 0.42, 1.0), 1.4)
    cyan_em = make_mat("cyan_em", (0.18, 0.88, 1.0, 1.0), 0.0, 0.15, (0.18, 0.88, 1.0, 1.0), 4.2)
    amber_em = make_mat("amber_em", (0.98, 0.62, 0.16, 1.0), 0.0, 0.20, (0.98, 0.62, 0.16, 1.0), 3.2)
    white_em = make_mat("white_em", (0.88, 0.95, 1.0, 1.0), 0.0, 0.15, (0.88, 0.95, 1.0, 1.0), 3.0)

    def add_box(name, loc, scale, mat, rot_deg=(0, 0, 0), bevel=0.0):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        o = bpy.context.active_object
        o.name = name
        o.scale = scale
        o.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if bevel > 0.0:
            add_bevel(o, bevel, 2)
        o.data.materials.append(mat)
        return o

    # 1. Deck Floor, Walls & Ribbed Ceiling Trusses (open cleanly from y=10.5 tunnel onward!)
    add_box("floor", (0, 8.0, -0.12), (18.4, 24.0, 0.24), floor_m)
    add_box("ceiling", (0, 5.5, 6.45), (18.4, 15.0, 0.30), wall_m)
    for gx in range(-8, 9, 2):
        add_box(f"grid_x_{gx}", (gx, 8.0, 0.005), (0.04, 20.0, 0.01), trim_m)
    for gy in range(-2, 19, 2):
        add_box(f"grid_y_{gy}", (0.0, gy, 0.005), (16.0, 0.04, 0.01), trim_m)

    for side in (-1, 1):
        add_box(f"wall_{side}", (side * 8.8, 8.0, 3.2), (0.35, 24.0, 6.6), wall_m)
        for ry in range(0, 17, 4):
            add_box(f"rib_{side}_{ry}", (side * 8.45, ry, 3.2), (0.55, 0.50, 6.4), trim_m, bevel=0.05)
        add_box(f"amber_strip_{side}", (side * 8.30, 7.0, 0.05), (0.10, 16.0, 0.06), amber_em)

    for ly in (1.5, 4.5, 7.5):
        for lx in (-3.2, 3.2):
            add_box(f"ceil_lt_{lx}_{ly}", (lx, ly, 6.26), (2.2, 0.38, 0.08), white_em, bevel=0.02)

    # 2. Solid 3D Circular Illuminated Launch Tunnel Rings (y=10.5 .. 17.7, center=(0.8, y, 2.7))
    t_cx, t_cz = 0.8, 2.7
    for idx_r, ty in enumerate((10.5, 12.3, 14.1, 15.9, 17.7)):
        rad = 3.85 - idx_r * 0.07
        bpy.ops.mesh.primitive_torus_add(
            major_segments=44,
            minor_segments=12,
            major_radius=rad,
            minor_radius=0.18,
            location=(t_cx, ty, t_cz),
        )
        arch = bpy.context.active_object
        arch.name = f"tunnel_arch_{idx_r}"
        arch.rotation_euler = Euler((math.radians(90), 0, 0), "XYZ")
        arch.data.materials.append(trim_m)
        for p in arch.data.polygons:
            p.use_smooth = True

        # 8 glowing cyan arc light segments inside each circular arch!
        for k in range(8):
            ang = math.radians(k * 45.0 + 22.5)
            lx = t_cx + math.cos(ang) * (rad - 0.16)
            lz = t_cz + math.sin(ang) * (rad - 0.16)
            add_box(
                f"tunnel_led_{idx_r}_{k}",
                (lx, ty, lz),
                (0.10, 0.24, 0.95),
                cyan_em,
                rot_deg=(0, math.degrees(-ang), 0),
                bevel=0.02,
            )

    # 3. Catapult Launch Runway & Glowing Cyber Turntable Pedestal (center=(0.8, 6.2, top Z=1.21))
    add_box("catapult_runway", (0.8, 12.4, 0.92), (1.75, 12.8, 0.26), trim_m, rot_deg=(4.0, 0, 0), bevel=0.04)
    for sx in (-0.82, 0.82):
        add_box(f"runway_rail_{sx}", (0.8 + sx, 12.4, 1.07), (0.09, 12.8, 0.06), cyan_em, rot_deg=(4.0, 0, 0))

    # Multi-tier Turntable Dais matching exact bird perch height Z = 1.21
    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=1.65, depth=0.22, location=(0.8, 6.2, 0.96))
    t_base = bpy.context.active_object
    t_base.data.materials.append(desk_m)
    add_bevel(t_base, 0.04, 2)

    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=1.42, depth=0.14, location=(0.8, 6.2, 1.14))
    t_top = bpy.context.active_object
    t_top.data.materials.append(trim_m)
    add_bevel(t_top, 0.03, 2)

    bpy.ops.mesh.primitive_torus_add(
        major_segments=40, minor_segments=10, major_radius=1.45, minor_radius=0.035, location=(0.8, 6.2, 1.19)
    )
    t_glow = bpy.context.active_object
    t_glow.data.materials.append(cyan_em)

    # 4. Left Side Framed Drone Display Bays + Hologram Spec Board
    for idx_b, by in enumerate((4.6, 7.6, 10.6)):
        add_box(f"bay_podium_{idx_b}", (-6.8, by, 0.35), (1.9, 2.2, 0.70), desk_m, bevel=0.05)
        add_box(f"bay_glow_{idx_b}", (-6.8, by, 0.72), (1.6, 1.9, 0.04), cyan_em)
        add_box(f"bay_frame_{idx_b}", (-7.6, by, 2.1), (0.18, 2.2, 2.8), trim_m, bevel=0.03)
    add_box("holo_screen", (-6.2, 7.8, 4.1), (0.08, 3.4, 1.85), screen_m, rot_deg=(0, 0, -18), bevel=0.03)
    add_box("holo_border", (-6.18, 7.8, 4.1), (0.04, 3.48, 1.92), cyan_em, rot_deg=(0, 0, -18))

    # 5. Right Side Navy Banner
    add_box("right_banner", (6.8, 9.2, 3.7), (0.08, 2.2, 3.8), navy_m, rot_deg=(0, 0, 16))
    add_box("banner_trim", (6.74, 9.2, 3.7), (0.03, 1.9, 0.06), cyan_em, rot_deg=(0, 0, 16))

    # 6. Foreground Operator Station: Glowing Floor Pad, Chair (shifted slightly left), Desk, 3 Monitors & VR Goggles
    bpy.ops.mesh.primitive_torus_add(
        major_segments=36, minor_segments=10, major_radius=1.30, minor_radius=0.036, location=(-0.82, 2.15, 0.04)
    )
    bpy.context.active_object.data.materials.append(cyan_em)

    add_box("chair_pedestal", (-0.88, 2.05, 0.30), (0.42, 0.42, 0.52), trim_m, rot_deg=(0, 0, -14), bevel=0.03)
    add_box("chair_seat", (-0.88, 2.05, 0.60), (0.72, 0.66, 0.13), desk_m, rot_deg=(0, 0, -14), bevel=0.05)
    add_box("chair_back", (-0.94, 1.74, 1.12), (0.64, 0.15, 1.00), desk_m, rot_deg=(-8, 0, -14), bevel=0.05)
    add_box("chair_headrest", (-0.96, 1.68, 1.70), (0.36, 0.14, 0.22), trim_m, rot_deg=(0, 0, -14), bevel=0.04)
    for sx in (-0.38, 0.38):
        add_box(f"armrest_{sx}", (-0.88 + sx, 2.06, 0.82), (0.09, 0.48, 0.05), trim_m, rot_deg=(0, 0, -14), bevel=0.02)

    add_box("command_desk", (-0.1, 3.25, 0.80), (3.6, 1.02, 0.12), desk_m, bevel=0.04)
    for mx, mh in ((-1.36, 22), (-0.20, 0), (0.96, -22)):
        add_box(f"mon_bezel_{mx}", (mx, 3.58, 1.22), (1.04, 0.06, 0.62), trim_m, rot_deg=(0, 0, mh), bevel=0.02)
        add_box(f"mon_scr_{mx}", (mx, 3.55, 1.22), (0.96, 0.04, 0.54), screen_m, rot_deg=(0, 0, mh))

    # Detailed Sculpted VR Goggle Headset prominently visible on desk right-center
    vr_pos = Vector((0.68, 3.04, 0.98))
    add_box("vr_body", tuple(vr_pos + Vector((0, 0.07, 0))), (0.32, 0.16, 0.14), desk_m, rot_deg=(0, 0, -24), bevel=0.03)
    add_box("vr_visor", tuple(vr_pos + Vector((0.05, 0.14, 0))), (0.28, 0.04, 0.07), cyan_em, rot_deg=(0, 0, -24), bevel=0.01)
    add_box("vr_strap", tuple(vr_pos + Vector((-0.03, -0.02, 0.01))), (0.29, 0.22, 0.05), trim_m, rot_deg=(0, 0, -24), bevel=0.02)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=out_path, export_format="GLB", export_yup=True)
    print(f"Exported Blender Hangar GLB: {out_path}")


def main():
    export_airliner(False, os.path.join(OUT_DIR, "airliner_twin.glb"))
    export_airliner(True, os.path.join(OUT_DIR, "airliner_quad.glb"))
    if "--transports-only" not in sys.argv:
        export_hangar(os.path.join(OUT_DIR, "hangar.glb"))


if __name__ == "__main__":
    main()
