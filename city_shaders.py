"""World-space road markings and building finishes for the urban map."""

from city import CROSSINGS, DETAIL_RADIUS, LAMP_STEP, MATERIAL, PERIOD, STOREY, STREETS


def _street_axis(name, roads):
    # The same centerlines drive the asphalt, kerbs, signals and lot limits.
    lines = [
        f"vec2 {name}(float p) {{",
        f"    float a = mod(p + {PERIOD / 2}, {float(PERIOD)}) - {PERIOD / 2};",
        f"    vec2 r = vec2({float(roads[0][0])}, {float(roads[0][1])});",
    ]
    for (prev, _), (center, width) in zip(roads, roads[1:]):
        lines.append(f"    if (a > {(prev + center) / 2}) r = vec2({float(center)}, {float(width)});")
    return "\n".join(lines) + "\n    return vec2(a-r.x, r.y);\n}\n"


STREET = (
    "#ifdef CITY\n"
    + _street_axis("street", STREETS)
    + _street_axis("crossing", CROSSINGS)
    + f"const float spacing = {float(LAMP_STEP)};\n"
    + """
float stripe(float x, float halfWidth, float aa) {
    return (1.-smoothstep(halfWidth-aa, halfWidth+aa, abs(x)))*min(1.,halfWidth/aa);
}
vec3 streetSurface(vec2 p, vec3 view, float d) {
    vec2 x=street(p.x), y=crossing(p.y);
    vec2 edge=vec2(abs(x.x)-x.y, abs(y.x)-y.y);
    bool vertical=edge.x<edge.y;
    vec2 road=vertical?x:y;
    float lane=abs(road.x);
    float width=road.y;
    float along=vertical?p.y:p.x;
    float curb=min(edge.x,edge.y);
    float junction=max(edge.x,edge.y);
    vec2 footprint=clamp(fwidth(p)*.48,vec2(.008),vec2(2.));
    float aa=vertical?footprint.x:footprint.y;
    float aaY=vertical?footprint.y:footprint.x;
    float grain=texture(detail,p/35.).g-.37;
    float grit=(hash(floor(p*33.))-.5)*(1.-smoothstep(.02,.11,aa+aaY));
    float patch=noise(p*.62)+noise(p*3.2)*.27;
    float block=noise(p*.087);
    vec3 concrete=vec3(.44,.443,.425)+.079*grain+.052*(block-.5)+grit*.08;
    vec2 tile=abs(fract(p/vec2(.8,1.35))-.5);
    concrete*=1.-.22*smoothstep(.475,.5,max(tile.x,tile.y))*(1.-smoothstep(.02,.36,aa));
    float tactile=stripe(curb-1.37,.155,aa);
    concrete=mix(concrete,vec3(.89,.64,.23),tactile*.71);
    float garden=smoothstep(.43,.56,block)*smoothstep(4.7,5.1,curb);
    vec3 lot=mix(concrete*(1.-.26*smoothstep(4.,4.2,curb)),vec3(.105,.215,.133)+.19*grain,garden);
    if(curb>aa) return lot;

    float lanes=floor(width/3.5);
    float span=(width-.64)/lanes;
    float across=mod(lane,span)-span*.5;
    float open=smoothstep(-1.,2.,junction);
    float wear=stripe(abs(across)-.84,.32,aa)*open;
    vec2 rippleUV=(vertical?p.xy:p.yx)*vec2(1.6,6.1);
    float ripple=noise(rippleUV)+.38*noise(rippleUV*3.55);
    float puddles=smoothstep(.26,1.14,patch*.46+.22*block+.41*ripple-.14*wear);
    float facing=1.-clamp(view.z/d,0.,1.);
    float gloss=(.22+.78*puddles)*(.14+.86*pow(facing,2.));
    vec3 asphalt=vec3(.195,.207,.225)+.042*grit+.072*grain+.04*(patch-.55)-wear*.022;
    float sky=1.-smoothstep(.29,.96,lane/width);
    asphalt+=wet*gloss*vec3(.37,.419,.47)*(.37+.63*sky);
    asphalt*=1.-.22*stripe(curb+.215,.18,aa)*open;

    // Left-hand traffic. Keep lane paint and stop bars out of the junction.
    float approach=vertical?road.x*y.x:-road.x*x.x;
    float white=stripe(curb+.64,.087,aa)*smoothstep(.2,.5,junction);
    float dash=stripe(mod(along+1.3,8.)-4.,1.74,aaY);
    float divider=stripe(lane-span,.082,aa)*step(2.,lanes);
    divider+=stripe(lane-2.*span,.082,aa)*step(3.,lanes);
    white=max(white,divider*dash*smoothstep(7.,7.4,junction));
    float stop=stripe(junction-6.8,.23,aaY)*step(0.,approach)*step(.6,lane)*step(curb,-.6);
    float zebra=stripe(junction-3.05,1.97,aaY)*stripe(mod(road.x+.46,.92)-.46,.245,aa);
    white=max(white,max(stop,zebra));
    float center=stripe(lane-(lanes>1.? .155:0.),.083,aa)*smoothstep(6.5,6.9,junction);
    float arrowBase=junction-16.;
    float shaft=stripe(across,.116,aa)*stripe(arrowBase-1.4,1.5,aaY);
    float arrow=stripe(across,.12+.33*clamp(arrowBase+1.76,0.,1.76),aa)*stripe(arrowBase+.88,.88,aaY);
    white=max(white,max(shaft,arrow)*step(0.,approach)*step(2.,lanes)*step(curb,-.65));
    float paint=.88-.32*patch+.14*grit;
    asphalt=mix(asphalt,vec3(.97,.71,.285),center*paint);
    asphalt=mix(asphalt,vec3(.92,.945,.94),white*paint);

    // Pool of light under each luminaire and a stretched, broken reflection
    // on the wet carriageway. Reject lamp positions inside intersections.
    float delta=mod(along+spacing*.5,spacing)-spacing*.5;
    vec2 other=vertical?crossing(along-delta):street(along-delta);
    if(abs(other.x)-other.y>=9. && d<420.) {
        vec2 offset=vec2(curb+1.32,delta);
        float pool=exp(-dot(offset,offset)*.034);
        vec2 eye=vertical?view.xy:view.yx;
        vec2 reflected=offset + vec2(sign(road.x)*eye.x,eye.y)*7.73/max(.5,view.z);
        reflected*=vec2(.84,.27);
        float shine=exp(-dot(reflected,reflected)*.21)*wet*(.05+.95*puddles);
        asphalt+=vec3(1.,.82,.565)*(.47*pool+1.27*shine)*(1.-smoothstep(210.,420.,d));
    }
    return mix(asphalt,lot,smoothstep(-aa,aa,curb));
}
#endif
"""
)

CITY_VERT = """#version 130
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform vec3 camera_world_position;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec2 p3d_MultiTexCoord0;
out vec3 side;
out vec3 pos;
out vec2 uv;
void main() {
    vec4 v=p3d_Vertex;
    float dist=length((p3d_ModelMatrix*v).xy-camera_world_position.xy);
    v.z-=175.*smoothstep(1290.,1650.,dist);
    pos=(p3d_ModelMatrix*v).xyz;
    side=p3d_Normal;
    uv=p3d_MultiTexCoord0;
    gl_Position=p3d_ModelViewProjectionMatrix*v;
}
"""

SHADOW = """#version 130
in vec3 pos;
in vec2 uv;
in vec3 side;
uniform vec3 camera_world_position;
void main(){
    vec2 edge=min(uv,side.xy-uv);
    float dist=distance(pos,camera_world_position);
    gl_FragColor=vec4(.006,.01,.015,.57*smoothstep(.0,5.0,min(edge.x,edge.y))*(1.-smoothstep(370.,1280.,dist)));
}
"""

FACADES = (
    "\n".join(f"const int {name} = {value};" for name, value in MATERIAL.items())
    + f"\nconst float storey = {STOREY};\n"
    + f"const float limit = {float(DETAIL_RADIUS)};\n"
    + """
in vec2 uv;
in vec3 side;
float strip(float x,float w,float aa){
    return (1.-smoothstep(w-aa,w+aa,abs(x)))*min(1.,w/aa);
}
void main(){
    vec3 eye=camera_world_position-pos;
    float d=length(eye);
    #ifdef CLOSE
        if (d > limit-85. && smoothstep(limit-85.,limit,d) > hash(floor(gl_FragCoord.xy))) discard;
    #endif
    vec3 ray=eye/d;
    int kind=int(abs(side.z));
    float tint=fract(abs(side.z));
    bool horizontal=dot(side.xy,side.xy)<.01;
    bool beneath=side.z<0.;
    vec2 unit=vec2(uv.x,uv.y/storey);
    vec2 aa=clamp(fwidth(unit)*.5,vec2(.001),vec2(.5));
    float near=1.-smoothstep(90.,370.,d);
    float face=dot(side.xy,vec2(-.64,.76));
    float brightness=horizontal?(beneath?.40:1.28):.86+.255*face;
    float ground=mix(.66,1.,smoothstep(0.,24.,pos.z));
    vec3 concrete=mix(vec3(.355,.348,.331),vec3(.823,.81,.775),tint);
    float spec=pow(1.-min(1.,abs(dot(side.xy,ray.xy))),3.);
    float stain=noise(pos.xy*1.5+pos.z*.09)-.5;
    vec3 c=concrete;
    vec3 glow=vec3(0.);
    if(kind==HOME || kind==SIDE || kind==OFFICE){
        bool home=kind==HOME;
        bool office=kind==OFFICE;
        vec2 bay=floor(unit);
        vec2 f=fract(unit)-.5;
        float seed=tint*57.+dot(side.xy,vec2(5.24,3.17));
        float room=hash(bay+seed);
        float inset=home?.41:(office?.444:.267);
        float halfHeight=home?.352:(office?.336:.241);
        float sx=abs(f.x);
        float sy=abs(f.y+(home?.041:-.046));
        float window=strip(sx,inset,aa.x)*strip(sy,halfHeight,aa.y);
        float trim=strip(sx,inset+.027,aa.x)*strip(sy,halfHeight+.032,aa.y);
        float rail=strip(f.x,.013,aa.x);
        if(home) rail=max(rail,strip(sx-.211,.009,aa.x));
        float sash=max(rail,strip(f.y-.22,.009,aa.y));
        float panel=max(strip(sx-.494,.006,aa.x),strip(sy-.423,.006,aa.y));
        c*=1.-.20*panel+.129*stain*near;
        if(home){
            c*=.69-.19*smoothstep(-.15,.49,f.y);
        } else if(office) {
            if(tint<.47) c*=vec3(.61,.69,.77);
            c+=.104*strip(f.y+.417,.054,aa.y);
        }
        float curtain=smoothstep(.25,.32,sx+room*.18);
        float lit=step(.78+.049*float(office),room);
        float skyline=hash(vec2(floor((dot(ray.xy,side.yx)+dot(pos.xy,side.yx)*.016)*8.),seed));
        float sky=smoothstep(-.05,.08,-ray.z+stain*.05-.29*skyline);
        vec3 glass=mix(vec3(.078,.126,.183),vec3(.341,.45,.546),.18+sky*.42+room*.24);
        glass+=spec*vec3(.152,.184,.202)+curtain*.049;
        glass+=near*sky*vec3(.081,.096,.118);
        glass*=.82+.18*strip(sy,.27,aa.y);
        float blind=1.-.135*strip(fract(uv.y*6.3)-.5,.119,aa.y*19.)*near;
        vec3 inside=mix(vec3(1.,.693,.353),vec3(.875,.938,1.),step(.67,hash(bay+seed*.23)));
        float spill=mix(.52,1.,hash(bay*5.+seed))*(1.-curtain*.29)*blind;
        spill*=.73+.27*smoothstep(-.34,.18,f.y);
        c=mix(c,vec3(.128,.159,.189),trim);
        c=mix(c,glass,window*(1.-sash*.72));
        glow=inside*spill*lit*window*(1.-sash*.94)*.62;
        if(home){
            // Low-detail equivalent of the floor edge beyond balcony range.
            float distant=smoothstep(limit-85.,limit,d);
            c=mix(c,concrete*1.2,distant*strip(f.y+.469,.032,aa.y));
        }
    } else if(kind==ROOF){
        float gravel=texture(detail,pos.xy/26.).g;
        vec2 join=abs(fract(pos.xy/3.8)-.5);
        c=vec3(.316,.349,.391)+.14*tint+.086*gravel+.065*stain;
        c-=.056*smoothstep(.476,.499,max(join.x,join.y))*near;
        c+=wet*.139*pow(1.-abs(ray.z),4.);
    } else if(kind==SLAB || kind==CURB){
        c=mix(concrete,vec3(.731,.747,.748),.48)+stain*.079;
        if(!horizontal) c*=.91+.17*strip(uv.y-.148,.028,aa.y*storey);
    } else if(kind==GUARD){
        float post=strip(fract(uv.x*.91)-.5,.022,aa.x);
        float line=strip(uv.y-.089,.044,aa.y*storey);
        c=mix(vec3(.178,.255,.307),vec3(.474,.561,.605),.24+spec*.62+.12*stain);
        if(tint>.68) c=mix(c,concrete,.63);
        c=mix(c,vec3(.13,.169,.215),max(post,line)*.85);
        c+=.139*strip(uv.y-.97,.033,aa.y*storey);
    } else if(kind==SERVICE){
        c=vec3(.446,.491,.545)+.18*tint;
        if(horizontal){
            float fan=length(uv-vec2(.95,.825));
            c*=.40+.60*smoothstep(.54,.61,fan);
            c+=.137*strip(fan-.34,.035,aa.x);
        } else {
            c*=.72+.28*strip(fract(uv.y*7.5)-.5,.19,aa.y*storey*7.5);
            c*=1.-.45*strip(fract(uv.x*.6)-.5,.038,aa.x);
        }
    } else if(kind==METAL || kind==LAMP || kind==SIGNAL){
        c=vec3(.166,.2,.238)+.138*spec;
        if(kind==LAMP && (beneath || (!horizontal && uv.y<.13))) glow=vec3(1.24,.974,.683);
        if(kind==SIGNAL && !horizontal){
            float light=tint>.5?.42:1.64;
            float lamp=length(uv-vec2(light,.32));
            glow=(tint>.5?vec3(.16,1.12,.81):vec3(1.15,.12,.06))*(1.-smoothstep(.132,.236,lamp));
        }
    } else if(kind==LOBBY){
        float frame=strip(fract(uv.x*.763)-.5,.043,aa.x);
        c=vec3(.156,.197,.227);
        glow=vec3(.9,.683,.408)*(.267+.26*smoothstep(.1,2.65,uv.y))*(1.-frame)*step(.26,uv.y);
    } else if(kind==HEDGE){
        c=vec3(.111,.232,.12)*(.96+noise(pos.xy*9.+uv.y)*.8+stain*.37);
    } else if(kind==CANOPY){
        float leaves=noise(uv*14.+tint)+.74*noise(uv*38.)+.37*noise(uv*92.);
        if(length(uv-.5)>.215+.174*leaves || leaves<.66) discard;
        c=mix(vec3(.054,.122,.102),vec3(.369,.494,.203),smoothstep(.75,1.81,leaves));
        c*=.76+.73*uv.y;
    }
    vec3 color=atmosphere(c*brightness*ground,d);
    float transmission=exp(-pow(d*.00178,1.55));
    gl_FragColor=vec4(color+linearLight(glow)*transmission,1.);
}
"""
)
