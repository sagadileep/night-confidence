"""The cabin for the driver's seat view: an own, invented interior, modelled and rendered in Blender (Cycles). Eye of the driver = (0,0,0), x right, y ahead, z up, metres.
usage: python cabin.py <out folder> <scale> <samples>"""
import bpy, sys, math, json, numpy as np
from mathutils import Vector, Matrix
OUT, SC, SPP = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); ONLY = sys.argv[4] if len(sys.argv) > 4 else 'body mirror wheel'
F, CWID, CHEI, YAW, PIT = 1024., 3000, 1500, 6., -7.
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; G = {'body': [], 'mirror': [], 'wheel': []}

def mat(name, col, rough=.6, metal=0., bump=0., scale=900., spec=.35, emit=None, st=1., coat=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; n = m.node_tree; b = n.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal; b.inputs['Specular IOR Level'].default_value = spec; b.inputs['Coat Weight'].default_value = coat
    if bump:
        v = n.nodes.new('ShaderNodeTexVoronoi'); v.inputs['Scale'].default_value = scale; c = n.nodes.new('ShaderNodeTexCoord'); n.links.new(c.outputs['Object'], v.inputs['Vector']); k = n.nodes.new('ShaderNodeBump'); k.inputs['Strength'].default_value = bump; k.inputs['Distance'].default_value = .0006; n.links.new(v.outputs['Distance'], k.inputs['Height']); n.links.new(k.outputs['Normal'], b.inputs['Normal'])
    if emit: b.inputs['Emission Color'].default_value = (*emit, 1); b.inputs['Emission Strength'].default_value = st
    return m
soft = mat('soft', (.030, .031, .034), .62, bump=.55, scale=700); cloth = mat('cloth', (.075, .073, .070), .95, bump=.35, scale=1500, spec=.1); trim = mat('trim', (.018, .018, .020), .5, bump=.2, scale=1200); gloss = mat('gloss', (.004, .004, .005), .08, spec=.5); alu = mat('alu', (.42, .43, .45), .28, 1.); leather = mat('leather', (.022, .021, .021), .46, bump=.6, scale=600); lens = mat('lens', (.002, .002, .004), .03, spec=.9, coat=1.); amb = mat('amb', (0, 0, 0), .5, emit=(1., .42, .13), st=1.6); thread = mat('thread', (.32, .24, .17), .8); led = mat('led', (0, 0, 0), .5, emit=(.12, .75, .62), st=5.); mir = mat('mir', (.88, .9, .92), .012, 1.)

def obj(name, V, Fc, m, g, sub=0, bev=0., smooth=True, sol=0.):
    e = bpy.data.meshes.new(name); e.from_pydata([tuple(map(float, v)) for v in V], [], Fc); e.update(); e.validate(); o = bpy.data.objects.new(name, e); S.collection.objects.link(o); o.data.materials.append(m)
    if smooth: [setattr(p, 'use_smooth', True) for p in e.polygons]
    if sol: q = o.modifiers.new('s', 'SOLIDIFY'); q.thickness = sol; q.offset = 0
    if bev: q = o.modifiers.new('b', 'BEVEL'); q.width = bev; q.segments = 4; q.limit_method = 'ANGLE'; q.angle_limit = .6; o.modifiers.new('w', 'WEIGHTED_NORMAL')
    if sub: q = o.modifiers.new('u', 'SUBSURF'); q.levels = q.render_levels = sub
    G[g].append(o); return o
def skin(name, rows, m, g, sub=2, sol=0.):
    """a smooth surface through rows of points"""
    a, b = len(rows), len(rows[0]); return obj(name, [p for r in rows for p in r], [(i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j) for i in range(a - 1) for j in range(b - 1)], m, g, sub, sol=sol)
def tube(name, P, r, m, g, closed=False, prof=(1., 1.)):
    c = bpy.data.curves.new(name, 'CURVE'); c.dimensions = '3D'; c.bevel_depth = r; c.bevel_resolution = 8; c.resolution_u = 6; s = c.splines.new('NURBS' if not closed else 'POLY'); s.points.add(len(P) - 1)
    for q, p in zip(s.points, P): q.co = (*p, 1)
    s.use_cyclic_u = closed
    if not closed: s.use_endpoint_u = True; s.order_u = 3
    s.use_smooth = True; o = bpy.data.objects.new(name, c); S.collection.objects.link(o); c.materials.append(m); G[g].append(o); return o
def box(name, c, sz, m, g, bev=.006, R=None):
    x, y, z = [q / 2 for q in sz]; V = [Vector((a, b, d)) for a in (-x, x) for b in (-y, y) for d in (-z, z)]; R = R or Matrix.Identity(3); V = [R @ v + Vector(c) for v in V]; return obj(name, V, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], m, g, 0, bev)
def plate(name, C, m, g, r=.01, t=.006):
    """rounded plate from four corners"""
    C = [Vector(c) for c in C]; n = (C[1] - C[0]).cross(C[3] - C[0]).normalized(); V = []
    for i, c in enumerate(C):
        a, b = (C[i - 1] - c).normalized(), (C[(i + 1) % 4] - c).normalized(); o = c + (a + b) * r
        for j in range(9): w = j / 8 * math.pi / 2; V.append(o - b * r * math.cos(w) - a * r * math.sin(w))
    k = len(V); return obj(name, [v - n * t / 2 for v in V] + [v + n * t / 2 for v in V], [tuple(range(k))[::-1], tuple(range(k, 2 * k))] + [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)], m, g, 0, .0012)

MID = .37; X = np.linspace(-.52, 1.26, 25); bow = lambda x: 1 - ((x - MID) / .95) ** 2 * .16              # the windscreen base is bowed
# dashboard: section from the glass to the driver, then down
hood = lambda x: .018 * math.exp(-((x) / .24) ** 4)
rows = []
for y, z in ((1.12, -.236), (1.0, -.222), (.86, -.214), (.74, -.212), (.655, -.217), (.625, -.230), (.622, -.250), (.640, -.275), (.655, -.33), (.63, -.40), (.60, -.60)):
    rows.append([(x, y * bow(x) if y > .8 else y - .10 * ((x - MID) / .95) ** 2 * (1 if y < .8 else 0), z + hood(x) * (1 if z > -.24 else .3)) for x in X])
skin('dash', rows, soft, 'body')
tube('stitch', [(x, .672 - .10 * ((x - MID) / .95) ** 2, -.2095 + hood(x)) for x in np.linspace(-.5, 1.24, 60)], .0011, thread, 'body')
tube('alu', [(x, .646 - .10 * ((x - MID) / .95) ** 2, -.322) for x in np.linspace(-.5, 1.24, 60)], .0042, alu, 'body'); tube('amb', [(x, .640 - .10 * ((x - MID) / .95) ** 2, -.334) for x in np.linspace(-.5, 1.24, 60)], .0017, amb, 'body')
for x0 in (.80, 1.0):                                       # air vents on the right
    for j in range(5): box('vent', (x0 + .08, .618 - .10 * ((x0 + .08 - MID) / .95) ** 2, -.268 - j * .0095), (.16, .02, .0028), gloss, 'body', .0008)
# defroster slot
for x in np.linspace(-.2, .95, 70): box('slot', (x, .985 * bow(x), -.2195), (.0095, .03, .003), trim, 'body', .0005)
# one long curved screen: instruments and middle
W = 28; T0, T1 = -.215, .60; Px = np.linspace(T0, T1, W); py = lambda x: .565 - .035 * ((x - .19) / .4) ** 2; zt, zb = -.198, -.318
skin('panel', [[(x, py(x) - (.012 if z < -.25 else -.008), z) for x in Px] for z in (zt, (zt + zb) / 2, zb)], gloss, 'body', 2, .007); tube('panel edge', [(x, py(x) + .010, zt + .001) for x in Px], .0022, alu, 'body')
quad = lambda a, b, z0, z1: [[float(x), float(py(x) - .013), float(z)] for x, z in ((a, z0), (b, z0), (b, z1), (a, z1))]
SCR = dict(speed=quad(-.17, .17, -.207, -.309), middle=quad(.225, .565, -.207, -.309))
# windscreen frame: header, pillars, roof
base = lambda t: Vector((-.47 + t * 1.68, 1.10 * bow(-.47 + t * 1.68), -.215)); top = lambda t: Vector((-.40 + t * 1.54, .50 - .07 * ((t - .5) * 2) ** 2, .150 - .022 * ((t - .5) * 2) ** 4))
tt = np.linspace(0, 1, 21); skin('roof', [[(top(t).x * k0 + MID * (1 - k0), top(t).y - dy, top(t).z + dz) for t in tt] for k0, dy, dz in ((1.01, -.03, -.006), (1., 0, -.012), (1., .02, -.016), (1., .05, -.008), (1.01, .14, .012), (1.02, .34, .035), (1.02, .9, .05))], cloth, 'body')
def pillar(sg):
    a, b = (base(0), top(0)) if sg < 0 else (base(1), top(1)); r = []
    for t in np.linspace(-.12, 1.1, 9):
        c = a.lerp(b, t); w = .052 + .012 * (1 - t); r.append([(c.x + sg * u * w, c.y - v, c.z + q * .5) for u, v, q in ((-.05, -.02, 0), (0., .0, 0), (.25, .012, 0), (.7, .018, 0), (1.0, .012, 0), (1.12, -.012, 0), (1.12, -.05, 0))])
    skin('pillar', r, cloth, 'body')
pillar(-1); pillar(1)
# left door: sill, frame, outside mirror
skin('door', [[(-.60 + dx, y, z) for y in np.linspace(-.6, 1.0, 9)] for dx, z in ((-.05, -.235), (-.02, -.222), (.03, -.226), (.05, -.25), (.055, -.6))], soft, 'body')
box('door frame', (-.585, .1, .115), (.05, 1.3, .05), cloth, 'body', .015); box('out mirror', (-.80, .60, -.17), (.22, .10, .14), gloss, 'body', .035)
tilt = Matrix.Rotation(math.radians(10), 3, 'Z'); plate('out glass', [tilt @ Vector(p) + Vector((-.80, .545, -.17)) for p in ((-.095, 0, .055), (.095, 0, .055), (.095, 0, -.055), (-.095, 0, -.055))], mir, 'body', .03, .003)
# visors, only their front edges
box('visor', (.02, .37, .150), (.42, .16, .016), cloth, 'body', .007, Matrix.Rotation(math.radians(9), 3, 'X'))
# ---- the two-sided mirror unit
M0 = Vector((.335, .56, .052)); to = (-M0).normalized(); back = (Vector((MID, -1.7, .0)) - M0).normalized(); n = (to + back).normalized(); xa = Vector((0, 0, 1)).cross(-n).normalized() * -1; xa = xa if xa.x > 0 else -xa; za = xa.cross(-n).normalized(); za = za if za.z > 0 else -za
P = lambda a, b, c=0.: M0 + xa * a + za * b + n * c
RM = Matrix((xa, -n, za)).transposed(); hw, hh = .118, .033
def shell(sc, d): return [P(sc * hw * math.copysign(abs(math.cos(w)) ** .45, math.cos(w)), sc * hh * math.copysign(abs(math.sin(w)) ** .62, math.sin(w)), d) for w in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
def loft(name, L, m, g, cap=True): k = len(L[0]); obj(name, [p for r in L for p in r], [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(len(L) - 1) for j in range(k)] + ([tuple(range(k))[::-1], tuple(range((len(L) - 1) * k, len(L) * k))] if cap else []), m, g)
loft('housing', [shell(1.045, .0015), shell(1.065, -.002), shell(1.06, -.012), shell(.96, -.030), shell(.62, -.042)], gloss, 'mirror'); loft('mirror glass', [shell(.985, .0018), shell(1., .0010)], mir, 'mirror')
loft('chin', [[P(a * .040 + 0, -.041 + b * .0115, c) for a, b in [(math.copysign(abs(math.cos(w)) ** .5, math.cos(w)), math.copysign(abs(math.sin(w)) ** .7, math.sin(w))) for w in np.linspace(0, 2 * math.pi, 40, endpoint=False)]] for c in (-.022, -.004, .002)], gloss, 'mirror')      # the alignment sensor sits in the chin, it looks at the driver
def disc(name, c, r, d, m, k=36): loft(name, [[c + xa * r * math.cos(w) + za * r * math.sin(w) + n * q for w in np.linspace(0, 2 * math.pi, k, endpoint=False)] for q in (0, d)], m, 'mirror')
disc('ring', P(0, -.0415, .002), .0082, .0008, led); disc('ring in', P(0, -.0415, .0024), .0068, .0010, gloss); disc('eye', P(0, -.0415, .0032), .0052, .0008, lens); [disc('ir', P(a, -.0415, .002), .0024, .0008, lens) for a in (-.026, .026)]
hub = M0 + Vector((.0, .055, .030)); loft('stalk', [[M0 + xa * .012 * math.cos(w) + za * .012 * math.sin(w) - n * .036 for w in np.linspace(0, 6.283, 20, endpoint=False)], [hub + Vector((.016 * math.cos(w), 0, .016 * math.sin(w))) for w in np.linspace(0, 6.283, 20, endpoint=False)]], trim, 'mirror')
g0 = Vector((.345, .66, .078)); up = (top(.5) - base(.5)).normalized(); fw = Vector((0, up.z, -up.y)).normalized()                # pod on the glass with the cameras that look ahead
rr = lambda s, d, q: [g0 + Vector((1, 0, 0)) * s * .066 * math.copysign(abs(math.cos(w)) ** .6, math.cos(w)) + up * s * .052 * math.copysign(abs(math.sin(w)) ** .6, math.sin(w)) + fw * d for w in np.linspace(0, 6.2832, 44, endpoint=False)]
loft('pod', [rr(1., .02, 0), rr(1., .0, 0), rr(.94, -.016, 0), rr(.72, -.030, 0)], trim, 'mirror')
# ---- steering wheel
A = math.radians(24); C = Vector((0, .455, -.375)); u, v = Vector((1, 0, 0)), Vector((0, math.sin(A), math.cos(A))); nn = Vector((0, -math.cos(A), math.sin(A))); R = .182; at = lambda a, b, c=0.: C + u * a + v * b + nn * c
tube('rim', [at(R * math.cos(w), R * .97 * math.sin(w)) for w in np.linspace(0, 2 * math.pi, 96, endpoint=False)], .0158, leather, 'wheel', True); tube('rim stitch', [at((R - .0155) * math.cos(w), (R * .97 - .0155) * math.sin(w), .003) for w in np.linspace(0, 2 * math.pi, 160, endpoint=False)], .0008, thread, 'wheel', True)
tube('mark', [at(R * math.cos(w), R * .97 * math.sin(w)) for w in np.linspace(math.pi / 2 - .045, math.pi / 2 + .045, 7)], .01605, amb if 0 else alu, 'wheel')
for sg in (-1, 1): skin('spoke', [[at(sg * a, b, c) for a, c in ((.05, .012), (.09, .006), (.135, .001), (.178, 0))] for b in (.026, .012, -.012, -.030)], trim, 'wheel', 2, .014); skin('keys', [[at(sg * a, b, .0145 - (a - .06) * .09) for a in (.078, .118)] for b in (.018, -.018)], gloss, 'wheel', 0, .006)
skin('spoke3', [[at(a, b, .004) for b in (-.03, -.09, -.176)] for a in (-.03, -.01, .01, .03)], alu, 'wheel', 2, .01)
loft('boss', [[at(k * .066 * math.copysign(abs(math.cos(w)) ** .6, math.cos(w)), k * .052 * math.copysign(abs(math.sin(w)) ** .6, math.sin(w)) - .004, c) for w in np.linspace(0, 6.2832, 44, endpoint=False)] for k, c in ((1., 0), (1., .016), (.9, .026), (.6, .031))], leather, 'wheel')
# ---- light: a dark night, a little of it comes in through the glass
def area(name, loc, look, sz, col, e, cam=False):
    l = bpy.data.lights.new(name, 'AREA'); l.shape = 'RECTANGLE'; l.size, l.size_y = sz; l.color = col; l.energy = e; o = bpy.data.objects.new(name, l); o.location = loc; o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False; o.visible_glossy = True; S.collection.objects.link(o); return o
area('road', (.5, 2.6, .25), (.2, .4, -.2), (3.2, .8), (.80, .86, 1.), 5.5); area('street', (-1.6, 1.2, 1.4), (.1, .5, -.2), (.5, .5), (1., .78, .52), 2.6); area('roof', (.37, -.35, .19), (.37, .5, -.4), (.5, .1), (1., .86, .7), .16).visible_glossy = False; area('panel', (.0, .54, -.25), (0, .2, -.32), (.3, .08), (.7, .82, 1.), .07); area('panel2', (.40, .53, -.25), (.40, .1, -.2), (.3, .08), (.7, .82, 1.), .06)
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.05, .06, .08, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .25
rear = mat('rear', (0, 0, 0), 1., emit=(.035, .042, .055), st=1.); lamp = mat('lamp', (0, 0, 0), 1., emit=(1., .9, .72), st=22.); G['no'] = []
obj('rear window', [(-.3, -1.9, -.12), (1.04, -1.9, -.12), (.92, -1.7, .16), (-.18, -1.7, .16)], [(0, 1, 2, 3)], rear, 'no', smooth=False)
for x, z in ((.30, -.40), (.92, -.40)): obj('lamp', [(x + .10 * math.cos(q), -14, z + .10 * math.sin(q)) for q in np.linspace(0, 6.28, 16, endpoint=False)], [tuple(range(16))], lamp, 'no', smooth=False)
[setattr(o, 'visible_camera', False) for o in G['no']]; G['no'][0].visible_glossy = False
# ---- camera and output
c = bpy.data.cameras.new('c'); o = bpy.data.objects.new('c', c); S.collection.objects.link(o); S.camera = o; c.sensor_fit = 'HORIZONTAL'; c.sensor_width = 36.; c.lens = F / CWID * 36.; c.clip_start = .01; o.rotation_mode = 'XYZ'; o.rotation_euler = (math.radians(90 + PIT), 0, math.radians(-YAW))
r = S.render; r.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = SPP; S.cycles.use_adaptive_sampling = True; S.cycles.adaptive_threshold = .02; S.cycles.use_denoising = True; S.cycles.max_bounces = 5; S.cycles.caustics_reflective = False; r.film_transparent = True; r.resolution_x, r.resolution_y = CWID, CHEI; r.resolution_percentage = int(100 * SC); r.threads_mode = 'AUTO'; S.view_settings.view_transform = 'AgX'; S.view_settings.exposure = .9; r.use_persistent_data = True
im = r.image_settings; im.file_format = 'PNG'; im.color_mode = 'RGBA'; im.color_depth = '16'
json.dump(dict(f=F, w=CWID, h=CHEI, yaw=YAW, pitch=PIT, screens=SCR), open(OUT + '/cabin.json', 'w'))
for g in ONLY.split():
    for h in ('body', 'mirror', 'wheel'): [setattr(q, 'visible_camera', h == g) for q in G[h]]
    r.filepath = f'{OUT}/{g}.png'; bpy.ops.render.render(write_still=True); print('RENDERED', g, flush=True)
# distances from the eye plane, by rays
dg = bpy.context.evaluated_depsgraph_get(); from mathutils.bvhtree import BVHTree; cm = o.matrix_world.to_3x3()
for g in ONLY.split():
    V, Q = [], []
    for q in G[g]:
        e = q.evaluated_get(dg); m = e.to_mesh(); b = len(V); V += [q.matrix_world @ p.co for p in m.vertices]; Q += [tuple(b + i for i in p.vertices) for p in m.polygons]; e.to_mesh_clear()
    B = BVHTree.FromPolygons(V, Q); ww, hh_ = CWID // 10, CHEI // 10; D = np.zeros((hh_, ww), np.float32)
    for j in range(hh_):
        for i in range(ww): q = Vector(((i + .5) * 10 - CWID / 2, CHEI / 2 - (j + .5) * 10, -F)) / F; h = B.ray_cast((0, 0, 0), cm @ q); D[j, i] = 0 if h[0] is None else h[3] / q.length
    np.save(f'{OUT}/{g}_z.npy', D)
print('done')
