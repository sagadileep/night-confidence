"""Virtual wiper test with handover between the sensors. Rules: RULES.md. usage: python test.py <data> <detections ten drives> <detections exam drives> <blade.json>"""
import sys, os, json, types, pickle; H1 = os.path.dirname(os.path.abspath(__file__)); BL = sys.argv[4]; NEW = sys.argv[3]; sys.argv = sys.argv[:3]
sys.path.insert(0, os.path.join(H1, '..', 'joined')); import joined as J; from joined import *; from memory import Memory; import blade
OLD = list(T); SNOW = blade.SNOW; ALLD = SNOW + OLD; J.WIDE = False; EVERY, SWEEP, FULL = blade.EVERY, blade.SWEEP, 3
rd = lambda f: {k: json.load(open(os.path.join(f, k + '.json'))) for k in ('old', 'rain', 'cam')}; do, dn = rd(DET), rd(NEW); dets = {k: {**do[k], **{a: b for a, b in dn[k].items() if a.rsplit('/', 1)[0] in SNOW}} for k in do}; bd = json.load(open(BL))
D = {n: Drive(n) for n in ALLD}; [d.full() for d in D.values()]; S2 = json.load(open(os.path.join(H, 'results', 'scores2.json')))['A thermal picture']; LIM, LIM0 = S2['JOINED']['threshold'], S2['joined without memory']['threshold']; USE = ('cam', 'radar', 'memory')
_rad = Drive.radar; RC = {}
def radar(s, k):
    if (s.name, k) not in RC: RC[(s.name, k)] = _rad(s, k)
    return RC[(s.name, k)]
Drive.radar = radar; IM = {}; real = cv2.imread; STEP = {}                                              # thermal picture -> how it is blocked


def imread(p, *a):
    im = real(p, *a); s = STEP.get(p)
    return im if s is None else np.full_like(im, int(im.mean())) if s == 'full' else blade.wiped(im, s, True)
J.cv2 = types.SimpleNamespace(**{k: getattr(cv2, k) for k in dir(cv2) if not k.startswith('__')}); J.cv2.imread = imread


def world(n, mode, start, apart):
    """candidates of one drive with a wiper. mode None, 'blade' or 'full'"""
    d = D[n]; x = {k: {} for k in dets}; STEP.clear(); block = set(); L = SWEEP if mode == 'blade' else FULL
    for k in range(d.n):
        key = f'{n}/{k}'; th, ca = (k - start) % EVERY, (k - start - (EVERY // 2 if apart else 0)) % EVERY
        for w, ph in (('old', th), ('rain', th), ('cam', ca)): x[w][key] = dets[w][key] if mode is None or ph >= L else bd[w][key] if mode == 'blade' else []
        if mode and th < L: STEP[os.path.join(ROOT, d.F[k]['sensor']['thermal_left_path'])] = th if mode == 'blade' else 'full'; block.add(k)
        if mode and ca < L: block.add(k)
    O = candidates(d, x); last = None
    for k, o in enumerate(O):                                              # the system knows when its wiper moves: contrast from the last free picture
        if k in block and last is not None:
            o['sd'] = last
            for c in o['C']: c['sd'] = last
        elif k not in block: last = o['sd']
    STEP.clear()
    for k, o in enumerate(O):                                              # every picture only once in memory
        th = (k - start) % EVERY
        if mode is None or th >= L: o['im'] = IM.setdefault((n, k), o['im'].astype(np.uint8))
        elif mode == 'full': o['im'] = np.broadcast_to(np.uint8(o['im'][0, 0]), o['im'].shape)
        else: o['im'] = o['im'].astype(np.uint8)
    for k, o in enumerate(O): o['th'], o['ca'] = ((k - start) % EVERY, (k - start - (EVERY // 2 if apart else 0)) % EVERY) if mode else (99, 99); o['L'], o['mode'] = L, mode
    return O, block


MT = {i: blade.mask((384, 480), i)[..., 0] for i in range(SWEEP)}
def asleep(d, o, c):
    """which eye is covered at the place of this candidate: '' none, 'C' normal camera, 'H' thermal, 'B' both"""
    if o['mode'] is None: return ''
    t, a = o['th'] < o['L'], o['ca'] < o['L']
    if o['mode'] == 'blade':
        u, v = (c['b'][0] + c['b'][2]) / 2, (c['b'][1] + c['b'][3]) / 2; q = lambda m, x, y: m[int(np.clip(y, 0, 383)), int(np.clip(x, 0, 479))] > .3; t = t and q(MT[o['th']], u, v)
        if a: X = d.lift(u, v, c['z']); p = d.Lc[:3, :3] @ X + d.Lc[:3, 3]; a = q(MT[o['ca']], (p[0] / p[2] * d.Kc[0, 0] + d.Kc[0, 2]) / 4, (p[1] / p[2] * d.Kc[1, 1] + d.Kc[1, 2]) * .32)
    return 'B' if t and a else 'H' if t else 'C' if a else ''
def eye(c, e):
    """what the open sensors say"""
    if e == '': return feat(c, USE)
    if e == 'C': return feat(c, ('radar', 'memory'))
    rad = [np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]; form = [np.log(c['z']), c['tall'], np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1))]
    return form + rad + ([lg(c.get('cam', 0)), c['incar'], c['vis']] if e == 'H' else [])
G = lambda c, e='': eye(c, e) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]
def sm(m, X): return m.decision_function(np.array([X]))[0]
def strength(d, md, O, hand):
    P = []
    for o in O:
        C = o['C']; E = [asleep(d, o, c) if hand else '' for c in C]; q = md[''][0].decision_function(np.array([feat(c, USE) for c in C])).tolist() if C else []
        P.append([sm(md[e][0], eye(c, e)) if e else v for c, e, v in zip(C, E, q)])
    return P
def second(d, md, o, C, hand):
    """final strength minus the alarm limit of the weights used, so 0 is always the limit"""
    if not C: return []
    q = md[''][1].decision_function(np.array([G(c) for c in C])).tolist(); E = [asleep(d, o, c) if hand else '' for c in C]
    return [sm(md[e][1], G(c, e)) - md[e][2] if e else v - LL for c, e, v in zip(C, E, q)]
LL = float(np.log(LIM / (1 - LIM)))
def learn(names):
    md = {}
    for e, W_ in (('', CL), ('C', CV['C']), ('H', CV['H'])):
        X, y = [], []
        for n in names:
            for O, bl in W_[n]:
                for k in (range(0, D[n].n, 3) if e == '' else sorted(bl)):
                    for c in O[k]['C']:
                        b = truth(D[n], k, c)
                        if b is not None: X.append(eye(c, e)); y.append(b)
        md[e] = [fit(X, y)] if len(set(y)) > 1 else [None]
    for e, W_ in (('', CL), ('C', CV['C']), ('H', CV['H'])):
        X, y = [], []; pics = 0
        for n in names:
            for O, bl in W_[n]:
                M = memory(D[n], O, strength(D[n], md, O, e != ''))
                for k in (range(0, D[n].n, 3) if e == '' else sorted(bl)):
                    pics += 1
                    for c in M[k]:
                        b = truth(D[n], k, c)
                        if b is not None: X.append(G(c, e)); y.append(b)
        md[e].append(fit(X, y)); q = md[e][1].decision_function(np.array(X)); f = np.sort(q[np.array(y) == 0])[::-1]; md[e].append(float(f[int(.1 * pics)]) if len(f) > .1 * pics else float(q.min()))
    return md


def pick(q, C):
    K = []
    for x in sorted([[float(v), 0, *c['b'], c.get('rz', 0.), float('ghost' in c)] for v, c in zip(q, C)], key=lambda x: -x[0]):
        if all(iou(x[2:6], a[2:6]) < .5 for a in K): K.append(x)
    return K


class Bridge(Memory):
    """the same memory, but while the own wiper moves an empty picture says nothing"""
    def step(s, k, finds, wiping, o):
        s.o = o
        if wiping and k:
            for m in s.TR: m['seen'] += s.d.t[k] - s.d.t[k - 1]
        vis = super().step(k, finds)
        for m in s.TR:                                                     # last picture in which the place was free or the person seen
            b = s.box(m); hid = b is not None and asleep(s.d, o, dict(b=b, z=s.d.Kt[1, 1] * PH / max(b[3] - b[1], 2))) != ''
            if m['k'] == k: m['last'] = k
            if not hid: m['free'] = k
            m['hid'] = hid
        for i, b, _ in vis:
            m = next((m for m in s.TR if m['id'] == i), None)
            if m: z = s.d.Kt[1, 1] * PH / max(b[3] - b[1], 2); m['z'] = float(s.d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z)[2]); m['r'] = (b[2] - b[0]) / max(b[3] - b[1], 1)
        return vis
    def box(s, m):
        X = s.local(m)
        if 'z' not in m or X[0] < 2: return None
        u, v, z = s.d.proj(np.append(X, m['z'])); h = s.d.Kt[1, 1] * PH / z / 2; return [u - h * m['r'], v - h, u + h * m['r'], v + h]
    def places(s, k):
        """boxes of people who were seen until the blade came to their place"""
        return [[0., 0, *s.box(m)] for m in s.TR if m['k'] != k and m['n'] >= 2 and m.get('hid') and m.get('last', -9) >= m.get('free', 0) - 1]


def known(d, k, B):
    """[known or not] for each labelled person, and boxes without a person"""
    a = d.F[k]['annos']; gt = []
    for nm, g, bt, ok in zip(a['name'], a['gt_boxes_livox'], a['gt_boxes_thermal'], a['thermal_seen']):
        if str(nm) not in ('Pedestrian', 'Bike') or bt[2] < 1: continue
        t = [bt[0], bt[1], bt[0] + bt[2], bt[1] + bt[3]]; gt.append([t, bool(ok and np.hypot(g[0], g[1]) <= 60 and t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385), 0])
    B = [b for b in B if 0 <= (b[2] + b[4]) / 2 <= 480]; used = set()
    for o, i, j in sorted(((iou(b[2:6], g[0]), i, j) for i, g in enumerate(gt) for j, b in enumerate(B)), reverse=True):
        if o >= .3 and not gt[i][2] and j not in used: gt[i][2] = 1; used.add(j)
    bad = [b for j, b in enumerate(B) if j not in used and all(iou(b[2:6], g[0]) <= .1 for g in gt) and not any(f'{d.name}/{k}' == q and iou(b[2:6], c) > .3 for q, c in IG)]; f = [b for j, b in enumerate(bad) if not any(iou(b[2:6], c[2:6]) > .3 for c in bad[:j])]
    return [g[2] for g in gt if g[1]], len(f)


def covered(n, e, start):
    """training only: one sensor (C, H) or both (B) completely covered"""
    global dets
    d = D[n]; keepd = dets; O, bl = world(n, 'full', start, e != 'B')
    if e == 'B': return O, bl
    # with the wipers apart, keep only the pictures in which the wanted sensor is covered
    want = {k for k in bl if ((k - start) % EVERY < FULL) == (e == 'H')}; return O, want


if __name__ == '__main__':
    CL = {n: [(world(n, None, 0, False)[0], set())] for n in ALLD}; print('ready', flush=True)
    CV = {e: {n: [covered(n, e, st) for st in (1, 6, 11, 16)] for n in OLD} for e in 'CH'}; print('covered ready', flush=True)
    m = learn(OLD); mod = {n: m for n in SNOW}; [mod.__setitem__(n, learn([o for o in OLD if o != n])) for n in OLD]; print('weights ready', {e: round(v[2], 2) for e, v in m.items()}, flush=True)
    def finds(n, O, hand):
        d = D[n]; M = memory(d, O, strength(d, mod[n], O, hand)); return [[x for x in pick(second(d, mod[n], O[k], M[k], hand), M[k]) if x[0] > 0] for k in range(d.n)]
    base = {n: finds(n, CL[n][0][0], False) for n in ALLD}; OUT = {}; keep = {}
    for mode in ('blade', 'full'):
        for nm, apart, hand in (('1 together', False, False), ('2 taking turns', True, False), ('3 handover', True, True)):
            A = {w: {'a': [], 'c': [], 'd': [], 'fa': 0, 'fc': 0, 'fd': 0, 'n': 0} for w in ('snow', 'rain', 'dry', 'thermal wiped', 'camera wiped', 'thermal wiped in rain')}; per = {}
            for start in (0, 10):
                for n in ALLD:
                    O, block = world(n, mode, start, apart); al = finds(n, O, hand); E = Bridge(D[n]); w = 'snow' if n in SNOW else 'rain' if rain.wet(n) else 'dry'
                    for k in range(D[n].n):
                        E.step(k, al[k], k in block, O[k]); pl = [q for q in E.places(k) if all(iou(q[2:6], x[2:6]) < .3 for x in al[k])] if k in block else []
                        if start == 0 and mode == 'blade' and hand: keep[f'{n}/{k}'] = dict(al=al[k], pl=pl, th=O[k]['th'], ca=O[k]['ca'])
                        if k not in block: continue
                        a, fa = known(D[n], k, base[n][k]); c, fc = known(D[n], k, al[k] + pl); q, fd = known(D[n], k, al[k]); tw = O[k]['th'] < O[k]['L']
                        for ww in [w] + (['thermal wiped' if tw else 'camera wiped'] if apart else []) + (['thermal wiped in rain'] if apart and tw and w == 'rain' else []): R = A[ww]; R['a'] += a; R['c'] += c; R['d'] += q; R['fa'] += fa; R['fc'] += fc; R['fd'] += fd; R['n'] += 1
                        z = per.setdefault(n, [0, 0, 0]); z[0] += len(a); z[1] += sum(a); z[2] += sum(c)
            o = {}
            for w, V in (('all', [A[w] for w in ('snow', 'rain', 'dry')]), *((w, [A[w]]) for w in A if A[w]['n'])):
                g = lambda q: round(100 * float(np.mean(sum((v[q] for v in V), []))), 1); N = sum(v['n'] for v in V); o[w] = dict(people=len(sum((v['a'] for v in V), [])), pictures=N, no_wiper=g('a'), alarms_only=g('d'), with_memory_places=g('c'), false_no_wiper=round(100 * sum(v['fa'] for v in V) / N, 1), false_alarms_only=round(100 * sum(v['fd'] for v in V) / N, 1), false_wiper=round(100 * sum(v['fc'] for v in V) / N, 1))
            M = np.array(list(per.values())); r = np.random.default_rng(1); e = [(lambda v: 100 * (v[2] - v[1]) / v[0])(M[r.integers(0, len(M), len(M))].sum(0)) for _ in range(5000)]; o['difference_range_90'] = [round(float(v), 1) for v in np.percentile(e, [5, 95])]; OUT[f'{mode} {nm}'] = o; print(mode, nm); [print('   ', w, v) for w, v in o.items()]; sys.stdout.flush()
    os.makedirs(os.path.join(H1, 'results'), exist_ok=True); json.dump(OUT, open(os.path.join(H1, 'results', 'wiper.json'), 'w'), indent=1); pickle.dump(dict(keep=keep, base=base), open(os.path.join(NEW, 'wiper.pkl'), 'wb'))
