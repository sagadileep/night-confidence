"""Thermal, normal camera, radar and memory in one list of finds. Rules: RULES.md
usage: python joined.py <data folder> <folder with old.json rain.json cam.json>"""
import sys, os, json, numpy as np, cv2, collections
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'thermal_rain')); import rain
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ROOT, DET = sys.argv[1:3]; T = rain.CFG['test']; IG = json.load(open(os.path.join(H, '..', 'thermal_rain', 'unlabelled_people.json'))); WIDE = False; PH = 1.72; GROUND = -1.75
lg = lambda q: float(np.log(max(q, .01) / (1 - min(max(q, .01), .99))))
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class Drive:
    def __init__(s, name):
        s.name = name; p = rain.Safe(open(rain.get(f'{name}/label.pkl', ROOT), 'rb')).load(); C = p['meta']['calibration']; s.F = p['info']; s.n = len(s.F)
        s.Kt, s.Kc = C['Thermal_L']['intrinsic'], C['RGB_L']['intrinsic']; s.Lt, s.Lc, s.Rt = C['Livox']['Thermal_L'], C['Livox']['RGB_L'], C['Radar']['Thermal_L']; s.t = np.array([f['time_stamp'] for f in s.F]) / 1e9
        s.pose = [np.asarray(f['pose'], float) for f in s.F]
    def lift(s, u, v, z, cam='t'):                       # picture point and depth -> car coordinates
        K, L = (s.Kt, s.Lt) if cam == 't' else (s.Kc, s.Lc); q = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]); return L[:3, :3].T @ (q - L[:3, 3])
    def full(s):
        """thermal boxes also for people outside the thermal picture, from their labelled place"""
        for f in s.F:
            a = f['annos']; a['thermal_seen'] = np.array([b[2] >= 1 for b in a['gt_boxes_thermal']]); B = [list(map(float, b)) for b in a['gt_boxes_thermal']]
            for i, (g, c) in enumerate(zip(a['gt_boxes_livox'], a['gt_boxes_rgb'])):
                if a['thermal_seen'][i] or c[2] < 1: continue
                X = np.array(g[:3], float); u, v, z = s.proj(X)
                if z < 1: continue
                zc = (s.Lc[:3, :3] @ X + s.Lc[:3, 3])[2]; k = s.Kt[0, 0] / z * zc / s.Kc[0, 0]; w, h = float(c[2]) * k, float(g[5]) * s.Kt[1, 1] / z; B[i] = [u - w / 2, v - h / 2, w, h]
            a['gt_boxes_thermal'] = np.array(B).reshape(-1, 4)
    def inview(s, b):                                    # is the middle of a thermal box in the normal camera's picture
        z = s.Kt[1, 1] * PH / max(b[3] - b[1], 2); X = s.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z); q = s.Lc[:3, :3] @ X + s.Lc[:3, 3]; return 0 < q[0] / q[2] * s.Kc[0, 0] + s.Kc[0, 2] < 1920
    def proj(s, X):
        q = s.Lt[:3, :3] @ X + s.Lt[:3, 3]; return q[0] / q[2] * s.Kt[0, 0] + s.Kt[0, 2], q[1] / q[2] * s.Kt[1, 1] + s.Kt[1, 2], q[2]
    def cam2th(s, b):                                    # person box of the normal camera -> thermal picture
        z = s.Kc[1, 1] * PH / max(b[3] - b[1], 1); u, v, zt = s.proj(s.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z, 'c')); f = s.Kt[0, 0] / zt * z / s.Kc[0, 0]; w, h = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2; return [u - w, v - h, u + w, v + h]
    def height(s, b):                                    # how tall is it if it stands on the road
        a, c = s.lift((b[0] + b[2]) / 2, b[3], 1.), s.lift((b[0] + b[2]) / 2, b[3], 2.); d = c - a
        if d[2] > -.015: return None
        z = 1 + (GROUND - a[2]) / d[2]; return (b[3] - b[1]) * z / s.Kt[1, 1], z
    def radar(s, k):
        r = np.load(os.path.join(ROOT, s.F[k]['sensor']['radar_path'])); X = np.stack([r['x'], r['y'], r['z']], 1).astype(float); D = np.linalg.norm(X, axis=1); ok = D > 2; X, D, vd, pw = X[ok], D[ok], r['doppler'][ok].astype(float), r['power'][ok].astype(float)
        A = X[:, :2] / D[:, None]; best = None; g = np.random.default_rng(k)       # the car's own movement from the still echoes
        for _ in range(80):
            i = g.choice(len(A), 2, replace=False)
            try: v = np.linalg.solve(A[i], vd[i])
            except np.linalg.LinAlgError: continue
            m = abs(A @ v - vd) < .25
            if best is None or m.sum() > best.sum(): best = m
        v = np.linalg.lstsq(A[best], vd[best], rcond=None)[0]; q = X @ s.Rt[:3, :3].T + s.Rt[:3, 3]; z = np.maximum(q[:, 2], .1)
        return dict(u=q[:, 0] / z * s.Kt[0, 0] + s.Kt[0, 2], v=q[:, 1] / z * s.Kt[1, 1] + s.Kt[1, 2], z=q[:, 2], res=vd - A @ v, pw=np.log10(np.maximum(pw, 1) * (D / 20) ** 2), ego=float(np.hypot(*v)))


def candidates(d, dets):
    """per picture: boxes in the thermal picture with what every sensor says about them"""
    O = []
    for k in range(d.n):
        key = f'{d.name}/{k}'; im = cv2.imread(os.path.join(ROOT, d.F[k]['sensor']['thermal_left_path']), 0).astype(np.float32); sd = float(np.log(im[100:300].std() + 1)); R = d.radar(k)
        cam = [[q, d.cam2th(b)] for q, c, *b in dets['cam'][key] if c in (0, 1) and q >= .05]; car = [[q, b] for q, c, *b in dets['cam'][key] if c > 1 and q >= .3]
        S = [[q, 'old', b] for q, c, *b in dets['old'][key] if q >= .03] + [[q, 'rain', b] for q, c, *b in dets['rain'][key] if q >= .03] + [[q * .8, 'cam', b] for q, b in cam if WIDE or (b[2] > 2 and b[0] < 478)]
        S.sort(key=lambda x: -x[0]); C = []
        for q, src, b in S:
            m = next((c for c in C if iou(b, c['b']) > (.3 if src == 'cam' else .5)), None)
            if m: m[src] = max(m.get(src, 0), q / (.8 if src == 'cam' else 1))
            else: C.append({'b': [float(v) for v in b], src: q / (.8 if src == 'cam' else 1)})
        for c in C: sensors(d, c, R, im, sd, car)
        O.append(dict(C=C, R=R, im=im, sd=sd, car=car))
    return O


def sensors(d, c, R, im, sd, car):
    b = c['b']; w, h = b[2] - b[0], max(b[3] - b[1], 2); z = d.Kt[1, 1] * PH / h; e = .012 * d.Kt[0, 0]
    m = (R['u'] > b[0] - e) & (R['u'] < b[2] + e) & (R['v'] > b[1] - .3 * h - e) & (R['v'] < b[3] + .2 * h + e) & (R['z'] > z * .7) & (R['z'] < z * 1.35)
    c['z'] = z; c['nr'] = int(m.sum()); c['nm'] = int((abs(R['res'][m]) > .4).sum()); c['pw'] = float(R['pw'][m].max()) if m.any() else 2.; c['ego'] = R['ego']
    c['rz'] = float(np.median(R['z'][m])) if m.any() else 0.
    g = d.height(b); c['tall'] = float(np.clip(abs(np.log(g[0] / PH)), 0, 1.5)) if g and g[1] < 60 else .5
    x0, y0, x1, y1 = [int(round(v)) for v in b]; p = lambda a: float(a.mean()) if a.size else 0.
    i = im[max(y0, 0):y1, max(x0, 0):x1]; o = im[max(y0, 0):y1, max(int(x0 - w), 0):int(x1 + w)]; c['heat'] = float(np.clip((p(i) - p(o)) / 20, -2, 3))
    u, v, zt = d.proj(d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z)); X = d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z); q = d.Lc[:3, :3] @ X + d.Lc[:3, 3]; U, V = q[0] / q[2] * d.Kc[0, 0] + d.Kc[0, 2], q[1] / q[2] * d.Kc[1, 1] + d.Kc[1, 2]
    c['incar'] = max([k for k, B in car if B[0] < U < B[2] and B[1] < V < B[3]], default=0.); c['sd'] = sd; c['vis'] = float(20 < U < 1900)


def feat(c, use):
    f = []; a, b = lg(c.get('old', 0)), lg(c.get('rain', 0))
    f += [a, b, max(a, b), c['sd'], a * (c['sd'] - 3), b * (c['sd'] - 3), np.log(c['z']), c['tall'], c['heat'], np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1))]
    if 'cam' in use: f += [lg(c.get('cam', 0)), c['incar'], c['vis']]
    if 'radar' in use: f += [np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]
    if WIDE: o = float((c['b'][0] + c['b'][2]) / 2 < 0 or (c['b'][0] + c['b'][2]) / 2 > 480); f += [o, o * lg(c.get('cam', 0)) if 'cam' in use else 0.]
    return f


def truth(d, k, c):
    a = d.F[k]['annos']; v = max([iou(c['b'], [b[0], b[1], b[0] + b[2], b[1] + b[3]]) for n, b in zip(a['name'], a['gt_boxes_thermal']) if str(n) in ('Pedestrian', 'Bike')], default=0)
    if v >= .3: return 1
    if v > .1 or any(K == f'{d.name}/{k}' and iou(c['b'], b) > .3 for K, b in IG): return None
    return 0


def fit(X, y): return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(np.array(X), np.array(y))


def memory(d, O, P, keep=True):
    """past pictures only. A track is a place on the road with evidence that fades; it proposes a box when the detectors are silent"""
    TR = []; out = []
    for k in range(d.n):
        W = d.pose[k]; Wi = np.linalg.inv(W); dt = d.t[k] - d.t[k - 1] if k else .1
        for t in TR:
            t['X'] = t['X'] + t['V'] * dt; X = (Wi @ np.append(t['X'], 1))[:3]; t['b'] = None
            if X[0] > 2:
                u, v, z = d.proj(X); h = d.Kt[1, 1] * PH / z / 2; w = h * t['r']; t['b'] = [u - w, v - h, u + w, v + h]
        C = [dict(c) for c in O[k]['C']]; pr = P[k]
        for c, p in zip(C, pr): c['p'] = p; c['mem'] = -4.; c['age'] = 0
        used = set(); Q = sorted(((iou(t['b'], c['b']), i, j) for i, t in enumerate(TR) if t['b'] for j, c in enumerate(C)), reverse=True); hit = set()
        for v, i, j in Q:
            if v < .15: break
            t = TR[i]
            if t['E'] > C[j]['mem']: C[j]['mem'] = t['E']; C[j]['age'] = t['n']
            if i in hit or j in used: continue
            hit.add(i); used.add(j); c = C[j]; X = (W @ np.append(d.lift((c['b'][0] + c['b'][2]) / 2, (c['b'][1] + c['b'][3]) / 2, c['z']), 1))[:3]; e = X - t['X']; t['X'] = t['X'] + .45 * e; t['V'] = np.clip(t['V'] + .08 * e / max(dt, .05), -3, 3) * .97; t['r'] = .7 * t['r'] + .3 * (c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1); t['next'] = .8 * t['E'] + .35 * c['p']; t['n'] += 1; t['miss'] = 0
        for i, t in enumerate(TR):
            if i in hit: continue
            t['miss'] += 1; t['next'] = .8 * t['E'] - .5
            if keep and t['b'] and t['E'] > 0 and t['miss'] <= 8 and (d.inview(t['b']) if WIDE else t['b'][2] > 0 and t['b'][0] < 480):
                c = dict(b=t['b']); sensors(d, c, O[k]['R'], O[k]['im'], O[k]['sd'], O[k]['car']); c['p'] = None; c['mem'] = t['E']; c['age'] = t['n']; c['ghost'] = t['miss']; C.append(c)
        for t in TR: t['E'] = float(np.clip(t['next'], -4, 6))
        for j, c in enumerate(C):
            if j not in used and c.get('p') is not None and c['p'] > -3: TR.append(dict(X=(W @ np.append(d.lift((c['b'][0] + c['b'][2]) / 2, (c['b'][1] + c['b'][3]) / 2, c['z']), 1))[:3], V=np.zeros(3), E=.35 * c['p'], n=1, miss=0, r=(c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1), next=0, b=None))
        TR = [t for t in TR if t['E'] > -3.5 and t['miss'] <= 15]; out.append(C)
    return out


def run(D, O, use, every=3):
    """every drive judged by weights learned on the other nine"""
    F = {n: [[feat(c, use) for c in o['C']] for o in O[n]] for n in T}; Y = {n: [[truth(D[n], k, c) for c in O[n][k]['C']] if k % 3 == 0 else None for k in range(D[n].n)] for n in T}; R = {}
    for s in T:
        X, y = [], []
        for n in T:
            if n == s: continue
            for f, g in zip(F[n], Y[n]):
                if g: X += [a for a, b in zip(f, g) if b is not None]; y += [b for b in g if b is not None]
        m1 = fit(X, y); P = {n: [m1.decision_function(np.array(f)).tolist() if f else [] for f in F[n]] for n in (T if 'memory' in use else [s])}
        if 'memory' in use:
            G = lambda c: feat(c, use) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]
            X, y = [], []; M = {n: memory(D[n], O[n], P[n]) for n in T}
            for n in T:
                if n == s: continue
                for k in range(0, D[n].n, 3):
                    for c in M[n][k]:
                        b = truth(D[n], k, c)
                        if b is not None: X.append(G(c)); y.append(b)
            m2 = fit(X, y)
        for k in range(0, D[s].n, every):
            C = M[s][k] if 'memory' in use else O[s][k]['C']; q = (m2.decision_function(np.array([G(c) for c in C])) if 'memory' in use else np.array(P[s][k])) if C else []
            Z = sorted([[float(1 / (1 + np.exp(-v))), 0, *c['b'], *([c.get('rz', 0.), float('ghost' in c)] if every == 1 else [])] for v, c in zip(q, C)], key=lambda x: -x[0]); K = []
            for x in Z:
                if all(iou(x[2:6], a[2:6]) < .5 for a in K): K.append(x)
            R[f'{s}/{k}'] = K
    return R


def clean(R): return {k: [x for x in d if not any(k == c and iou(x[2:], b) > .3 for c, b in IG)] for k, d in R.items()}


def score(R, D, seen):
    """rain.score, but people the thermal camera cannot have in its picture are either left out (seen) or placed where they are"""
    G, FA = [], []
    for key, X in R.items():
        s, k = key.rsplit('/', 1); a = D[s].F[int(k)]['annos']; gt = []
        for n, g, br, bt, ok in zip(a['name'], a['gt_boxes_livox'], a['gt_boxes_rgb'], a['gt_boxes_thermal'], a['thermal_seen']):
            if str(n) not in ('Pedestrian', 'Bike') or (bt[2] < 1): continue
            c, t = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in (br, bt)]; r = float(np.hypot(g[0], g[1])); inn = t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385
            gt.append([t, r, r <= 60 and br[2] >= 1 and c[0] >= -2 and c[2] <= 1922 and c[1] >= -2 and c[3] <= 1202 and ((ok and inn) if seen else (inn or not ok)), 0.])
        X = sorted(X, key=lambda x: -x[0])
        if seen: X = [x for x in X if 0 <= (x[2] + x[4]) / 2 <= 480]
        used, ug = set(), set()
        for o, c, i, j in sorted(((iou(x[2:], g[0]), x[0], i, j) for i, g in enumerate(gt) for j, x in enumerate(X)), key=lambda t: -t[1]):
            if o >= .3 and i not in ug and j not in used: ug.add(i); used.add(j); gt[i][3] = c
        for j, x in enumerate(X):
            if j in used or any(iou(x[2:], g[0]) > .1 for g in gt) or any(iou(x[2:], X[m][2:]) > .3 for m in range(j)): continue
            FA.append(x[0])
        G += [(s, g[1], g[3]) for g in gt if g[2]]
    N = len(R); FA.sort(reverse=True); th = max(.03, FA[int(.1 * N)] if len(FA) > .1 * N else .03); o = dict(pictures=N, threshold=th)
    for nm, f in (('rain', lambda g: rain.wet(g[0])), ('dry', lambda g: not rain.wet(g[0])), ('all', lambda g: True), ('0-15 m', lambda g: g[1] < 15), ('15-30 m', lambda g: 15 <= g[1] < 30), ('30-60 m', lambda g: g[1] >= 30)):
        q = [g[2] > th for g in G if f(g)]; o[nm] = [round(float(np.mean(q)), 3), len(q)]
    o['drives'] = {s: [int(sum(g[2] > th for g in G if g[0] == s)), sum(g[0] == s for g in G)] for s in T}; return o


def together(P, D):
    """the pair used until now: strength = how rare a false alarm of this strength is on the other drives"""
    M = {}
    for s in T:
        fa = []
        for R in P:
            o, n = [], 0
            for k, X in R.items():
                q, f = k.rsplit('/', 1)
                if q == s: continue
                n += 1; a = D[q].F[int(f)]['annos']; g = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for c, b in zip(a['name'], a['gt_boxes_thermal']) if str(c) in ('Pedestrian', 'Bike')]; o += [x[0] for x in X if all(iou(x[2:], v) < .1 for v in g)]
            fa.append((np.sort(o)[::-1], n))
        for k in P[0]:
            if k.rsplit('/', 1)[0] != s: continue
            X = [[float(1 / (1 + 10 * (np.searchsorted(-v, -x[0], 'right') + .5) / n)), *x[1:]] for R, (v, n) in zip(P, fa) for x in R[k]]; X.sort(key=lambda x: -x[0]); K = []
            for x in X:
                if all(iou(x[2:], y[2:]) < .5 for y in K): K.append(x)
            M[k] = K
    return M


if __name__ == '__main__':
    dets = {k: json.load(open(os.path.join(DET, k + '.json'))) for k in ('old', 'rain', 'cam')}; D = {n: Drive(n) for n in T}; OUT = {}; os.makedirs(os.path.join(H, 'results'), exist_ok=True)
    for n in T: D[n].full()
    third = lambda R: {k: v for k, v in R.items() if int(k.rsplit('/', 1)[1]) % 3 == 0}; TR = os.path.join(H, '..', 'thermal_rain')
    old = {k: [[q, c, *[v / 2 for v in b]] for q, c, *b in d['t']] for k, d in json.load(open(os.path.join(TR, '..', 'v9', 'night_count', 'det.json'))).items() if '04_01_15_38' not in k}; B = json.load(open(os.path.join(TR, 'results', 'rain1', 'test_B.json')))
    for WIDE in (False, True):
        tn = 'B whole view' if WIDE else 'A thermal picture'; O = {n: candidates(D[n], dets) for n in T}; ALL = {'old thermal': clean(old), 'rain thermal': clean(B)}; ALL['pair (used until now)'] = together([clean(old), clean(B)], D)
        ALL['normal camera'] = {f'{n}/{k}': [[c['cam'], 0, *c['b']] for c in O[n][k]['C'] if 'cam' in c] for n in T for k in range(0, D[n].n, 3)}
        for nm, use in (('thermal pair, learned', ()), ('+ camera', ('cam',)), ('+ radar', ('radar',)), ('+ memory', ('memory',)), ('JOINED', ('cam', 'radar', 'memory')), ('joined without camera', ('radar', 'memory')), ('joined without radar', ('cam', 'memory')), ('joined without memory', ('cam', 'radar'))): ALL[nm] = run(D, O, use)
        print(tn); OUT[tn] = {}
        for nm, R in ALL.items(): OUT[tn][nm] = v = score(clean(R), D, not WIDE); print('  ' + nm.ljust(24), {a: v[a][0] for a in ('rain', 'dry', 'all', '0-15 m', '15-30 m', '30-60 m')}, v['all'][1], round(v['threshold'], 3), flush=True)
        json.dump(ALL['JOINED'], open(os.path.join(H, 'results', 'joined_wide.json' if WIDE else 'joined_thermal_picture.json'), 'w')); json.dump(ALL['pair (used until now)'], open('/tmp/pair.json', 'w'))
    json.dump(OUT, open(os.path.join(H, 'results', 'scores2.json'), 'w'), indent=1)
