"""System 2: everything that has proven itself in one system. Rules: RULES.md
One camera find belongs to at most one thermal find, light at the place, corrected distance, steadier memory. Past pictures only."""
import sys, os, json, pickle, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'joined'))
import joined as J; from joined import Drive, iou, lg, truth, PH, ROOT, T
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
TH, CM = ('old', 'rain', 'zold', 'zrain'), ('cam', 'zcam')      # z: seen through the magnifying glass (zoom.py)
BLUR = 4.                                                # people look about 4 pixels too tall in the heat picture (measured on nine drives)
def depth(d, b): return d.Kt[1, 1] * PH / max(b[3] - b[1] - BLUR, 2)


def candidates(d, dets):
    O = []
    for k in range(d.n):
        key = f'{d.name}/{k}'; im = cv2.imread(os.path.join(ROOT, d.F[k]['sensor']['thermal_left_path']), 0).astype(np.float32); sd = float(np.log(im[100:300].std() + 1)); R = d.radar(k); rgb = cv2.imread(os.path.join(ROOT, d.F[k]['sensor']['rgb_left_path']), cv2.IMREAD_REDUCED_GRAYSCALE_4).astype(np.float32)
        car = [[q, b] for q, c, *b in dets['cam'][key] if c > 1 and q >= .3]; H = []
        for q, n, b in sorted([(q, n, b) for n in TH if n in dets for q, c, *b in dets[n][key] if q >= .03], reverse=True):
            m = max((c for c in H if n not in c and iou(b, c['b']) > .45), key=lambda c: iou(b, c['b']), default=None)      # one find of each detector per person: two people side by side stay two
            if m: m[n] = q; m['B'][n] = b
            else: H.append({'b': [float(v) for v in b], n: q, 'B': {n: b}})
        K = []
        for q, n, b in sorted([(q, n, b) for n in CM if n in dets for q, c, *b in dets[n][key] if c in (0, 1) and q >= .05], reverse=True):
            m = max((c for c in K if n not in c and iou(b, c['c']) > .45), key=lambda c: iou(b, c['c']), default=None)
            if m: m[n] = q
            else: K.append({'c': b, 'm': d.cam2th(b), n: q})
        K = [c for c in K if c['m'][2] > 2 and c['m'][0] < 478]
        pr = sorted(((iou(h['b'], c['m']), i, j) for i, h in enumerate(H) for j, c in enumerate(K) if iou(h['b'], c['m']) > .25), reverse=True); u, w = set(), set(); C = []
        for o, i, j in pr:
            if i in u or j in w: continue
            u.add(i); w.add(j); C.append({**K[j], **H[i], 'both': 1.})
        C += [{**c, 'b': c['m'], 'both': 0.} for j, c in enumerate(K) if j not in w] + [{**h, 'both': 0.} for i, h in enumerate(H) if i not in u]; S = dict(R=R, im=im, sd=sd, car=car, rgb=rgb)
        for c in C: sensors(d, c, S)
        for c in C: c['beside'] = max([iou(c['b'], x['b']) for x in C if x is not c], default=0.)
        O.append(dict(C=C, S={**S, 'im': im.astype(np.uint8), 'rgb': rgb.astype(np.uint8)}))
    return O


def sensors(d, c, S):
    R, im, rgb = S['R'], S['im'].astype(np.float32) if S['im'].dtype == np.uint8 else S['im'], S['rgb']; b = c['b']; w, h = b[2] - b[0], max(b[3] - b[1], 2); z = depth(d, b); e = .012 * d.Kt[0, 0]; p = lambda a: float(a.mean()) if a.size else 0.; s = lambda a: float(a.std()) if a.size else 0.
    m = (R['u'] > b[0] - e) & (R['u'] < b[2] + e) & (R['v'] > b[1] - .3 * h - e) & (R['v'] < b[3] + .2 * h + e) & (R['z'] > z * .7) & (R['z'] < z * 1.35); c['z'] = z; c['nr'] = int(m.sum()); mv = m & (abs(R['res']) > .4); c['nm'] = int(mv.sum()); c['pw'] = float(R['pw'][m].max()) if m.any() else 2.; c['rz'] = float(np.median(R['z'][mv if mv.any() else m])) if m.any() else 0.; c['ego'] = R['ego']
    g = d.height([b[0], b[1] + BLUR / 2, b[2], b[3] - BLUR / 2]); c['tall'] = float(np.clip(abs(np.log(max(g[0], .01) / PH)), 0, 1.5)) if g and 0 < g[1] < 60 else .5; x0, y0, x1, y1 = [int(round(v)) for v in b]
    c['heat'] = float(np.clip((p(im[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]) - p(im[max(y0, 0):max(y1, 0), max(int(x0 - w), 0):max(int(x1 + w), 0)])) / 20, -2, 3)); X = d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z); q = d.Lc[:3, :3] @ X + d.Lc[:3, 3]; U, V = q[0] / q[2] * d.Kc[0, 0] + d.Kc[0, 2], q[1] / q[2] * d.Kc[1, 1] + d.Kc[1, 2]; f = d.Kc[0, 0] / d.Kt[0, 0] * z / max(q[2], 1) / 2
    B = c.get('c') or [U - w * f, V - h * f, U + w * f, V + h * f]; U, V = (B[0] + B[2]) / 2, (B[1] + B[3]) / 2; c['incar'] = max([k for k, r in S['car'] if r[0] < U < r[2] and r[1] < V < r[3]], default=0.); c['sd'] = S['sd']; c['vis'] = float(20 < U < 1900)
    a0, b0, a1, b1 = [v / 4 for v in B]; a = rgb[max(int(b0 - (b1 - b0) * .3), 0):max(int(b1 + (b1 - b0) * .2), 0) + 1, max(int(a0 - (a1 - a0)), 0):max(int(a1 + (a1 - a0)), 0) + 1]; c['light'] = float(np.log(p(a) + 3)); c['rough'] = float(np.log(s(a) + 1)); c['edge'] = float(b[0] < 4 or b[2] > 476)


ZOOM = True
def feat(c, light=True):
    a, b, k = lg(c.get('old', 0)), lg(c.get('rain', 0)), lg(c.get('cam', 0)); zz = [lg(c.get(n, 0)) for n in ('zold', 'zrain', 'zcam')]; m = max(a, b, *zz[:2]); t = float(any(n in c for n in TH)); z = np.log(c['z']) - 3.2; d = 3.5 - c['light']
    return [a, b, m, t, c['sd'], a * (c['sd'] - 3), b * (c['sd'] - 3), z, m * z, c['tall'], c['heat'], np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1)), c['edge'], k, float('cam' in c or 'zcam' in c), c['incar'], c['vis'], c['both'], k * z, c.get('beside', 0.) * (1 - c['both']), np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)] + ([d, c['rough'], d * k, d * m] if light else []) + ([*zz, max(zz[:2]) * z, sum(n in c for n in TH + CM)] if ZOOM else [])


def own(a, b):
    """two finds are two people if one and the same detector saw both, side by side"""
    if any(n in a.get('B', {}) and n in b.get('B', {}) and iou(a['B'][n], b['B'][n]) < .7 for n in TH): return iou(a['b'], b['b']) < .75
    return 'c' in a and 'c' in b and iou(a['c'], b['c']) < .6 and iou(a['b'], b['b']) < .75
def line(X, y, w=None): return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=4000)).fit(np.array(X), np.array(y), logisticregression__sample_weight=w)


def memory(d, O, P):
    """past pictures only. A track is a place on the road, fitted to what was seen: sharp across the line of sight, along it from size, radar and the car's own movement"""
    TR, out = [], []
    for k in range(d.n):
        W = d.pose[k]; Wi = np.linalg.inv(W); car = W[:2, 3]; dt = d.t[k] - d.t[k - 1] if k else .1
        for t in TR:
            t['b'] = None; X = t['X'] + t['V'] * min(d.t[k] - t['t'], 1.); L = (Wi @ np.array([*X, t['h'], 1]))[:3]
            if L[0] > 2:
                u, v, z = d.proj(L)
                if z > 1: h = d.Kt[1, 1] * PH / z / 2 + BLUR / 2; w = h * t['r']; t['b'] = [u - w, v - h, u + w, v + h]; t['z'] = z
        C = [dict(c) for c in O[k]['C']]
        for c, p in zip(C, P[k]): c.update(p=p, mem=-4., age=0, hits=0., past=-4., fit=0., near=-4., pace=0., rad=0.)
        fits = lambda t, c: iou(t['b'], c['b']) + (.35 if abs((t['b'][0] + t['b'][2] - c['b'][0] - c['b'][2]) / 2) < max(c['b'][2] - c['b'][0], 8) * .8 and abs((t['b'][1] + t['b'][3] - c['b'][1] - c['b'][3]) / 2) < .35 * (c['b'][3] - c['b'][1]) + 4 and abs(np.log((c['b'][3] - c['b'][1]) / (t['b'][3] - t['b'][1]))) < .45 else 0)
        Q = sorted(((fits(t, c) + .02 * t['E'], i, j) for i, t in enumerate(TR) if t['b'] for j, c in enumerate(C) if fits(t, c) >= .2), reverse=True); hit, used = {}, {}
        for v, i, j in Q:
            C[j]['near'] = max(C[j]['near'], TR[i]['E'])
            if i in hit or j in used: continue
            hit[i] = j; used[j] = i; t, c = TR[i], C[j]; c.update(mem=t['E'], age=t['n'], hits=t['n'] / max(k - t['k0'], 1), past=float(np.mean(t['P'][-6:])), fit=float(np.clip(abs(np.log(c['z'] / t['z'])), 0, 1)), pace=float(np.clip(np.linalg.norm(t['V']), 0, 4)), rad=float(np.mean(t['M'][-6:])))
        def place(t, c):
            z = c['z']; w = .16
            if c['rz'] and abs(np.log(c['rz'] / z)) < .3: z = np.exp((np.log(z) / .16 ** 2 + np.log(c['rz']) / .07 ** 2) / (1 / .16 ** 2 + 1 / .07 ** 2)); w = .065
            b = c['b']; X = W @ np.append(d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z), 1); q = X[:2] - car; r = np.linalg.norm(q)
            if c['edge']: w = max(w, .3)
            t['O'] = (t['O'] + [(d.t[k], X[:2], q / r, r, w)])[-15:]; t['h'] = .7 * t['h'] + .3 * X[2] if t['O'][1:] else X[2]; now = d.t[k]; I, v = np.zeros((4, 4)), np.zeros(4); I[2:, 2:] = np.eye(2) / 1.2 ** 2
            for tt, Y, e, rr, ww in t['O']:
                f = np.array([-e[1], e[0]]); A = (np.outer(e, e) / (ww * rr) ** 2 + np.outer(f, f) / (.012 * rr + .15) ** 2) * .5 ** ((now - tt) / .8); s = tt - now; I += np.block([[A, A * s], [A * s, A * s * s]]); v += np.r_[A @ Y, A @ Y * s]
            x = np.linalg.solve(I, v); t['X'], t['V'] = x[:2], np.clip(x[2:], -3, 3); t['t'] = now
        for i, t in enumerate(TR):
            if i in hit: c = C[hit[i]]; place(t, c); t['r'] = .7 * t['r'] + .3 * (c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1); t['next'] = .8 * t['E'] + .35 * c['p']; t['n'] += 1; t['miss'] = 0; t['P'].append(c['p']); t['M'].append(float(c['nm'] > 0))
            else:
                t['miss'] += 1; t['next'] = .8 * t['E'] - .5; t['P'].append(-4.); t['M'].append(0.)
                if t['b'] and t['E'] > 0 and t['miss'] <= 8 and t['b'][2] > 0 and t['b'][0] < 480 and all(iou(t['b'], c['b']) < .5 for c in C):
                    c = dict(b=t['b'], both=0.); sensors(d, c, O[k]['S']); c.update(p=None, mem=t['E'], age=t['n'], hits=t['n'] / max(k - t['k0'], 1), past=float(np.mean(t['P'][-6:])), fit=0., near=-4., pace=float(np.clip(np.linalg.norm(t['V']), 0, 4)), rad=float(np.mean(t['M'][-6:])), ghost=t['miss']); C.append(c)
        for t in TR: t['E'] = float(np.clip(t['next'], -4, 6))
        for j, c in enumerate(C):
            if j not in used and c['p'] is not None and c['p'] > -3: t = dict(X=None, V=np.zeros(2), h=0., O=[], E=.35 * c['p'], n=1, k0=k - 1, miss=0, r=(c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1), P=[c['p']], M=[float(c['nm'] > 0)], b=None, z=c['z']); place(t, c); TR.append(t)
        TR = [t for t in TR if t['E'] > -3.5 and t['miss'] <= 15]; out.append(C)
    return out


def feat2(c, light=True):
    p = c['p'] if c['p'] is not None else -4.; g = float(c['p'] is None); return feat(c, light) + [p, c['mem'], np.log1p(c['age']), c['hits'], c['past'], c['fit'], c['near'] * (1 - float(c['mem'] > -4)), max(c['mem'], 0) * g, g, c['pace'], c['rad'], c['past'] * c['hits']]


class System:
    """weights learned on the given drives"""
    def __init__(s, D, O, drives, light=True, mem=True, boost=False):
        s.light, s.mem, s.boost = light, mem, boost; g = [n for n in drives]; X, y, w, o = s.table(D, O, g, lambda n, k: O[n][k]['C'], lambda c: feat(c, light)); fo = np.array([g.index(n) % 5 for n in o]); s.m1 = line(X, y); X, y = np.array(X), np.array(y)
        if not mem: s.trees(X, y); return
        part = [line(X[fo != i], y[fo != i]) for i in range(5)]; M = {n: memory(D[n], O[n], s.first(O[n], part[g.index(n) % 5])) for n in g}      # the first strength is never judged by weights that saw the same drive
        X, y, w, o = s.table(D, O, g, lambda n, k: M[n][k], lambda c: feat2(c, light)); s.m2 = line(X, y); s.trees(np.array(X), np.array(y))
    def trees(s, X, y): s.h = [HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=40, l2_regularization=5., random_state=i, max_features=.4).fit(X, y) for i in range(3)] if s.boost else None
    def table(s, D, O, g, C, f):
        X, y, o = [], [], []
        for n in g:
            for k in range(0, D[n].n, 3):
                for c in C(n, k):
                    b = truth(D[n], k, c)
                    if b is not None: X.append(f(c)); y.append(b); o.append(n)
        return X, y, None, o
    def first(s, O, m): return [m.decision_function(np.array([feat(c, s.light) for c in o['C']])).tolist() if o['C'] else [] for o in O]
    def judge(s, X, m):
        v = m.decision_function(np.array(X))
        if s.h: v = .5 * v + .5 * np.mean([h.decision_function(np.array(X)) for h in s.h], 0)
        return v
    def run(s, d, O, every=3):
        M = memory(d, O, s.first(O, s.m1)) if s.mem else [o['C'] for o in O]; R = {}
        for k in range(0, d.n, every):
            C = M[k]; q = s.judge([feat2(c, s.light) if s.mem else feat(c, s.light) for c in C], s.m2 if s.mem else s.m1) if C else []; K = []
            for x, c in sorted(zip([float(1 / (1 + np.exp(-v))) for v in q], C), key=lambda t: -t[0]):
                if all(iou(c['b'], a['b']) < .5 or own(c, a) for _, a in K): K.append((x, c))
            R[f'{d.name}/{k}'] = [[x, 0, *c['b'], c['rz'], float('ghost' in c)] for x, c in K]
        return R
