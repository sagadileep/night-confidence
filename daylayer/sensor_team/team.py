"""Heat leads, radar, laser and normal camera weigh in on every find. Rules: RULES.md
usage: python team.py <data> <finds of the ten drives> <finds of the exam drives> <laser folder> <cache folder>"""
import sys, os, json, pickle, numpy as np
ROOT_, TEN, EX, LAS, CA = sys.argv[1:6]; sys.argv = ['x', ROOT_, TEN]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'joined'))
import joined as J; from joined import Drive, iou, truth, candidates, memory, feat
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
E = json.load(open(os.path.join(HERE, '..', 'joined', 'night_exam_drives.json'))); DR = list(J.rain.CFG['test']) + sum(E.values(), [])
night = lambda s: s.split('/')[1][:10]; NI = sorted({night(s) for s in DR})
fit = lambda X, y, w=None: make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=4000, class_weight=w)).fit(np.array(X), np.array(y))


# ---------- laser
CL = {}
def cloud(d, k):
    """laser points of one picture: place in the heat picture, depth, place beside the car, brightness, which laser"""
    if d.name not in CL: CL.clear(); q = np.load(os.path.join(LAS, d.name.replace('/', '_') + '.npz')); CL[d.name] = {int(a): b for a, b in zip(q['k'], np.split(q['P'], np.cumsum(q['n'])[:-1]))}
    a = CL[d.name][k].astype(float); X = a[:, :3] / 100; c = X @ d.Lt[:3, :3].T + d.Lt[:3, 3]; z = np.maximum(c[:, 2], .1); return np.c_[c[:, 0] / z * d.Kt[0, 0] + d.Kt[0, 2], c[:, 1] / z * d.Kt[1, 1] + d.Kt[1, 2], c[:, 2], X, a[:, 3:]]


def road(P):
    """the road as a flat surface: height = a x + b y + c"""
    m = (P[:, 3] > 3) & (P[:, 3] < 45) & (abs(P[:, 4]) < 6) & (P[:, 5] > -2.8) & (P[:, 5] < -.8); Q = P[m][:, 3:6].astype(float); v = np.array([0, 0, J.GROUND]); t = .5
    for i in range(8):
        r = Q[:, 2] - Q[:, :2] @ v[:2] - v[2]; g = (r < t * .6) & (r > -t)
        if g.sum() < 60: break
        v = np.linalg.lstsq(np.c_[Q[g][:, :2], np.ones(g.sum())], Q[g][:, 2], rcond=None)[0]; t = max(t * .7, .1)
    return v if abs(v[0]) < .08 and abs(v[1]) < .08 and abs(v[2] - J.GROUND) < .6 else np.array([0, 0, J.GROUND])


def spacing(P):
    """laser points per square radian around every place of the picture, from the picture itself"""
    h = np.histogram2d(P[:, 1], P[:, 0], bins=(12, 15), range=((0, 384), (0, 480)))[0]; return h / 32. ** 2      # per picture point


def laser(d, c, P, v, S):
    """what the thing in the box is in real metres"""
    b = c['b']; w, h = b[2] - b[0], max(b[3] - b[1], 2); z0 = c['z']; o = dict(l_has=0., l_n=0., l_far=0., l_tall=0., l_high=0., l_wide=0., l_thin=0., l_deep=0., l_z=0., l_H=0., l_W=0.)
    m = (P[:, 0] > b[0] + .15 * w) & (P[:, 0] < b[2] - .15 * w) & (P[:, 1] > b[1]) & (P[:, 1] < b[3]); Q = P[m]; up = Q[:, 5] - Q[:, 3:5] @ v[:2] - v[2]; Q = Q[up > .25]
    i, j = int(np.clip((b[1] + b[3]) / 64, 0, 11)), int(np.clip((b[0] + b[2]) / 64, 0, 14)); give = S[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].max() * w * h * .7 * .6
    if len(Q) < 3: o['l_n'] = float(np.log(.5 / (give + .5))); return o
    z = np.sort(Q[:, 2]); n = np.searchsorted(z, z * 1.04 + .3) - np.arange(len(z)); g = np.where(n >= max(3, .3 * len(z)))[0]                 # nearest thing with enough points
    if not len(g): o['l_n'] = float(np.log(.5 / (give + .5))); return o
    i = g[0]; zl = float(np.median(z[i:i + n[i]])); C = Q[abs(Q[:, 2] - zl) < .5 + .02 * zl]; x, y = np.median(C[:, 3]), np.median(C[:, 4])
    A = P[(abs(P[:, 2] - zl) < .4 + .008 * zl) & (abs(P[:, 4] - y) < 4)]; ha = A[:, 5] - A[:, 3:5] @ v[:2] - v[2]; k = ha > .25; A, ha = A[k], ha[k]; s = np.sort(A[:, 4]); gap = .15 + .006 * zl
    if not len(s): o['l_n'] = float(np.log(.5 / (give + .5))); return o
    l = r = int(np.clip(np.searchsorted(s, y), 0, len(s) - 1))
    while l > 0 and s[l] - s[l - 1] < gap: l -= 1
    while r < len(s) - 1 and s[r + 1] - s[r] < gap: r += 1
    T = (A[:, 4] >= s[l]) & (A[:, 4] <= s[r]); W = float(s[r] - s[l]) + .1; Hh = float(np.percentile(ha[T], 97)) if T.any() else .3
    o.update(l_has=1., l_n=float(np.clip(np.log((len(C) + .5) / (give + .5)), -3, 2)), l_far=float(np.clip(abs(np.log(zl / z0)), 0, 1)), l_tall=float(np.clip(np.log(max(Hh, .2) / 1.65), 0, 1.2)), l_high=float(np.clip(-np.log(max(Hh, .2) / 1.65), 0, 1.5)), l_wide=float(np.clip(np.log(W / .8), 0, 2.2)), l_thin=float(np.clip(-np.log(W / .4), 0, 1.5)), l_deep=float(np.clip(np.std(Q[:, 2]) / 2, 0, 2)), l_z=zl, l_H=Hh, l_W=W); return o
LK = ('l_has', 'l_n', 'l_far', 'l_tall', 'l_high', 'l_wide', 'l_thin', 'l_deep')


HEAT = lambda c: feat(c, ('memory',)) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]
RADAR = lambda c: [np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]
LASER = lambda c: [c[k] for k in LK]
CAM = lambda c: [J.lg(c.get('cam', 0)), c['incar'], c['vis']]
VERS = {'heat alone': (), 'heat + radar': (RADAR,), 'heat + laser': (LASER,), 'heat + camera': (CAM,), 'heat + radar + laser': (RADAR, LASER), 'all four': (RADAR, LASER, CAM)}
row = lambda c, H: sum((h(c) for h in H), [])


def finds():
    rd = lambda q: {k: json.load(open(os.path.join(q, k + '.json'))) for k in ('old', 'rain', 'cam')}; do, dn = rd(TEN), rd(EX); J.WIDE = False; D, O = {}, {}
    for n in DR:
        D[n] = Drive(n); D[n].full(); O[n] = candidates(D[n], do if n in J.T else dn)
        for o in O[n]: o['im'] = o['im'].astype(np.uint8); o['R'] = {k: v.astype(np.float32) if isinstance(v, np.ndarray) else v for k, v in o['R'].items()}
        print(n, flush=True)
    return D, O


def ready(DO=None):
    """finds, memory (weights of the heat camera learned on other nights) and laser for every third picture"""
    f = os.path.join(CA, 'team.pkl')
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    os.makedirs(CA, exist_ok=True); D, O = DO or finds()
    F = {n: [[feat(c, ('memory',)) for c in o['C']] for o in O[n]] for n in DR}; Y = {n: [[truth(D[n], k, c) for c in O[n][k]['C']] for k in range(0, D[n].n, 3)] for n in DR}; M = {}
    for g in NI:                                                                                     # first strength: never from the same night
        X, y = [], []
        for n in DR:
            if night(n) != g:
                for i, t in enumerate(Y[n]): X += [a for a, b in zip(F[n][3 * i], t) if b is not None]; y += [b for b in t if b is not None]
        m = fit(X, y)
        for n in DR:
            if night(n) != g: continue
            Q = memory(D[n], O[n], [m.decision_function(np.array(f)).tolist() if f else [] for f in F[n]])
            for k in range(0, D[n].n, 3):
                P = cloud(D[n], k); v, S = road(P), spacing(P)
                for c in Q[k]: c.update(laser(D[n], c, P, v, S)); c['y'] = truth(D[n], k, c)
                M[f'{n}/{k}'] = Q[k]
    A = {n: {k: D[n].F[k]['annos'] for k in range(0, D[n].n, 3)} for n in DR}; pickle.dump((M, A), open(f + '.p', 'wb')); os.replace(f + '.p', f); return M, A


def judge(M, H, only=None):
    """strength of every find: weights from four nights, judged on the fifth"""
    R = {}
    for g in NI:
        L = [c for k, C in M.items() if night(k) != g for c in C if c['y'] is not None and (only is None or only(c))]; m = fit([row(c, H) for c in L], [c['y'] for c in L], 'balanced' if only else None)
        for k, C in M.items():
            if night(k) == g: R[k] = m.decision_function(np.array([row(c, H) for c in C])).tolist() if C else []
    return R


def merge(M, S):
    R = {}
    for k, C in M.items():
        K = []
        for v, i in sorted(((v, i) for i, v in enumerate(S[k])), reverse=True):
            if all(iou(C[i]['b'], a[2:6]) < .5 for a in K): K.append([v, 0, *C[i]['b']])
        R[k] = [x for x in K if not any(k == a and iou(x[2:6], b) > .3 for a, b in J.IG)]
    return R


def count(R, A, people=()):
    """strength of each labelled person and of each false find; people: finds that are clearly a person without a label"""
    G, FA = [], []
    for key, X in R.items():
        s, k = key.rsplit('/', 1); a = A[s][int(k)]; gt = []
        for nm, i, g, bt, ok in zip(a['name'], a['obj_ids'], a['gt_boxes_livox'], a['gt_boxes_thermal'], a['thermal_seen']):
            if str(nm) not in ('Pedestrian', 'Bike') or bt[2] < 1: continue
            t = [bt[0], bt[1], bt[0] + bt[2], bt[1] + bt[3]]; r = float(np.hypot(g[0], g[1])); gt.append([t, r, bool(ok and r <= 60 and t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385), -99., str(i)])
        X = [x for x in X if 0 <= (x[2] + x[4]) / 2 <= 480]; used, ug = set(), set()
        for o, c, i, j in sorted(((iou(x[2:6], g[0]), x[0], i, j) for i, g in enumerate(gt) for j, x in enumerate(X)), key=lambda t: -t[1]):
            if o >= .3 and i not in ug and j not in used: ug.add(i); used.add(j); gt[i][3] = c
        for j, x in enumerate(X):
            if j in used or any(iou(x[2:6], g[0]) > .1 for g in gt) or any(iou(x[2:6], X[m][2:6]) > .3 for m in range(j)) or any(key == p and iou(x[2:6], b) > .3 for p, b in people): continue
            FA.append((x[0], key, [round(float(v), 1) for v in x[2:6]]))
        G += [(s, g[1], g[3], g[4], key) for g in gt if g[2]]
    return G, sorted(FA, reverse=True), len(R)
def limit(FA, n, rate): v = sorted((f[0] if isinstance(f, tuple) else f for f in FA), reverse=True); i = int(rate * n); return v[i] if len(v) > i else -90.


def table(R, A, people=()):
    o = {}; Q = {v: count(r, A, people) for v, r in R.items()}
    for v, (G, FA, n) in Q.items():
        o[v] = {}
        for nm, rate in (('strict', .01), ('loose', .1)):
            t = limit(FA, n, rate); f = lambda q: [round(100 * float(np.mean([g[2] > t for g in G if q(g)])), 1), sum(map(q, G))]
            o[v][nm] = {'all': f(lambda g: 1), **{b: f(lambda g: lo <= g[1] < hi) for b, lo, hi in (('0-15 m', 0, 15), ('15-30 m', 15, 30), ('30-60 m', 30, 61))}, 'by_night': {x: f(lambda g: night(g[0]) == x) for x in NI if any(night(g[0]) == x for g in G)}}
    return o, Q


def chance(Q, a, b, rate, times=1000):
    """gain of b over a when the drives are drawn again"""
    g = np.random.default_rng(1); out = []; n = {s: sum(k.rsplit('/', 1)[0] == s for k in M) for s in DR}; P = {v: ({s: [x[2] for x in Q[v][0] if x[0] == s] for s in DR}, {s: [x[0] for x in Q[v][1] if x[1].rsplit('/', 1)[0] == s] for s in DR}) for v in (a, b)}
    for _ in range(times):
        w = g.choice(DR, len(DR)); N = sum(n[s] for s in w); r = []
        for v in (a, b): t = limit(sum((P[v][1][s] for s in w), []), N, rate); x = sum((P[v][0][s] for s in w), []); r.append(np.mean(np.array(x) > t) if x else np.nan)
        out.append(100 * (r[1] - r[0]))
    return [round(float(v), 1) for v in np.nanpercentile(out, [5, 50, 95])]


def helpers(M, base, FA, n):
    """how often is each helper alone right on the doubtful finds"""
    hi, lo = limit(FA, n, .01), limit(FA, n, 1.); 
    for k, C in M.items():
        for c, v in zip(C, base[k]): c['h'] = v
    dbt = lambda c: lo < c['h'] <= hi; o = {'limits': [round(hi, 2), round(lo, 2)]}
    for nm, H in (('radar', (RADAR,)), ('laser', (LASER,)), ('camera', (CAM,)), ('radar + laser', (RADAR, LASER)), ('all three', (RADAR, LASER, CAM))):
        R = judge(M, H, dbt); p = [v > 0 for k, C in M.items() for c, v in zip(C, R[k]) if dbt(c) and c['y'] == 1]; f = [v <= 0 for k, C in M.items() for c, v in zip(C, R[k]) if dbt(c) and c['y'] == 0]
        o[nm] = dict(people_kept=round(100 * float(np.mean(p)), 1), false_rejected=round(100 * float(np.mean(f)), 1), right=round(50 * float(np.mean(p) + np.mean(f)), 1), people=len(p), false=len(f))
    return o


def main(DO=None):
    global M
    M, A = ready(DO); pf = os.path.join(HERE, 'people_without_label.json'); PE = json.load(open(pf)) if os.path.exists(pf) else []
    S = {v: judge(M, (HEAT, *H)) for v, H in VERS.items()}; R = {v: merge(M, s) for v, s in S.items()}; OUT = {}
    for nm, p in (('as labelled', ()), *((('people without label taken out', PE),) if PE else ())):
        o, Q = table(R, A, p); OUT[nm] = dict(table=o, pictures=len(M), gain={f'{b} over {a}, {r}': chance(Q, a, b, x) for a, b in (('heat alone', 'heat + radar'), ('heat alone', 'heat + laser'), ('heat + radar', 'heat + radar + laser'), ('heat alone', 'all four')) for r, x in (('strict', .01), ('loose', .1))}, helpers=helpers(M, S['heat alone'], Q['heat alone'][1], len(M)))
        print('\n' + nm, len(M)); [print(' ', v.ljust(22), {r: [o[v][r]['all'][0], *[o[v][r][b][0] for b in ('0-15 m', '15-30 m', '30-60 m')]] for r in ('strict', 'loose')}, o[v]['strict']['all'][1]) for v in o]; print(' ', OUT[nm]['gain']); print(' ', json.dumps(OUT[nm]['helpers'], indent=0).replace('\n', ' '))
        if nm == 'as labelled': json.dump(sorted({(f[1], *f[2]) for v in Q for f in Q[v][1] if f[0] >= limit(Q[v][1], Q[v][2], .1)}), open(os.path.join(CA, 'to_look_at.json'), 'w'))
    json.dump(OUT, open(os.path.join(HERE, 'result.json'), 'w'), indent=1)


if __name__ == '__main__': main()
