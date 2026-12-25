"""Night exam: everything frozen, 32 drives never used before. Rules: RULES_NIGHT_EXAM.md
usage: python exam.py <data> <detections of the ten old drives> <detections of the exam drives>"""
import sys, json, os; NEW = sys.argv[3]; sys.argv = sys.argv[:3]
import joined as J; from joined import *
E = json.load(open(os.path.join(H, 'night_exam_drives.json'))); N = E['snow'] + E['rain'] + E['dry']; OLD = list(T); J.WIDE = False
rd = lambda f: {k: json.load(open(os.path.join(f, k + '.json'))) for k in ('old', 'rain', 'cam')}; do, dn = rd(DET), rd(NEW)
D = {n: Drive(n) for n in OLD + N}; [d.full() for d in D.values()]
Oo = {n: candidates(D[n], do) for n in OLD}; print('old drives ready', flush=True); On = {n: candidates(D[n], dn) for n in N}; print('exam drives ready', flush=True)


def frozen(use, every=3, drives=N):
    """weights from the ten old drives only"""
    X, y = [], []
    for n in OLD:
        for k in range(0, D[n].n, 3):
            for c in Oo[n][k]['C']:
                b = truth(D[n], k, c)
                if b is not None: X.append(feat(c, use)); y.append(b)
    m1 = fit(X, y); P = lambda O, n: [m1.decision_function(np.array([feat(c, use) for c in o['C']])).tolist() if o['C'] else [] for o in O[n]]
    if 'memory' in use:
        G = lambda c: feat(c, use) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]; X, y = [], []
        for n in OLD:
            M = memory(D[n], Oo[n], P(Oo, n))
            for k in range(0, D[n].n, 3):
                for c in M[k]:
                    b = truth(D[n], k, c)
                    if b is not None: X.append(G(c)); y.append(b)
        m2 = fit(X, y)
    R = {}
    for n in drives:
        p = P(On, n); M = memory(D[n], On[n], p) if 'memory' in use else None
        for k in range(0, D[n].n, every):
            C = M[k] if M else On[n][k]['C']; q = (m2.decision_function(np.array([G(c) for c in C])) if M else p[k]) if C else []; K = []
            for x in sorted([[float(1 / (1 + np.exp(-v))), 0, *c['b'], *([c.get('rz', 0.), float('ghost' in c)] if every == 1 else [])] for v, c in zip(q, C)], key=lambda x: -x[0]):
                if all(iou(x[2:6], a[2:6]) < .5 for a in K): K.append(x)
            R[f'{n}/{k}'] = K
    return R


def pairs(third_old, third_new):
    """two thermal detectors, strength = how rare a false alarm is on the ten old drives"""
    fa = []
    for R in third_old:
        o, n = [], 0
        for k, X in R.items():
            s, f = k.rsplit('/', 1); n += 1; a = D[s].F[int(f)]['annos']; g = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for c, b in zip(a['name'], a['gt_boxes_thermal']) if str(c) in ('Pedestrian', 'Bike')]; o += [x[0] for x in X if all(iou(x[2:], v) < .1 for v in g)]
        fa.append((np.sort(o)[::-1], n))
    M = {}
    for k in third_new[0]:
        X = sorted([[float(1 / (1 + 10 * (np.searchsorted(-v, -x[0], 'right') + .5) / n)), *x[1:]] for R, (v, n) in zip(third_new, fa) for x in R[k]], key=lambda x: -x[0]); K = []
        for x in X:
            if all(iou(x[2:], y[2:]) < .5 for y in K): K.append(x)
        M[k] = K
    return M


def count(R, drives):
    """strength of each labelled person and of each false alarm"""
    G, FA, n = [], [], 0
    for key, X in R.items():
        s, k = key.rsplit('/', 1)
        if s not in drives: continue
        n += 1; a = D[s].F[int(k)]['annos']; gt = []
        for nm, i, g, br, bt, ok in zip(a['name'], a['obj_ids'], a['gt_boxes_livox'], a['gt_boxes_rgb'], a['gt_boxes_thermal'], a['thermal_seen']):
            if str(nm) not in ('Pedestrian', 'Bike') or bt[2] < 1: continue
            t = [bt[0], bt[1], bt[0] + bt[2], bt[1] + bt[3]]; r = float(np.hypot(g[0], g[1])); gt.append([t, r, bool(ok and r <= 60 and t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385), 0., str(i)])
        X = [x for x in sorted(X, key=lambda x: -x[0]) if 0 <= (x[2] + x[4]) / 2 <= 480]; used, ug = set(), set()
        for o, c, i, j in sorted(((iou(x[2:6], g[0]), x[0], i, j) for i, g in enumerate(gt) for j, x in enumerate(X)), key=lambda t: -t[1]):
            if o >= .3 and i not in ug and j not in used: ug.add(i); used.add(j); gt[i][3] = c
        for j, x in enumerate(X):
            if j in used or any(iou(x[2:6], g[0]) > .1 for g in gt) or any(iou(x[2:6], X[m][2:6]) > .3 for m in range(j)): continue
            FA.append((x[0], key, x[2:6]))
        G += [(s, g[1], g[3], g[4], key) for g in gt if g[2]]
    return G, sorted(FA, reverse=True), n


if __name__ == '__main__':
    th = lambda R: {k: v for k, v in R.items() if int(k.rsplit('/', 1)[1]) % 3 == 0}; S2 = json.load(open(os.path.join(H, 'results', 'scores2.json')))['A thermal picture']
    camera = {f'{n}/{k}': [[c['cam'], 0, *c['b']] for c in On[n][k]['C'] if 'cam' in c] for n in N for k in range(0, D[n].n, 3)}
    A = {'normal camera': (camera, 'normal camera'), 'old thermal': (th(dn['old']), 'old thermal'), 'rain thermal': (th(dn['rain']), 'rain thermal'), 'both thermal': (pairs([clean(th(do['old'])), clean(th(do['rain']))], [th(dn['old']), th(dn['rain'])]), 'pair (used until now)'), 'JOINED': (frozen(('cam', 'radar', 'memory')), 'JOINED'), 'joined without radar': (frozen(('cam', 'memory')), 'joined without radar'), 'joined without memory': (frozen(('cam', 'radar')), 'joined without memory'), 'joined without camera': (frozen(('radar', 'memory')), 'joined without camera')}
    OUT = {}; per = {}
    for nm, (R, key) in A.items():
        G, F, n = count(R, E['snow']); lim = max(.03, F[int(.1 * n)][0] if len(F) > .1 * n else .03); fx = S2[key]['threshold']; Ga, Fa, na = count(R, N); fs = {w: round(sum(f[0] > fx for f in count(R, E[w])[1]) / count(R, E[w])[2], 3) for w in E}
        o = dict(snow_people=len(G), snow_found_equal_false_alarms=round(float(np.mean([g[2] > lim for g in G])), 3), bands={b: [round(float(np.mean([g[2] > lim for g in G if a <= g[1] < c])), 2), sum(a <= g[1] < c for g in G)] for b, a, c in (('0-15', 0, 15), ('15-30', 15, 30), ('30-60', 30, 61)) if any(a <= g[1] < c for g in G)}, limit_snow=round(lim, 3), fixed_limit=fx, snow_found_fixed=round(float(np.mean([g[2] > fx for g in G])), 3), false_per_picture_fixed=round(sum(f[0] > fx for f in Fa) / na, 3), by_weather=fs, pictures=na)
        o['drives'] = {s: [sum(g[2] > lim for g in G if g[0] == s), sum(g[0] == s for g in G)] for s in sorted({g[0] for g in G})}; OUT[nm] = o; print(nm.ljust(22), {k: v for k, v in o.items() if k != 'drives'}, flush=True)
    a, b = OUT['both thermal']['drives'], OUT['JOINED']['drives']; M = np.array([[a[s][0], a[s][1], b[s][0]] for s in a]); print({s[-8:]: (a[s], b[s][0]) for s in a}); g = np.random.default_rng(1); q = [(lambda v: (v[2] - v[0]) / v[1])(M[g.integers(0, len(M), len(M))].sum(0)) for _ in range(10000)]; OUT['gain_range_90'] = [round(float(v), 3) for v in np.percentile(q, [5, 95])]; print('gain range', OUT['gain_range_90'])
    json.dump(OUT, open(os.path.join(H, 'results', 'night_exam.json'), 'w'), indent=1); json.dump({'JOINED': A['JOINED'][0], 'both thermal': A['both thermal'][0]}, open(os.path.join(NEW, 'finds.json'), 'w'))
