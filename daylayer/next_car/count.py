"""The test on another car. Rules: RULES.md. Runs on the own computer; prints and saves only counts.
usage: python count.py <fog_night> <found> <lists> <thermal lens json> <cache folder> <seconds>      reads the pictures (repeat until it says ready), then counts"""
import sys, os, json, time, pickle, numpy as np; from fog import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
HERE = os.path.dirname(os.path.abspath(__file__)); lg = lambda q: float(np.log(max(q, .01) / (1 - min(max(q, .01), .99)))); RATE = .1


def candidates(A, G, k):
    """like joined.py: every find of any detector in the thermal picture, with what every sensor says about it"""
    im = A.thermal(k).astype(np.float32); sd = float(np.log(im[125:375].std() + 1)); R = A.radar(k); D = {n: A.D[n][k] for n in A.D}; G.moment(A.vs(k))
    T = np.array([G.body_th(np.array([x, y, .3])) for x, y, *_ in R]).reshape(-1, 3); cam = [[q, G.cam2th(b), b] for q, c, *b in D['cam'] if c in (0, 1) and q >= .05]; car = [[q, b] for q, c, *b in D['cam'] if c > 1 and q >= .3]
    S = [[q, n, b, None] for n in ('old', 'rain') for q, c, *b in D[n] if q >= .03] + [[q * .8, 'cam', b, o] for q, b, o in cam if b[2] > 2 and b[0] < TW - 2]; S.sort(key=lambda x: (x[1] == 'cam', -x[0])); C = []
    for q, n, b, o in S:
        m = next((c for c in C if iou(b, c['b']) > .5), None) if n != 'cam' else max((c for c in C if near(b, c['b'], G.side) > .3), key=lambda c: near(b, c['b'], G.side), default=None); q = q / (.8 if n == 'cam' else 1)
        if m: m[n] = max(m.get(n, 0), q)
        else: C.append({'b': [float(v) for v in b], n: q})
    p = lambda a: float(a.mean()) if a.size else 0.
    for c in C:
        b = c['b']; w, h = b[2] - b[0], max(b[3] - b[1], 2); z = G.f * PH / h; e = .012 * G.f; c['z'] = z; c['sd'] = sd; m = (T[:, 0] > b[0] - e) & (T[:, 0] < b[2] + e) & (T[:, 2] > z * .7) & (T[:, 2] < z * 1.35)
        c['nr'] = int(m.sum()); c['nm'] = int((np.abs(R[m, 2]) > .4).sum()); q = R[m, 3]; q = q[np.isfinite(q)]; c['pw'] = float(q.max()) if len(q) else -10.
        g = G.tall(b); c['tall'] = float(np.clip(abs(np.log(max(g[0], .01) / PH)), 0, 1.5)) if g and 0 < g[1] < 60 else .5; x0, y0, x1, y1 = [int(round(v)) for v in b]; c['heat'] = float(np.clip((p(im[max(y0, 0):y1, max(x0, 0):x1]) - p(im[max(y0, 0):y1, max(int(x0 - w), 0):int(x1 + w)])) / 20, -2, 3))
        U, V, _ = G.body_cam(G.th_body((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z)); c['incar'] = max([k_ for k_, B in car if B[0] < U < B[2] and B[1] < V < B[3]], default=0.); c['vis'] = float(20 < U < W - 20)
    PP, NN = A.labels(k); L = []; o = lambda b: max(0, min(b[2], TW) - max(b[0], 0)) * max(0, min(b[3], TH) - max(b[1], 0)) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    for b, z, r, occ in PP: t = G.box(b, z); L.append(dict(t=t, c=b, r=r, count=bool(o(t) >= .5 and r <= 60), occ=occ))
    return dict(C=C, L=L, N=[(G.box(b, z), b) for b, z in NN], cam=[[q, o_, 0 <= (b[0] + b[2]) / 2 <= TW] for q, b, o_ in cam], th={n: [[q, b] for q, c, *b in D[n] if q >= .03] for n in ('old', 'rain')})


def feat(c, use):
    a, b = lg(c.get('old', 0)), lg(c.get('rain', 0)); f = [a, b, max(a, b), c['sd'], a * (c['sd'] - 3), b * (c['sd'] - 3), np.log(c['z']), c['tall'], c['heat'], np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1))]
    if 'cam' in use: f += [lg(c.get('cam', 0)), c['incar'], c['vis']]
    if 'radar' in use: f += [np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]
    return f


SIDE_ = {'t': 0., 'c': FC * np.radians(SIDE)}            # set below for the thermal picture
def truth(m, b, s='t'):
    t = SIDE_[s]; v = max([near(b, g[s], t) for g in m['L']], default=0)
    return 1 if v >= .3 else None if v > .1 or any(inside(b, [n[s == 'c'][0] - t, n[s == 'c'][1], n[s == 'c'][2] + t, n[s == 'c'][3]]) > .5 for n in m['N']) else 0
def slim(X):
    K = []
    for x in sorted(X, key=lambda x: -x[0]):
        if all(iou(x[1], a[1]) < .5 for a in K): K.append(x)
    return K
def rarity(tab, m):                                      # equal rarity: the stronger find first
     return slim([[1 / (1 + 10 * (np.searchsorted(-np.array(tab[n]['false']), -q, 'right') + .5) / tab[n]['n']) + 1e-4 * q, b] for n in ('old', 'rain') for q, b in m['th'][n]])
def false_table(M):
    T = {}
    for n in ('old', 'rain'): T[n] = dict(false=sorted([q for m in M for q, b in slim(m['th'][n]) if 0 <= (b[0] + b[2]) / 2 <= TW and truth(m, b) == 0], reverse=True), n=len(M))
    return T


def count(M, F, s='t'):
    """strength of every counted person and of every false alarm"""
    P, Q = [], []
    for k, m in M.items():
        X = sorted(F[k], key=lambda x: -x[0]); L = m['L']; used, ug, st = set(), set(), [0.] * len(L)
        for o, _, i, j in sorted(((near(x[1], g[s], SIDE_[s]), x[0], i, j) for i, g in enumerate(L) for j, x in enumerate(X)), key=lambda t: (-t[0], -t[1])):
            if o < .3: break
            if i not in ug and j not in used: ug.add(i); used.add(j); st[i] = X[j][0]
        for j, x in enumerate(X):
            if j in used or truth(m, x[1], s) != 0 or any(iou(x[1], X[i][1]) > .3 for i in range(j)): continue
            Q.append((x[0], k))
        P += [(k, g['r'], v, g['occ']) for g, v in zip(L, st) if g['count']]
    return P, Q
def limit(Q, n): v = sorted((q for q, _ in Q), reverse=True); i = int(RATE * n); return v[i] if len(v) > i else 0.
share = lambda P, t: [round(100 * float(np.mean([p[2] > t for p in P])), 1), len(P)] if P else [0., 0]


if __name__ == '__main__':
    ROOT, FOUND, LI, LENS, CACHE, SEC = sys.argv[1:7]; t0 = time.time(); os.makedirs(CACHE, exist_ok=True); A = Data(ROOT, FOUND, LI); G = Geometry(*json.load(open(LENS))); SIDE_['t'] = G.side; K = A.keys; parts = [K[i:i + 250] for i in range(0, len(K), 250)]
    for i, p in enumerate(parts):
        f = os.path.join(CACHE, f'{i}.pkl')
        if os.path.exists(f): continue
        if time.time() - t0 > float(SEC): print(f'{i} of {len(parts)} parts read'); sys.exit()
        d = {k: candidates(A, G, k) for k in p}; pickle.dump(d, open(f + '.part', 'wb')); os.replace(f + '.part', f)
    M = {}; [M.update(pickle.load(open(os.path.join(CACHE, f'{i}.pkl'), 'rb'))) for i in range(len(parts))]; print('ready', len(M), 'moments, counting', flush=True)
    LE = {k: m for k, m in M.items() if A.when[k] == 'learn'}; TE = {k: m for k, m in M.items() if A.when[k] != 'learn'}; KO = json.load(open(os.path.join(HERE, 'korean_weights.json')))
    def learn(keys, use):
        X, y = [], []
        for k in keys:
            for c in M[k]['C']:
                b = truth(M[k], c['b'])
                if b is not None: X.append(feat(c, use)); y.append(b)
        return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=2000)).fit(np.array(X), np.array(y))
    inp = lambda b: 0 <= (b[0] + b[2]) / 2 <= TW
    def judge(m, use, keys): return {k: slim([[float(1 / (1 + np.exp(-v))), c['b']] for v, c in zip(m.decision_function(np.array([feat(c, use) for c in M[k]['C']])), M[k]['C']) if inp(c['b'])]) if M[k]['C'] else [] for k in keys}
    class Frozen:
        def __init__(s, q): s.q = q
        def decision_function(s, X): return (X - np.array(s.q['mean'])) / np.array(s.q['scale']) @ np.array(s.q['coef']) + s.q['b']
    CR = ('cam', 'radar'); keep = lambda X: [x for x in X if inp(x[1])]; own = false_table(list(LE.values())); S = {}; use = {}
    S['one thermal detector (old)'] = lambda K: {k: keep(slim(M[k]['th']['old'])) for k in K}; S['one thermal detector (rain)'] = lambda K: {k: keep(slim(M[k]['th']['rain'])) for k in K}
    S['normal camera alone'] = lambda K: {k: [[q, b] for q, b, i in M[k]['cam'] if i] for k in K}
    S['thermal pair, frozen'] = lambda K: {k: keep(rarity(KO['pair'], M[k])) for k in K}; S['thermal pair, this car'] = lambda K: {k: keep(rarity(own, M[k])) for k in K}
    S['TEST 1 joined, frozen'] = lambda K: judge(Frozen(KO['joined']), ('cam',), K)
    for nm, u in (('TEST 2 joined, this car', CR), ('this car, without radar', ('cam',)), ('this car, without normal camera', ('radar',)), ('this car, thermal only', ())): S[nm] = (lambda m, u: lambda K: judge(m, u, K))(learn(LE, u), u); use[nm] = u
    rec = sorted({k[:19] for k in LE}); fold = {r: i % 5 for i, r in enumerate(np.random.default_rng(0).permutation(rec).tolist())}; OUT = {}; HOLD = {}; WE = ('clear', 'light fog', 'dense fog', 'snow')
    for nm, f in S.items():
        s = 'c' if nm == 'normal camera alone' else 't'; P, Q = count(TE, f(TE), s); t = limit(Q, len(TE)); HOLD[nm] = (P, Q, t); o = dict(all=share(P, t), people_0_15=share([p for p in P if p[1] < 15], t), people_15_30=share([p for p in P if 15 <= p[1] < 30], t), people_30_60=share([p for p in P if p[1] >= 30], t), not_covered=share([p for p in P if p[3] == 0], t), limit=round(t, 4))
        for w in WE: n = sum(A.when[k] == w for k in TE); q = [x for x in Q if A.when[x[1]] == w]; p = [x for x in P if A.when[x[0]] == w]; o[w] = share(p, limit(q, n)); o[w + ' same limit'] = share(p, t) + [round(sum(x[0] > t for x in q) / n, 3)]
        if nm in use:                                    # alarm limit as a real car would have it: from the learning part, never judged by weights that saw the same recording
            FF = {}
            for i in range(5): m = learn([k for k in LE if fold[k[:19]] != i], use[nm]); FF.update(judge(m, use[nm], [k for k in LE if fold[k[:19]] == i]))
        else: FF = f(LE)
        tl = limit(count(LE, FF, s)[1], len(LE)); o['limit from learning part'] = share(P, tl) + [round(float(sum(x[0] > tl for x in Q)) / len(TE), 3)]; OUT[nm] = o; print(nm.ljust(34), {k: v for k, v in o.items() if 'limit' not in k}, '| real car:', o['limit from learning part'], flush=True)
    R = sorted({k[:19] for k in TE}); ix = {r: i for i, r in enumerate(R)}; g = np.random.default_rng(1); npic = np.bincount([ix[k[:19]] for k in TE], minlength=len(R))
    def table(nm): P, Q, _ = HOLD[nm]; return np.array([ix[p[0][:19]] for p in P]), np.array([p[2] for p in P]), np.array([ix[q[1][:19]] for q in Q]), np.array([q[0] for q in Q])
    def drawn(B, w):
        pr, pv, qr, qv = B; o = np.argsort(-qv); c = np.cumsum(w[qr[o]]); i = np.searchsorted(c, RATE * (w * npic).sum()); t = qv[o][min(i, len(o) - 1)]; return (w[pr] * (pv > t)).sum() / w[pr].sum()
    pair = max(('thermal pair, frozen', 'thermal pair, this car'), key=lambda n: OUT[n]['all'][0]); best = max((pair, 'normal camera alone'), key=lambda n: OUT[n]['all'][0]); B = {n: table(n) for n in HOLD}; OUT['gain'] = {}
    for a, b in (('TEST 1 joined, frozen', 'thermal pair, frozen'), ('TEST 2 joined, this car', best), ('TEST 2 joined, this car', 'this car, without radar')):
        d = [drawn(B[a], w) - drawn(B[b], w) for w in (np.bincount(g.integers(0, len(R), len(R)), minlength=len(R)) for _ in range(1000))]; OUT['gain'][f'{a} minus {b}'] = [round(OUT[a]['all'][0] - OUT[b]['all'][0], 1), [round(100 * float(v), 1) for v in np.percentile(d, [5, 95])]]
    rg = np.random.default_rng(2); TK = list(TE); LUCK = {}      # luck: the same finds against the labels of another picture of the same weather
    by = {w: [k for k in TK if A.when[k] == w and TE[k]['L']] for w in WE}; other = {}
    for w in WE:
        for k in by[w]: o_ = [x for x in (by[w][i] for i in rg.integers(0, len(by[w]), 20)) if x[:19] != k[:19]]; other[k] = o_[0] if o_ else k
    for nm in ('normal camera alone', pair, 'TEST 1 joined, frozen', 'TEST 2 joined, this car'):
        F_ = S[nm](list(other)); P_, _ = count({k: dict(TE[k], L=TE[o_]['L']) for k, o_ in other.items()}, F_, 'c' if nm == 'normal camera alone' else 't'); LUCK[nm] = share(P_, HOLD[nm][2])
    OUT['found by luck'] = LUCK; print('found by luck', LUCK); T2 = OUT['TEST 2 joined, this car']; OUT['passed'] = {'test 1': OUT['TEST 1 joined, frozen']['all'][0] - OUT['thermal pair, frozen']['all'][0] >= 3, 'test 2 rule 1': T2['all'][0] - OUT[best]['all'][0] >= 3, 'test 2 rule 2': {w: T2[w][0] - max(OUT[n][w][0] for n in ('thermal pair, frozen', 'thermal pair, this car', 'normal camera alone')) >= -1 for w in WE}}
    print(json.dumps({'gain': OUT['gain'], 'passed': OUT['passed']}, indent=1)); json.dump(OUT, open(os.path.join(CACHE, 'next_car.json'), 'w'), indent=1)
