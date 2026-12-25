"""Second way of joining: every person stays an own find (one camera find belongs to at most one thermal find), and the light at the place decides how much each camera counts.
Developed on the learning part only. usage: python join2.py read|develop|test <fog_night> <found> <lists> <lens> <cache> <seconds>"""
import sys, os, json, time, pickle, numpy as np, concurrent.futures as cf; from fog import *; import count as Q
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
lg = Q.lg; NAMES = ('old', 'rain')                        # thermal detectors; join3.py adds the taught one


def candidates(A, G, k):
    G = Geometry(G.f, G.mid, G.v0, G.roll, G.k, G.turn).moment(A.vs(k)); im = A.thermal(k).astype(np.float32); R = A.radar(k); D = {n: A.D[n][k] for n in A.D}; p = lambda a: float(a.mean()) if a.size else 0.; s = lambda a: float(a.std()) if a.size else 0.
    rgb = cv2.imread(os.path.join(A.root, 'cam_stereo_left_lut', k + '.png'), cv2.IMREAD_REDUCED_GRAYSCALE_4).astype(np.float32); T = np.array([G.body_th(np.array([x, y, .3])) for x, y, *_ in R]).reshape(-1, 3); sd = float(np.log(im[125:375].std() + 1)); car = [[q, b] for q, c, *b in D['cam'] if c > 1 and q >= .3]
    H_ = []                                              # thermal finds of both detectors
    for q, n, b in sorted([(q, n, b) for n in NAMES for q, c, *b in D[n] if q >= .03], reverse=True):
        m = next((c for c in H_ if iou(b, c['b']) > .5), None)
        if m: m[n] = max(m.get(n, 0), q)
        else: H_.append({'b': b, n: q})
    K = []                                               # camera finds, only the thinning of the detector itself
    for q, c, *b in D['cam']:
        if c in (0, 1) and q >= .05:
            t = G.cam2th(b)
            if 0 <= (t[0] + t[2]) / 2 <= TW: K.append({'c': b, 'm': t, 'cam': q})
    pr = sorted(((near(h['b'], c['m'], G.side) - .004 * abs(h['b'][0] + h['b'][2] - c['m'][0] - c['m'][2]) / 2, i, j) for i, h in enumerate(H_) for j, c in enumerate(K) if near(h['b'], c['m'], G.side) > .3), reverse=True); u, w = set(), set(); C = []
    for o, i, j in pr:
        if i in u or j in w: continue
        u.add(i); w.add(j); C.append({**K[j], **H_[i], 'both': 1.})
    C += [{**c, 'b': c['m'], 'both': 0.} for j, c in enumerate(K) if j not in w] + [{**h, 'both': 0.} for i, h in enumerate(H_) if i not in u and 0 <= (h['b'][0] + h['b'][2]) / 2 <= TW]
    e = .012 * G.f; near_ = lambda x, t: float(max([near(x['b'], y['b'], G.side) for y in t if y is not x], default=0.))
    for c in C:
        b = c['b']; w_, h = b[2] - b[0], max(b[3] - b[1], 2); z = G.f * PH / h; c['z'] = z; c['sd'] = sd; m = (T[:, 0] > b[0] - e) & (T[:, 0] < b[2] + e) & (T[:, 2] > z * .7) & (T[:, 2] < z * 1.35); c['nr'] = int(m.sum()); c['nm'] = int((np.abs(R[m, 2]) > .4).sum()); q = R[m, 3]; q = q[np.isfinite(q)]; c['pw'] = float(q.max()) if len(q) else -10.
        g = G.tall(b); c['tall'] = float(np.clip(abs(np.log(max(g[0], .01) / PH)), 0, 1.5)) if g and 0 < g[1] < 60 else .5; x0, y0, x1, y1 = [int(round(v)) for v in b]; c['heat'] = float(np.clip((p(im[max(y0, 0):y1, max(x0, 0):x1]) - p(im[max(y0, 0):y1, max(int(x0 - w_), 0):int(x1 + w_)])) / 20, -2, 3))
        if 'c' in c: B = c['c']
        else:
            U, V, zc = G.body_cam(G.th_body((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z)); q = FC / zc * z / G.f / 2; B = [U - w_ * q, V - h * q, U + w_ * q, V + h * q]
        x0, y0, x1, y1 = [v / 4 for v in B]; a = rgb[max(int(y0 - (y1 - y0) * .3), 0):max(int(y1 + (y1 - y0) * .2), 0) + 1, max(int(x0 - (x1 - x0) * 1.), 0):max(int(x1 + (x1 - x0) * 1.), 0) + 1]; c['light'] = float(np.log(p(a) + 3)); c['rough'] = float(np.log(s(a) + 1)); U, V = (B[0] + B[2]) / 2, (B[1] + B[3]) / 2
        c['incar'] = max([k_ for k_, B_ in car if B_[0] < U < B_[2] and B_[1] < V < B_[3]], default=0.); c['beside'] = near_(c, C); c['all'] = float(np.log(p(rgb) + 3)); c['edge'] = float(b[0] < 4 or b[2] > TW - 4 or b[1] < 4 or b[3] > TH - 4)
    return C


def feat(c, use):
    a, b = lg(c.get('old', 0)), lg(c.get('rain', 0)); t = float(any(n in c for n in NAMES)); w = lg(c.get('new', 0)) if 'new' in NAMES else -99.; f = [a, b, max(a, b, w), t, a * (c['sd'] - 3), b * (c['sd'] - 3), np.log(c['z']), max(a, b, w) * (np.log(c['z']) - 3.4), c['tall'], c['heat'] * t, np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1)), c['edge']]
    if 'new' in NAMES: f += [w, w * (c['sd'] - 3)]
    if 'cam' in use: k = lg(c.get('cam', 0)); f += [k, float('cam' in c), c['incar'], c['both'], k * (np.log(c['z']) - 3.4), max(k, 0), c['beside'] * (1 - c['both'])]
    if 'light' in use: d = 3.5 - c['light']; k = lg(c.get('cam', 0)); f += [d, c['rough'], d * k, d * max(a, b, w), c['rough'] * k, c['all']]
    if 'radar' in use: f += [np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]
    return f


def same(c, g, G): return near(c['c'], g['c'], Q.SIDE_['c']) if 'c' in c else near(c['b'], g['t'], G.side)      # each find is judged in the picture it was seen in
def truth(m, c, G):
    v = max([same(c, g, G) for g in m['L']], default=0)
    return 1 if v >= .3 else None if v > .1 or Q.truth(dict(L=[], N=m['N']), c['c'] if 'c' in c else c['b'], 'c' if 'c' in c else 't') is None else 0
def count(M, C, F, G):
    P, W_ = [], []
    for k, m in M.items():
        X = sorted(zip(F[k], range(len(C[k]))), reverse=True); X = [(v, C[k][i]) for v, i in X]; L = m['L']; st = [0.] * len(L); ug, used = set(), set()
        for o, _, i, j in sorted(((same(c, g, G), v, i, j) for i, g in enumerate(L) for j, (v, c) in enumerate(X)), key=lambda t: (-t[0], -t[1])):
            if o < .3: break
            if i not in ug and j not in used: ug.add(i); used.add(j); st[i] = X[j][0]
        for j, (v, c) in enumerate(X):
            if j in used or truth(m, c, G) != 0 or any((iou(c['c'], y['c']) if 'c' in c and 'c' in y else iou(c['b'], y['b'])) > .3 for _, y in X[:j]): continue
            W_.append((v, k))
        P += [(k, g['r'], v, g['occ']) for g, v in zip(L, st) if g['count']]
    return P, W_
def learn(M, C, keys, use, G):
    X, y = [], []
    for k in keys:
        for c in C[k]:
            b = truth(M[k], c, G)
            if b is not None: X.append(feat(c, use)); y.append(b)
    return make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=3000)).fit(np.array(X), np.array(y))
def judge(m, C, keys, use): return {k: (1 / (1 + np.exp(-m.decision_function(np.array([feat(c, use) for c in C[k]]))))).tolist() if C[k] else [] for k in keys}


if __name__ == '__main__':
    what, ROOT, FOUND, LI, LENS, CACHE, SEC = sys.argv[1:8]; t0 = time.time(); os.makedirs(CACHE + '2', exist_ok=True); cv2.setNumThreads(1); A = Data(ROOT, FOUND, LI); G = Geometry(*json.load(open(LENS))); Q.SIDE_['t'] = G.side; LEK = [k for k in A.keys if A.when[k] == 'learn']; TEK = [k for k in A.keys if A.when[k] != 'learn']
    def part(ks, name):
        O = {}
        for i in range(0, len(ks), 100):
            f = os.path.join(CACHE + '2', f'{name}{i}.pkl')
            if not os.path.exists(f):
                if time.time() - t0 > float(SEC): print(name, i, 'of', len(ks), 'read'); sys.exit()
                with cf.ThreadPoolExecutor(4) as x: d = dict(zip(ks[i:i + 100], x.map(lambda k: candidates(A, G, k), ks[i:i + 100])))
                pickle.dump(d, open(f + '.part', 'wb')); os.replace(f + '.part', f)
            O.update(pickle.load(open(f, 'rb')))
        return O
    C = part(LEK, 'learn'); C.update(part(TEK, 'test') if what == 'test' else {}); M = {}; [M.update(pickle.load(open(os.path.join(CACHE, f), 'rb'))) for f in os.listdir(CACHE) if f.endswith('.pkl')]
    if what == 'read': print('ready'); sys.exit()
    LE = {k: M[k] for k in LEK}; rec = sorted({k[:19] for k in LEK}); ST = [('thermal only', ()), ('+ camera', ('cam',)), ('+ camera + radar', ('cam', 'radar')), ('+ camera + light', ('cam', 'light')), ('everything', ('cam', 'light', 'radar')), ('without camera', ('radar',))]
    if what == 'develop':
        P, W_ = Q.count(LE, {k: [[q, b] for q, b, i in M[k]['cam'] if i] for k in LE}, 'c'); print('camera alone'.ljust(20), Q.share(P, Q.limit(W_, len(LE))), 'same at 1 in 20, 1 in 5:', [Q.share(P, sorted((w for w, _ in W_), reverse=True)[int(r * len(LE))])[0] for r in (.05, .2)])
        for nm, use in ST:
            R = []
            for seed in range(3):
                fold = {r: i % 5 for i, r in enumerate(np.random.default_rng(seed).permutation(rec).tolist())}; F = {}
                for i in range(5): F.update(judge(learn(M, C, [k for k in LEK if fold[k[:19]] != i], use, G), C, [k for k in LEK if fold[k[:19]] == i], use))
                P, W_ = count(LE, C, F, G); s = sorted((w for w, _ in W_), reverse=True); R.append([Q.share(P, s[int(r * len(LE))])[0] for r in (.1, .05, .2)])
            print(nm.ljust(20), 'at 1 in 10, 1 in 20, 1 in 5:', np.round(np.mean(R, 0), 1).tolist(), 'three splits', [r[0] for r in R], flush=True)
    if what == 'test':
        import zipfile, collections; T = zipfile.ZipFile(os.path.join(ROOT, 'small', 'labeltool_labels.zip')); place = {}
        for k in TEK: j = json.loads(T.read(f'labeltool_labels/{k}.json'))['meta'].get('infrastructure', {}); place[k] = 'city' if j.get('in_city') else 'outside the city'
        TE = {k: M[k] for k in TEK}; n = len(TE); OUT = {}; HOLD = {}; bright = {k: C[k][0]['all'] if C[k] else None for k in LEK + TEK}; q1 = float(np.percentile([bright[k] for k in LEK if bright[k] is not None], 33)); GR = {w: [k for k in TEK if A.when[k] == w] for w in ('clear', 'light fog', 'dense fog', 'snow')}; GR.update({p: [k for k in TEK if place[k] == p] for p in ('city', 'outside the city')}); GR['darkest pictures'] = [k for k in TEK if bright[k] is not None and bright[k] < q1]
        def report(nm, P, W_, learnlimit):
            t = Q.limit(W_, n); HOLD[nm] = (P, W_, t); o = dict(all=Q.share(P, t)); o.update({a: Q.share([p for p in P if lo <= p[1] < hi], t) for a, lo, hi in (('0-15 m', 0, 15), ('15-30 m', 15, 30), ('30-60 m', 30, 61))})
            for w, ks in GR.items(): s = set(ks); p = [x for x in P if x[0] in s]; o[w] = Q.share(p, Q.limit([x for x in W_ if x[1] in s], len(ks)))
            o['real car: people found, false alarms per picture'] = [Q.share(P, learnlimit)[0], round(float(sum(x[0] > learnlimit for x in W_)) / n, 3)]; OUT[nm] = o; print(nm.ljust(26), o, flush=True)
        cam = lambda K: Q.count(K, {k: [[q, b] for q, b, i in M[k]['cam'] if i] for k in K}, 'c'); report('normal camera alone', *cam(TE), Q.limit(cam(LE)[1], len(LE))); fold = {r: i % 5 for i, r in enumerate(np.random.default_rng(0).permutation(rec).tolist())}
        for nm, use in ST:
            F = {}
            for i in range(5): F.update(judge(learn(M, C, [k for k in LEK if fold[k[:19]] != i], use, G), C, [k for k in LEK if fold[k[:19]] == i], use))
            tl = Q.limit(count(LE, C, F, G)[1], len(LE)); m = learn(M, C, LEK, use, G); F = judge(m, C, TEK, use); report(nm, *count(TE, C, F, G), tl)
            if nm == 'everything': FE = F
        rg = np.random.default_rng(2); other = {}
        for w in ('clear', 'light fog', 'dense fog', 'snow'):
            by = [k for k in GR[w] if M[k]['L']]
            for k in by: o_ = [x for x in (by[i] for i in rg.integers(0, len(by), 20)) if x[:19] != k[:19]]; other[k] = o_[0] if o_ else k
        X = {k: dict(M[k], L=M[o]['L']) for k, o in other.items()}; OUT['found by luck'] = {'everything': Q.share(count(X, C, FE, G)[0], HOLD['everything'][2]), 'normal camera alone': Q.share(cam_[0], HOLD['normal camera alone'][2]) if (cam_ := Q.count(X, {k: [[q, b] for q, b, i in M[k]['cam'] if i] for k in X}, 'c')) else None}; print('found by luck', OUT['found by luck'])
        R = sorted({k[:19] for k in TEK}); ix = {r: i for i, r in enumerate(R)}; npic = np.bincount([ix[k[:19]] for k in TEK], minlength=len(R)); g = np.random.default_rng(1)
        tab = lambda nm: (np.array([ix[p[0][:19]] for p in HOLD[nm][0]]), np.array([p[2] for p in HOLD[nm][0]]), np.array([ix[x[1][:19]] for x in HOLD[nm][1]]), np.array([x[0] for x in HOLD[nm][1]]))
        def drawn(B, w): pr, pv, qr, qv = B; o = np.argsort(-qv); c = np.cumsum(w[qr[o]]); t = qv[o][min(np.searchsorted(c, Q.RATE * (w * npic).sum()), len(o) - 1)]; return (w[pr] * (pv > t)).sum() / w[pr].sum()
        OUT['gain'] = {}
        for a, b in (('everything', 'normal camera alone'), ('everything', 'thermal only'), ('everything', '+ camera'), ('+ camera + light', '+ camera'), ('+ camera + radar', '+ camera')):
            d = [drawn(tab_a, w) - drawn(tab_b, w) for tab_a, tab_b in ((tab(a), tab(b)),) for w in (np.bincount(g.integers(0, len(R), len(R)), minlength=len(R)) for _ in range(1000))]; OUT['gain'][f'{a} minus {b}'] = [round(OUT[a]['all'][0] - OUT[b]['all'][0], 1), [round(100 * float(v), 1) for v in np.percentile(d, [5, 95])]]
        E, B_ = OUT['everything'], OUT['normal camera alone']; OUT['passed'] = {'3 points better': bool(E['all'][0] - B_['all'][0] >= 3), 'no weather more than 1 point worse': {w: bool(E[w][0] - B_[w][0] >= -1) for w in ('clear', 'light fog', 'dense fog', 'snow')}}; OUT['pictures'] = {w: len(k) for w, k in GR.items()}
        print(json.dumps({k: OUT[k] for k in ('gain', 'passed', 'pictures')}, indent=1)); json.dump(OUT, open(os.path.join(FOUND, 'next_car_2.json'), 'w'), indent=1)
