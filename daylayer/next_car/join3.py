"""What does the taught thermal detector bring? Rules: RULES_TEACH.md. Same joining, same weights part (30 % of the learning recordings), with and without the new detector.
usage: python join3.py <fog_night> <found> <lists> <lens> <cache> <seconds>"""
import sys, os, json, time, pickle, zipfile, numpy as np, concurrent.futures as cf; from fog import *; import count as Q, join2 as J
ROOT, FOUND, LI, LENS, CACHE, SEC = sys.argv[1:7]; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'teacher')); import teach
cv2.setNumThreads(1); t0 = time.time(); A = Data(ROOT, FOUND, LI); G = Geometry(*json.load(open(LENS))); Q.SIDE_['t'] = G.side; TK, BK = teach.split(A); TEK = [k for k in A.keys if A.when[k] != 'learn']; KS = BK + TEK
M = {}; [M.update(pickle.load(open(os.path.join(CACHE, f), 'rb'))) for f in os.listdir(CACHE) if f.endswith('.pkl')]
def read(names):
    J.NAMES = names; d = CACHE + '3_' + '_'.join(names); os.makedirs(d, exist_ok=True); O = {}
    for i in range(0, len(KS), 100):
        f = os.path.join(d, f'{i}.pkl')
        if not os.path.exists(f):
            if time.time() - t0 > float(SEC): print(names, i, 'of', len(KS), 'read'); sys.exit()
            with cf.ThreadPoolExecutor(4) as x: o = dict(zip(KS[i:i + 100], x.map(lambda k: J.candidates(A, G, k), KS[i:i + 100])))
            pickle.dump(o, open(f + '.part', 'wb')); os.replace(f + '.part', f)
        O.update(pickle.load(open(f, 'rb')))
    return O
OLD, NEW = ('old', 'rain'), ('old', 'rain', 'new'); CO, CN = read(OLD), read(NEW); print('ready', flush=True)
CC = {k: [{**{a: b for a, b in c.items() if a not in OLD}, 'b': c['m'], 'both': 0., 'heat': 0., 'sd': 3.} for c in v if 'c' in c] for k, v in CO.items()}      # control: no thermal find at all
ALL = ('cam', 'light', 'radar'); V = [('thermal only, before', OLD, CO, ()), ('thermal only, taught', NEW, CN, ()), ('control, no thermal', OLD, CC, ALL), ('everything, before', OLD, CO, ALL), ('everything, taught', NEW, CN, ALL)]
TE = {k: M[k] for k in TEK}; BA = {k: M[k] for k in BK}; n = len(TE); WE = ('clear', 'light fog', 'dense fog', 'snow'); L = zipfile.ZipFile(os.path.join(ROOT, 'small', 'labeltool_labels.zip')); city = {k: bool(json.loads(L.read(f'labeltool_labels/{k}.json'))['meta'].get('infrastructure', {}).get('in_city')) for k in TEK}
br = {k: CO[k][0]['all'] if CO[k] else None for k in KS}; q1 = float(np.percentile([br[k] for k in BK if br[k] is not None], 33)); GR = {w: [k for k in TEK if A.when[k] == w] for w in WE}; GR.update({'city': [k for k in TEK if city[k]], 'outside the city': [k for k in TEK if not city[k]], 'darkest pictures': [k for k in TEK if br[k] is not None and br[k] < q1]})
rec = sorted({k[:19] for k in BK}); fold = {r: i % 5 for i, r in enumerate(np.random.default_rng(0).permutation(rec).tolist())}; OUT = {}; HOLD = {}; FI = {}
def report(nm, P, W, tl):
    t = Q.limit(W, n); HOLD[nm] = (P, W, t); o = dict(all=Q.share(P, t)); o.update({a: Q.share([p for p in P if lo <= p[1] < hi], t) for a, lo, hi in (('0-15 m', 0, 15), ('15-30 m', 15, 30), ('30-60 m', 30, 61))})
    for w, ks in GR.items(): s = set(ks); o[w] = Q.share([p for p in P if p[0] in s], Q.limit([x for x in W if x[1] in s], len(ks)))
    o['real car: people found, false alarms per picture'] = [Q.share(P, tl)[0], round(float(sum(x[0] > tl for x in W)) / n, 3)]; OUT[nm] = o; print(nm.ljust(22), o, flush=True)
cam = lambda K: Q.count(K, {k: [[q, b] for q, b, i in M[k]['cam'] if i] for k in K}, 'c'); report('normal camera alone', *cam(TE), Q.limit(cam(BA)[1], len(BA)))
for nm, names, C, use in V:
    J.NAMES = names; F = {}
    for i in range(5): F.update(J.judge(J.learn(M, C, [k for k in BK if fold[k[:19]] != i], use, G), C, [k for k in BK if fold[k[:19]] == i], use))
    P, W = J.count(BA, C, F, G); tl = Q.limit(W, len(BA)); back = Q.share(P, tl); FI[nm] = J.judge(J.learn(M, C, BK, use, G), C, TEK, use); report(nm, *J.count(TE, C, FI[nm], G), tl); OUT[nm]['on the kept-back learning pictures'] = back; print('   kept-back learning pictures', back)
rg = np.random.default_rng(2); other = {}
for w in WE:
    by = [k for k in GR[w] if M[k]['L']]
    for k in by: o_ = [x for x in (by[i] for i in rg.integers(0, len(by), 20)) if x[:19] != k[:19]]; other[k] = o_[0] if o_ else k
X = {k: dict(M[k], L=M[o]['L']) for k, o in other.items()}; OUT['found by luck'] = {}
for nm, names, C, use in V: J.NAMES = names; OUT['found by luck'][nm] = Q.share(J.count(X, C, FI[nm], G)[0], HOLD[nm][2])[0]
R = sorted({k[:19] for k in TEK}); ix = {r: i for i, r in enumerate(R)}; npic = np.bincount([ix[k[:19]] for k in TEK], minlength=len(R)); g = np.random.default_rng(1)
tab = lambda nm: (np.array([ix[p[0][:19]] for p in HOLD[nm][0]]), np.array([p[2] for p in HOLD[nm][0]]), np.array([ix[x[1][:19]] for x in HOLD[nm][1]]), np.array([x[0] for x in HOLD[nm][1]]))
def drawn(B, w): pr, pv, qr, qv = B; o = np.argsort(-qv); c = np.cumsum(w[qr[o]]); t = qv[o][min(np.searchsorted(c, Q.RATE * (w * npic).sum()), len(o) - 1)]; return (w[pr] * (pv > t)).sum() / w[pr].sum()
OUT['gain'] = {}
for a, b in (('thermal only, taught', 'thermal only, before'), ('everything, taught', 'everything, before'), ('everything, taught', 'control, no thermal'), ('everything, taught', 'normal camera alone')):
    ta, tb = tab(a), tab(b); d = [drawn(ta, w) - drawn(tb, w) for w in (np.bincount(g.integers(0, len(R), len(R)), minlength=len(R)) for _ in range(1000))]; OUT['gain'][f'{a} minus {b}'] = [round(OUT[a]['all'][0] - OUT[b]['all'][0], 1), [round(100 * float(v), 1) for v in np.percentile(d, [5, 95])]]
E_, B_ = OUT['everything, taught'], OUT['everything, before']; gg = OUT['gain']['everything, taught minus everything, before']; OUT['passed'] = {'1 thermal alone at least 10 points more': bool(OUT['gain']['thermal only, taught minus thermal only, before'][0] >= 10), '2 everything better, not by chance': bool(gg[0] > 0 and gg[1][0] > 0), '3 no weather more than 1 point worse': {w: bool(E_[w][0] - B_[w][0] >= -1) for w in WE}}
print(json.dumps({k: OUT[k] for k in ('found by luck', 'gain', 'passed')}, indent=1)); json.dump(OUT, open(os.path.join(FOUND, 'next_car_3.json'), 'w'), indent=1)
