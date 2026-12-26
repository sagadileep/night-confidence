"""the one try on the ten drives. Rules: RULES.md. usage: python final.py <data> <ten> <exam> <cache>"""
from develop import *; import system2 as S, joined as J; S.ZOOM = False
E, N, D, O = load(CA, TEN, EX); TT = list(T); do = {k: json.load(open(os.path.join(TEN, k + '.json'))) for k in ('old', 'rain', 'cam')}; dn = {k: json.load(open(os.path.join(EX, k + '.json'))) for k in ('old', 'rain', 'cam')}
def old_again():
    """the old system with the same additional drives"""
    use = ('cam', 'radar', 'memory'); Q = {n: J.candidates(D[n], do if n in TT else dn) for n in TT + N}; G = lambda c: J.feat(c, use) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]; R = {}
    tab = {n: [(J.feat(c, use), b) for k in range(0, D[n].n, 3) for c in Q[n][k]['C'] for b in [truth(D[n], k, c)] if b is not None] for n in Q}
    for s in TT:
        L = [n for n in Q if n != s]; m1 = J.fit([a for n in L for a, _ in tab[n]], [b for n in L for _, b in tab[n]]); P = lambda n: [m1.decision_function(np.array([J.feat(c, use) for c in o['C']])).tolist() if o['C'] else [] for o in Q[n]]; M = {n: J.memory(D[n], Q[n], P(n)) for n in Q}; X, y = [], []
        for n in L:
            for k in range(0, D[n].n, 3):
                for c in M[n][k]:
                    b = truth(D[n], k, c)
                    if b is not None: X.append(G(c)); y.append(b)
        m2 = J.fit(X, y)
        for k in range(0, D[s].n, 3):
            C = M[s][k]; q = m2.decision_function(np.array([G(c) for c in C])) if C else []; K = []
            for x in sorted([[float(1 / (1 + np.exp(-v))), 0, *c['b']] for v, c in zip(q, C)], key=lambda x: -x[0]):
                if all(iou(x[2:6], a[2:6]) < .5 for a in K): K.append(x)
            R[f'{s}/{k}'] = K
    return R
def new(strip=None, **kw):
    R = {}
    OO = O if not strip else {n: [dict(C=[strip(dict(c)) for c in o['C'] if strip(dict(c))], S=o['S']) for o in O[n]] for n in O}
    for s in TT: R.update(System(D, OO, [n for n in TT + N if n != s], **kw).run(D[s], OO[s]))
    return R
def nocam(c):
    if not any(n in c for n in S.TH): return None
    c.pop('cam', None); c.pop('c', None); c['both'] = 0.; c['incar'] = 0.; return c
def noth(c):
    if 'c' not in c: return None
    [c.pop(n, None) for n in S.TH]; c['b'] = c['m']; c['both'] = 0.; c['heat'] = 0.; return c
def norad(c): c.update(nr=0, nm=0, pw=2., rz=0.); return c
def rows(R):
    """people (drive, distance, strength) and false alarms, same scoring as J.score"""
    G, F, n = count(J.clean({k: [x[:6] for x in v] for k, v in R.items()}), TT, D); return G, F, n
if __name__ == '__main__':
    old = json.load(open(os.path.join(HERE, '..', 'joined', 'results', 'joined_thermal_picture.json'))); A = {'old system (published)': old, 'old system, more drives': old_again(), 'SYSTEM 2': new(), 'system 2 without memory': new(mem=False), 'system 2 without light': new(light=False), 'system 2 without camera': new(nocam, light=False), 'system 2 without radar': new(norad), 'system 2 without thermal': new(noth)}; OUT = {}; H_ = {}
    for nm, R in A.items():
        v = J.score(J.clean({k: [x[:6] for x in q] for k, q in R.items()}), D, True); G, F, n = rows(R); H_[nm] = (G, F, n); o = {a: v[a] for a in ('all', 'rain', 'dry', '0-15 m', '15-30 m', '30-60 m', 'drives', 'threshold')}
        for r in (.05, .03): t = F[int(r * n)][0]; o[f'{round(r * 100)} in 100'] = round(float(np.mean([g[2] > t for g in G])), 3)
        OUT[nm] = o; print(nm.ljust(28), {a: (b[0] if isinstance(b, list) else b) for a, b in o.items() if a != 'drives'}, o['all'][1], flush=True)
    g = np.random.default_rng(1); per = {nm: {s: ([x[2] for x in G if x[0] == s], [f[0] for f in F if f[1].startswith(s + '/')], sum(k.startswith(s + '/') for k in A[nm])) for s in TT} for nm, (G, F, n) in H_.items()}
    def rate(p, ds): P = np.concatenate([p[s][0] for s in ds]); F = np.sort(np.concatenate([p[s][1] for s in ds]))[::-1]; n = sum(p[s][2] for s in ds); return float((P > F[min(int(.1 * n), len(F) - 1)]).mean())
    for b in ('old system (published)', 'old system, more drives'): d = [rate(per['SYSTEM 2'], ds) - rate(per[b], ds) for ds in (list(g.choice(TT, 10)) for _ in range(2000))]; OUT['gain over ' + b] = [round(100 * (OUT['SYSTEM 2']['all'][0] - OUT[b]['all'][0]), 1), [round(100 * float(v), 1) for v in np.percentile(d, [5, 95])]]; print('gain over', b, OUT['gain over ' + b])
    a, b, c = OUT['SYSTEM 2'], OUT['old system (published)'], OUT['old system, more drives']; OUT['takes over'] = bool(a['all'][0] > max(b['all'][0], c['all'][0]) and a['rain'][0] >= b['rain'][0] - .01 and a['dry'][0] >= b['dry'][0] - .01); print('takes over:', OUT['takes over']); print({s[-14:]: (b['drives'][s], a['drives'][s][0]) for s in TT})
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True); json.dump(OUT, open(os.path.join(HERE, 'results', 'ten_drives.json'), 'w'), indent=1); json.dump(A['SYSTEM 2'], open(os.path.join(HERE, 'results', 'finds.json'), 'w'))
