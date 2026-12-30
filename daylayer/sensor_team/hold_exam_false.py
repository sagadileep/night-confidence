"""Part A of the hold exam: false finds on 23 night drives that were never judged, all sensors, without the second heat detector. Rules: RULES_HOLD_EXAM.md
usage: python hold_exam_false.py <data> <ten> <exam finds> <laser> <cache> <new data> <new finds> <new laser> <drives.json>"""
import sys, os, json, pickle, collections, numpy as np
ND, NF, NL, NW = sys.argv[6:10]; sys.argv = sys.argv[:6]; DSO = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import team as TM; J = TM.J; NEW = json.load(open(NW))['all']; OLDD = list(TM.DR); f = os.path.join(TM.CA, 'exam_a.pkl'); rd = lambda q, e=None: json.load(open(os.path.join(q, e + '.json')))
class Empty(dict):
    def __missing__(s, k): return []
def finds(DR, sets, root):
    J.ROOT = root; D, O = {}, {}
    for n in DR:
        D[n] = TM.Drive(n); D[n].full(); O[n] = TM.candidates(D[n], sets(n))
        for o in O[n]: o['im'] = o['im'].astype(np.uint8); o['R'] = {k: v.astype(np.float32) if isinstance(v, np.ndarray) else v for k, v in o['R'].items()}
        print(n, flush=True)
    return D, O
if __name__ == '__main__':
    J.WIDE = False; do, dn, nw = [{'old': rd(q, 'old'), 'cam': rd(q, 'cam'), 'rain': Empty()} for q in (sys.argv[2], sys.argv[3], NF)]
    D, O = finds(OLDD, lambda n: do if n in J.T else dn, DSO); D2, O2 = finds(NEW, lambda n: nw, ND); D.update(D2); O.update(O2); night = TM.night; feat, truth = TM.feat, TM.truth
    Fv = {n: [[feat(c, ('memory',)) for c in o['C']] for o in O[n]] for n in D}; Y = {n: [[truth(D[n], k, c) for c in O[n][k]['C']] for k in range(0, D[n].n, 3)] for n in OLDD}; M = {}; las = TM.LAS
    for g in sorted({night(n) for n in D}):                                   # weights only ever from the old drives, never from the same night
        X, y = [], []
        for n in OLDD:
            if night(n) != g:
                for i, t in enumerate(Y[n]): X += [a for a, b in zip(Fv[n][3 * i], t) if b is not None]; y += [b for b in t if b is not None]
        m = TM.fit(X, y)
        for n in D:
            if night(n) != g: continue
            q = TM.memory(D[n], O[n], [m.decision_function(np.array(a)).tolist() if a else [] for a in Fv[n]]); TM.LAS = las if n in OLDD else NL
            for k in range(0, D[n].n, 3):
                P = TM.cloud(D[n], k); v, S = TM.road(P), TM.spacing(P)
                for c in q[k]: c.update(TM.laser(D[n], c, P, v, S)); c['y'] = truth(D[n], k, c)
                M[f'{n}/{k}'] = q[k]
    ALL = (TM.HEAT, TM.RADAR, TM.LASER, TM.CAM); old = lambda k: k.rsplit('/', 1)[0] in OLDD; S = {}
    for g in sorted({night(k) for k in M}):
        L = [c for k, C in M.items() if old(k) and night(k) != g for c in C if c['y'] is not None]; m = TM.fit([TM.row(c, ALL) for c in L], [c['y'] for c in L])
        for k, C in M.items():
            if night(k) == g: S[k] = m.decision_function(np.array([TM.row(c, ALL) for c in C])).tolist() if C else []
    R = TM.merge(M, S); A = {n: {k: D[n].F[k]['annos'] for k in range(0, D[n].n, 3)} for n in D}; Q = [tuple(x) for x in json.load(open(HERE + '/people_without_label.json'))]
    # laser finds
    sys.path.insert(0, HERE + '/../stop_in_time'); src = open(HERE + '/../stop_in_time/mistakes.py').read(); G = globals(); i = src.index('def measure'); j = src.find('\ndef ', i + 5); j2 = src.find('\nif __name__', i); e = min(x for x in (j, j2, len(src)) if x > 0); exec('import cv2\n' + src[i:e], G); exec(open(HERE + '/laser_finds.py').read(), G); LTa = {}
    for group, root, lz, cams in ((OLDD, DSO, las, {**do['cam'], **dn['cam']}), (NEW, ND, NL, nw['cam'])): J.ROOT = root; TM.LAS = lz; TM.DR = group; LTa.update(collect(cams))
    keep = {k: c for k, C in LTa.items() for c in [[(z['y'], z) for z in C]]}; SL = {}
    for g in sorted({night(k) for k in LTa}):                                 # weigh() learns from all other nights: hide the labels of the new drives
        for k, C in LTa.items():
            for z in C:
                if not old(k): z['y'] = None
        TM.NI = [g]; SL.update({k: v for k, v in weigh(LTa).items()})
    R = together(R, LTa, SL); exec(open(HERE + '/hold.py').read(), G); V = {'now': R, 'hold 1 s with a weak find': hold(R, D, OLDD + NEW, 1., False)}; exec(open(HERE + '/light.py').read(), G); out = {}
    for v, r in V.items():
        a, b, n = lit_count({k: x for k, x in r.items() if old(k)}); t = {'strict': TM.limit(b, n, .01), 'loose': TM.limit(b, n, .1)}; a2, b2, n2 = lit_count({k: x for k, x in r.items() if not old(k)})
        out[v] = {'pictures': n2, **{nm: {'old drives, people': round(100 * float(np.mean([y[2] > x for y in a])), 1), 'new drives, false finds': int(sum(z[0] > x for z in b2)), 'per 100 pictures': round(100 * sum(z[0] > x for z in b2) / n2, 2), 'new drives, moments of the one person': [int(sum(y[2] > x for y in a2)), len(a2)]} for nm, x in t.items()}}; out[v]['list'] = [[round(float(z[0] - t['loose']), 2), z[1], z[2]] for z in b2 if z[0] > t['loose']]
    pickle.dump((V, out), open(f, 'wb')); json.dump({v: {k: x for k, x in o.items() if k != 'list'} for v, o in out.items()}, open(HERE + '/hold_exam_false_result.json', 'w'), indent=1); print(json.dumps({v: {k: x for k, x in o.items() if k != 'list'} for v, o in out.items()}, indent=1))
