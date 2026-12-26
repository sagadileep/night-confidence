"""the exam of RULES_WAY.md with the program that runs in the car (way.py). usage: python way_test.py <pie.pkl from pack_pie.py> choose|exam"""
import sys, pickle, collections, numpy as np
from way import *
F, U0 = 1004.6, 960.; SETS = dict(choose=('set01', 'set02', 'set04'), exam=('set03', 'set05', 'set06'))


def drive(d, sign):
    """for every person: k, seconds, distance, car's speed, crossing?, light new, light old, metres ahead"""
    z = d['gy'][:, 2].copy(); st = d['sp'] < .1; z -= np.median(z[st]) if st.sum() > 100 else 0; th = np.cumsum(-np.radians(sign * z) * .1); v = np.convolve(np.pad(d['sp'], 2, 'edge'), np.ones(5) / 5, 'valid'); x, y = np.cumsum(v * np.cos(th)) * .1, np.cumsum(v * np.sin(th)) * .1; w = Way(); K = {}; O = collections.defaultdict(list)
    for k in range(len(v)):
        W = np.eye(4); W[:2, :2] = [[np.cos(th[k]), -np.sin(th[k])], [np.sin(th[k]), np.cos(th[k])]]; W[:2, 3] = x[k], y[k]; w.car(k * .1, W)
        for i, x0, y0, x1, y1, cr, ac, oc in d['P'].get(k, ()):
            h = y1 - y0
            if y1 > 1072 or h < 20 or oc == 'full': continue
            Z = 1.7 * F / h; X = np.array([Z, -(((x0 + x1) / 2) - U0) / F * Z]); r = float(np.hypot(*X)); j = K.setdefault(i, Judge()).see(k * .1, (W @ np.array([*X, 0, 1.]))[:2]); on = j.step(w, X); O[i].append((k, j.T, r, w.v, cr == 'crossing', on, r / max(w.v, .5) < 5.5 and w.v > .8, seen_from(w, X, (0, 0))['ahead']))
    return {i: np.array(r, float) for i, r in O.items()}


if __name__ == '__main__':
    D = pickle.load(open(sys.argv[1], 'rb')); P, N = [], []
    for v, d in D.items():
        if v[:5] not in SETS[sys.argv[2]]: continue
        for i, r in drive(d, -1 if v[:5] in ('set01', 'set02') else 1).items():
            go = r[(r[:, 3] > 2) & (r[:, 7] > 1) & (r[:, 1] < 5.5)]
            if len(go) < 3: continue
            c = go[go[:, 4] > 0]
            if len(c) >= 3: P.append((v, i, r, c[0, 0]))
            elif not (r[:, 4] > 0).any() and d['A'].get(i, {}).get('crossing') != '1': N.append((v, i, r))
    print(sys.argv[2], len({q[0] for q in P + N}), 'videos,', len(P), 'people in our way,', len(N), 'not')
    for name, c in (('old rule', 6), ('new rule', 5)):
        lit = ok = 0; left = []; late = []
        for v, i, r, k in P:
            o = np.flatnonzero(r[:, c] > 0)
            if not len(o): late.append((v, i, 'never')); continue
            q = r[o[0]]; lit += 1; left.append(q[1]); g = q[1] >= 2.5 or q[0] <= k + 5; ok += g; g or late.append((v, i, f'{q[1]:.1f} s before'))
        b = [r[:, c] > 0 for *_, r in N]; a = [(r[:, 1] < 5.5) & (r[:, 3] > .8) for *_, r in N]; print(f'{name}: light for {lit}, in time {ok} of {len(P)} ({100 * ok / len(P):.0f} %), usually {np.median(left):.1f} s before | for nothing {sum(x.any() for x in b)} of {len(N)} people, {100 * sum(x.sum() for x in b) / sum(x.sum() for x in a):.1f} % of the pictures'); print('   not in time:', late[:40])
