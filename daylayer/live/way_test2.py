"""second exam of RULES_WAY.md. usage: python way_test2.py <folders with */*/label.pkl ...>"""
import sys, os, glob, numpy as np
from way import *
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'thermal_rain')); import rain
P, N, M, n, mins = [], [], 0, 0, 0.; TOP = 5.5
for f in sorted(q for a in sys.argv[1:] for q in glob.glob(os.path.join(a, '*', '*', 'label.pkl'))):
    L = rain.Safe(open(f, 'rb')).load()['info']; t = np.array([q['time_stamp'] for q in L]) / 1e9; W = np.array([np.asarray(q['pose'], float) for q in L]); C = W[:, :2, 3]; w, K, O = Way(), {}, {}; n += 1; mins += (t[-1] - t[0]) / 60
    for k, q in enumerate(L):
        w.car(t[k], W[k]); a = q['annos']; B = np.vstack([C[k:], C[-1] + W[-1][:2, 0] * np.arange(1, 81)[:, None]]); S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
        for name, i, b in zip(a['name'], a['obj_ids'], a['gt_boxes_livox']):
            if 'ehicle' in str(name): continue
            X = np.array(b[:2], float); G = (W[k] @ np.array([b[0], b[1], b[2], 1.]))[:2]; key = (str(name), int(i)); on = K.setdefault(key, Judge()).see(t[k], G).step(w, X); D = np.linalg.norm(B - G, axis=1); j = int(D.argmin()); r = float(np.hypot(*X)); O.setdefault(key, []).append((k, S[j] / max(w.v, .1), D[j], w.v, S[j], on, r / max(w.v, .5) < TOP and w.v > .8 and X[0] > 0))
    for i, r in O.items():
        r = np.array(r, float); go = r[(r[:, 3] > 2) & (r[:, 4] > 1) & (r[:, 1] < TOP)]
        if len(go) < 3: continue
        c = go[go[:, 2] < 1.5]; name = '/'.join(f.split('/')[-3:-1])
        if len(c) >= 3: P.append((name, i, r, c[0, 0]))
        elif go[:, 2].min() >= 3: N.append((name, i, r))
        else: M += 1
print(f'{n} drives, {mins:.0f} minutes: {len(P)} people in our way, {len(N)} not, {M} in between')
for nm, c in (('old rule', 6), ('new rule', 5)):
    ok = lit = 0; out = []
    for v, i, r, k in P:
        o = np.flatnonzero(r[:, c] > 0)
        if len(o): q = r[o[0]]; lit += 1; g = q[1] >= 2.5 or q[0] <= k + 5; ok += g; out.append(f'{v[-14:]} {i[0][:4]}{i[1]}: {q[1]:.1f} s before' + ('' if g else '  LATE'))
        else: out.append(f'{v[-14:]} {i[0][:4]}{i[1]}: NEVER')
    b = [r[:, c] > 0 for *_, r in N]; print(f'{nm}: light for {lit}, in time {ok} of {len(P)} | for nothing {sum(x.any() for x in b)} of {len(N)} people, {sum(int(x.sum()) for x in b)} pictures'); print('  ', out)
