"""Laser things of human size with a little warmth become finds too. Rules: RULES_LASER_FINDS.md. Exec'd with TM (team), D, A, Q, lit_count, measure in memory."""
import json, os, pickle, collections, numpy as np, cv2
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
def things(P, v):
    """groups of laser points on a 15 cm grid seen from above, 1.0 to 2.1 m tall, less than 1.3 m wide and deep"""
    up = P[:, 5] - P[:, 3:5] @ v[:2] - v[2]; k = (up > .25) & (up < 4) & (P[:, 3] > 3) & (P[:, 3] < 62) & (abs(P[:, 4]) < 25); X = P[k]; up = up[k]
    if len(X) < 5: return []
    c = np.floor(np.c_[X[:, 3] / .15, (X[:, 4] + 25) / .15]).astype(int); G = np.zeros((420, 340), np.uint8); G[c[:, 0], c[:, 1]] = 1; l, _ = ndimage.label(cv2.dilate(G, np.ones((3, 3), np.uint8)), np.ones((3, 3))); L = l[c[:, 0], c[:, 1]]; od = np.argsort(L); o = []
    for ix in np.split(od, np.flatnonzero(np.diff(L[od])) + 1):
        if len(ix) < 4: continue
        q = X[ix]; h = float(up[ix].max()); w = float(np.ptp(q[:, 4])); dp = float(np.ptp(q[:, 3]))
        if 1. < h < 2.1 and w < 1.3 and dp < 1.3: o.append(dict(x=float(np.median(q[:, 3])), side=float(np.median(q[:, 4])), H=h, W=w, dp=dp, n=len(ix)))
    return o
def collect(cam):
    """cam: finds of the normal camera"""
    OUT = {}
    for s in TM.DR:
        d = D[s]; past = []
        for k in range(0, d.n, 3):
            P = TM.cloud(d, k); v = TM.road(P); I = cv2.imread(os.path.join(TM.J.ROOT, d.F[k]['sensor']['thermal_left_path']), 0).astype(np.float32); T = things(P, v); R = d.radar(k) if T else None; det = cam[f'{s}/{k}']; car = [[q, b] for q, c, *b in det if c > 1 and q >= .3]; per = [[q, d.cam2th(b)] for q, c, *b in det if c in (0, 1) and q >= .05]; sd = float(np.log(I[100:300].std() + 1)); o = []; now = []
            for t in T:
                W = (d.pose[k] @ np.array([t['x'], t['side'], 0, 1.]))[:3]; now.append(W); g = v[0] * t['x'] + v[1] * t['side'] + v[2]; u0, v0, z = d.proj(np.array([t['x'], t['side'], g + t['H']])); u1, v1, _ = d.proj(np.array([t['x'], t['side'], g])); hh = v1 - v0
                if hh < 6 or not 0 < u1 < 480: continue
                b = [float(u1 - .22 * hh), float(v0), float(u1 + .22 * hh), float(v1)]; m = measure(I, b, (0, 0))
                if m[2] < 10: continue
                c = dict(t, b=b, f=m); TM.J.sensors(d, c, R, I, sd, car); c['z'] = float(z); c['cam'] = max([q for q, B in per if TM.iou(B, b) > .3], default=0.); at, seen, mv = W, 0, []
                for q, (kk, L) in enumerate(reversed(past[-3:])):      # the same thing in the last looks: at most 3 m/s
                    if not L: break
                    e = [np.hypot(*(w - at)[:2]) for w in L]; j = int(np.argmin(e))
                    if e[j] > 3 * (d.t[k if q == 0 else past[-q][0]] - d.t[kk]) + .15: break
                    seen += 1; mv.append((kk, L[j])); at = L[j]
                c['seen'] = seen; c['speed'] = float(np.hypot(*(W - mv[-1][1])[:2]) / max(d.t[k] - d.t[mv[-1][0]], .1)) if mv else 0.; a = d.F[k]['annos']; e = [np.hypot(t['x'] - G[0], t['side'] - G[1]) for nm, G in zip(a['name'], a['gt_boxes_livox']) if str(nm) in ('Pedestrian', 'Bike')]; c['y'] = 1 if e and min(e) < .8 else None if (e and min(e) < 1.5) or any(K == f'{s}/{k}' and TM.iou(b, B) > .2 for K, B in Q) else 0; o.append(c)
            OUT[f'{s}/{k}'] = o; past.append((k, now))
    return OUT
def lrow(c):
    f = c['f']; g = lambda v: float(np.sign(v) * np.log1p(abs(v) / 8)); r = float(np.hypot(c['x'], c['side']))
    return [c['H'], abs(c['H'] - 1.7), c['W'], abs(c['W'] - .5), c['dp'], float(np.log(c['n'] * r * r / 1000)), float(np.log(r)), g(f[1]), g(f[2]), f[3], f[4], f[5], np.clip(f[6], -3, 3), f[8], float(np.log(f[10] + .02)), np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], TM.J.lg(c['cam']), c['incar'], c['vis'], c['seen'], min(c['speed'], 4.), float(.4 < c['speed'] < 3 and c['seen'] > 1)]
def weigh(L):
    S = {}; od = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    for g in TM.NI:
        q = [c for k, C in L.items() if TM.night(k) != g for c in C if c['y'] is not None]; X, y = np.array([lrow(c) for c in q], float), np.array([c['y'] for c in q]); mu, sd = X.mean(0), X.std(0) + 1e-6; a = LogisticRegression(C=.3, max_iter=4000).fit((X - mu) / sd, y); T = [HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_leaf_nodes=6, min_samples_leaf=20, l2_regularization=5., max_features=.5, random_state=i).fit(X, y) for i in range(3)]
        for k, C in L.items():
            if TM.night(k) == g: Z = np.array([lrow(c) for c in C], float); S[k] = (.5 * od(a.predict_proba((Z - mu) / sd)[:, 1]) + .5 * np.mean([od(t.predict_proba(Z)[:, 1]) for t in T], 0)).tolist() if C else []
    return S
def together(R, L, S):
    """heat finds and laser finds; at the same place the stronger one counts"""
    O = {}
    for k, X in R.items():
        X = [list(x) for x in X]
        for v, c in sorted(((v, i) for i, v in enumerate(S[k])), reverse=True):
            b = L[k][c]['b']; u, h = (b[0] + b[2]) / 2, b[3] - b[1]; j = next((x for x in X if (TM.iou(x[2:6], b) > .3 or abs((x[2] + x[4]) / 2 - u) < .3 * h) and min(x[5], b[3]) - max(x[3], b[1]) > .5 * min(h, x[5] - x[3])), None)
            if j: j[0] = max(j[0], v)
            else: X.append([v, 0, *b])
        O[k] = sorted(X, reverse=True)
    return O
