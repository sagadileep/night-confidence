"""temporary memory: one place on the road for each person, forgotten as soon as the thermal camera sees that nobody is there"""
import numpy as np
from joined import PH
KEEP, EMPTY = 3., .5


def same(X, Y, car):
    a, b = X - car, Y - car; ra, rb = np.linalg.norm(a), np.linalg.norm(b); r = min(ra, rb)
    if r < 3: return np.linalg.norm(X - Y) < 1.5
    return a @ b > 0 and abs(a[0] * b[1] - a[1] * b[0]) / max(ra, rb) < 1 + .03 * r and max(ra, rb) / r < 1.5


class Memory:
    def __init__(s, d): s.d, s.TR, s.n = d, [], 0
    def step(s, k, finds):
        """finds: thermal box, radar distance or 0, memory's own guess or not. Returns (id, box) of what is seen now"""
        d = s.d; W = d.pose[k]; s.W, s.Wi, s.car, t = W, np.linalg.inv(W), W[:2, 3], d.t[k]; vis = []
        for x in finds:
            b, rz, guess = x[2:6], x[6], x[7]; edge = b[0] < 3 or b[2] > 477; z = rz or d.Kt[1, 1] * PH / (b[3] - b[1]); X = (W @ np.append(d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z), 1))[:2]; q = X - s.car; r = np.linalg.norm(q)
            m = min((m for m in s.TR if m['k'] != k and same(m['X'], X, s.car)), key=lambda m: np.linalg.norm(m['X'] - X), default=None)
            if m is None:
                if edge or guess: continue
                s.n += 1; m = dict(id=s.n, X=X, O=[], n=0, t=t, seen=t); s.TR.append(m)
            m['k'] = k; m['seen'] = t; vis.append((m['id'], b, x[0]))
            if edge or guess: continue
            m['t'] = t; m['n'] += 1; m['O'] = (m['O'] + [(k, X, np.arctan2(q[1], q[0]), r, 1 / (.05 if rz else .12) ** 2)])[-12:]; I, v = np.zeros((2, 2)), np.zeros(2)
            for kk, Y, a, rr, w in m['O']:                      # along the line of sight uncertain, across it sharp
                e, f = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)]); A = (np.outer(e, e) * w / rr ** 2 + np.outer(f, f) / (.01 * rr + .3) ** 2) * .85 ** (k - kk); I += A; v += A @ Y
            m['X'] = np.linalg.solve(I, v)
        s.TR.sort(key=lambda m: (-m['seen'], -m['n'])); K = []
        for m in s.TR:                                           # copies of one person
            if not any(same(m['X'], o['X'], s.car) and not (m['k'] == k and o['k'] == k) for o in K): K.append(m)
        s.TR = [m for m in K if t - m['t'] <= KEEP and not (t - m['seen'] > EMPTY and s.inside(m))]
        return vis
    def local(s, m): return (s.Wi @ np.array([*m['X'], s.W[2, 3], 1]))[:2]
    def inside(s, m):
        X = s.local(m); return X[0] > 2 and 12 < s.d.proj(np.append(X, -.8))[0] < 468
