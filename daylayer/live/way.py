"""Can this person get in our way? Past only. Used by live.py, tested by way_test.py, rules: RULES_WAY.md"""
import os, json, numpy as np
J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'way.json'))); TR = [{k: np.array(v) for k, v in t.items()} for t in J['trees']]


class Way:
    """the car's way ahead from its last half second: a circle or a straight line"""
    def __init__(s): s.H = []
    def car(s, t, W):
        """t: seconds, W: the car's place in the world, as it knows it from its wheels"""
        s.H = [h for h in s.H if t - h[0] < .55] + [(t, W[:2, 3].copy(), float(np.arctan2(W[1, 0], W[0, 0])))]; s.W = W; a, b = s.H[0], s.H[-1]; dt = b[0] - a[0]
        if dt < .15: s.v, s.k = 0., 0.; return s
        s.v = float(np.linalg.norm(b[1] - a[1]) / dt); turn = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi; s.k = float(np.clip(turn / dt / s.v, -.15, .15)) if s.v > 1. else 0.; return s
    def beside(s, X):
        """X: places seen from the car. How far beside our way (left is plus), and how many metres until we are there"""
        x, y = np.asarray(X, float).T
        if abs(s.k) < 1e-3: return y - s.k * x * x / 2, x
        r = 1 / s.k; d = np.hypot(x, y - r); a = np.arctan2(x, (r - y) * np.sign(r)); return (abs(r) - d) * np.sign(r), a * abs(r)


class Walk:
    """a person's walking of the last second, in the world. Only believed if it is clearly more than the scatter"""
    def __init__(s): s.H = []
    def see(s, t, X): s.H = [h for h in s.H if t - h[0] < 1.05] + [(t, float(X[0]), float(X[1]))]; return s
    def speed(s):
        H = np.array(s.H)
        if len(H) < 5 or H[-1, 0] - H[0, 0] < .35: return np.zeros(2)
        t = H[:, 0] - H[:, 0].mean(); S = (t ** 2).sum(); V = t @ (H[:, 1:] - H[:, 1:].mean(0)) / S; e = H[:, 1:] - H[:, 1:].mean(0) - t[:, None] * V; sg = np.sqrt((e ** 2).sum(0) / max(len(H) - 2, 1) / S); n = np.linalg.norm(V); u = V / max(n, 1e-6); c = float(np.linalg.norm(sg * u)); return V * float(np.clip((n - 1.5 * c) / max(n, 1e-6), 0, 1)) if n < 8 else V


def seen_from(way, X, V):
    """X: place seen from the car, V: walking in the world. Nine numbers, all in metres and seconds. The car's own speed is not among them: the driver may already be braking for him, and nothing may be learned from that"""
    e, s = [float(q[0]) for q in way.beside([X])]; v = way.W[:2, :2].T @ np.asarray(V, float); T = s / way.v if way.v > .3 and s > 0 else 99.
    tt = np.array([T - .7, T, T + .7]).clip(0, 8); b = way.beside(np.asarray(X, float) + tt[:, None] * v)[0]; m = 0. if b.min() < 0 < b.max() else float(np.abs(b).min()); m = min(m, abs(e)) if T < 1.5 else m; a = min(abs(e), 20.); to = float(np.clip(-np.sign(e) * v[1], -3, 3)); T_ = min(T, 12.); need = max(a - 1.5, 0) / max(T_, .5)
    return dict(T=T, beside=e, ahead=s, x=np.array([T_, min(m, 15.), a, to, np.clip(v[0], -4, 4), way.k * 30, need, to - need, to * T_ - a]))


def chance(x):
    """a score from 0 to 1 for being in our way when we get there. Not a real chance: in teaching, both kinds counted the same"""
    z = J['base']
    for t in TR:
        i = 0
        while not t['e'][i]: i = t['l'][i] if x[t['f'][i]] <= t['c'][i] else t['r'][i]
        z += t['v'][i]
    return float(1 / (1 + np.exp(-z)))


class Judge:
    """one per person: light or quiet mark. Comes on at 0.35, stays on until 0.21. Whoever is already in our way always gets the light"""
    def __init__(s): s.w = Walk(); s.on = False; s.p = 0.
    def see(s, t, place): s.w.see(t, place); return s
    def step(s, way, X, top=5.5):
        q = seen_from(way, X, s.w.speed()); ok = q['T'] < top and way.v > .8 and q['ahead'] > 0; s.p = chance(q['x']) if ok else 0.; s.on = bool(ok and (s.p > J['on'] or (s.on and s.p > J['off']))); s.T, s.beside = q['T'], q['beside']; return s.on or bool(ok and abs(q['beside']) < 1.2 and q['T'] < 3.5)
