"""Animals: found in the heat picture, a place on the road, and the light. Rules: ../animals/RULES.md. Past pictures only"""
import numpy as np
from brain import GROUND, iou; from evidence import Evidence; import flat
TALL = 1.1; SIDE, RUN, FAR = 1.5, 8., 20.       # metres tall when nothing better is known; half our lane, how fast it may run at us (m/s), never further beside than this


class Light:
    """the same for the screen as way.Judge. We do not guess from how it moves: deer near a road run without warning"""
    def __init__(s): s.light = False
    def step(s, way, X, ok, stands=True):
        """far away the light needs the proof that something stands there and does not lie flat like paint. Near by it always comes"""
        e, a = [float(q[0]) for q in way.beside([X])]; s.beside = e; s.T = a / way.v if way.v > .8 and a > 0 else 99.; s.light = bool(ok and (stands or s.T <= flat.SOON) and way.v > .8 and a > 0 and abs(e) <= min(SIDE + RUN * s.T, FAR)); return s.light


class Animals:
    def __init__(s, d, limit): s.d, s.limit, s.P, s.id, s.last, s.pics = d, limit, [], 90000, None, {}
    def place(s, b, R):
        """how far: from where its feet touch the road, from its size, and from the radar if something stands exactly there"""
        d = s.d; h = max(b[3] - b[1], 3.); zs = d.Kt[1, 1] * TALL / h; u = (b[0] + b[2]) / 2; a, c = d.lift(u, b[3], 1.), d.lift(u, b[3], 2.); q = c - a; zg = 1 + (GROUND - a[2]) / q[2] if q[2] < -.02 else None; z = zs if zg is None or not .5 < zg / zs < 2. else np.exp((.65 * np.log(zg) + .35 * np.log(zs)))
        if R is not None:
            e = .01 * d.Kt[0, 0]; m = (R['u'] > b[0] - e) & (R['u'] < b[2] + e) & (R['v'] > b[1] - h) & (R['v'] < b[3] + h) & (R['z'] > .7 * z) & (R['z'] < 1.4 * z)
            if m.sum() >= 3: z = .5 * z + .5 * float(np.median(R['z'][m]))
            nr = int(m.sum())
        else: nr = 0
        return d.lift(u, (b[1] + b[3]) / 2, z), z, nr
    def ofcar(s, b, cam):
        """warm underside, wheel or lamp of a vehicle that the normal camera sees"""
        d = s.d; z = max(d.Kt[1, 1] * TALL / max(b[3] - b[1], 3.), 6.); u, v, _ = d.proj(d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z), 'c'); return any(c > 1 and q >= .3 and B[0] - .1 * (B[2] - B[0]) < u < B[2] + .1 * (B[2] - B[0]) and B[1] - .1 * (B[3] - B[1]) < v < B[3] + .3 * (B[3] - B[1]) and (B[3] - B[1]) * d.Kt[1, 1] / d.Kc[1, 1] > .7 * (b[3] - b[1]) for q, c, *B in cam)
    def size(s, b):
        """how tall it would be if it stands on the road here. A lamp or a sign gives nonsense"""
        d = s.d; u = (b[0] + b[2]) / 2; a, c = d.lift(u, b[3], 1.), d.lift(u, b[3], 2.); q = c - a
        if q[2] > -.02: return None
        z = 1 + (GROUND - a[2]) / q[2]; return (b[3] - b[1]) * z / d.Kt[1, 1]
    def real(s, b, cam): t = s.size(b); return b[3] > s.d.proj(np.array([60., 0, GROUND]))[1] - 12 and (t is None or .25 < t < 2.6) and not s.ofcar(b, cam)
    def step(s, k, dets, R, finds, cam=(), th=None):
        """dets: strength, class, box in the heat picture. finds: what the system says about people: whoever is clearly a person stays a person"""
        d = s.d
        if th is not None: s.pics[k] = th; [s.pics.pop(j) for j in [j for j in s.pics if j < k - flat.FAR_BACK]]
        W = d.pose[k]; Wi = np.linalg.inv(W); dt = d.t[k] - d.t[s.last] if s.last is not None else .1; s.last = k; loc = lambda X: (Wi @ np.append(X, 1))[:3]; used = set(); D = [(q, b) for q, c, *b in dets if q >= .06 and s.real(b, cam) and not any(iou(b, a['b']) > .35 and a['s'] > max(q, d.m['limit']) for a in finds)]
        for t in s.P: X = loc(t['X']); t['u'] = d.proj(X)[0] if X[0] > 1 else -999.; t['hit'] = None
        for e, i, j in sorted((abs(t['u'] - (b[0] + b[2]) / 2), i, j) for i, t in enumerate(s.P) for j, (q, b) in enumerate(D)):
            t, (q, b) = s.P[i], D[j]
            if t['hit'] or j in used or e > 10 + .6 * (b[2] - b[0]) + 8 * t['age'] / .1 * .3: continue
            X, z, nr = s.place(b, R)
            if not .5 < z / t['z'] < 2.: continue
            used.add(j); t['hit'] = dict(b=b, s=q, animal=q, nr=nr, nm=0, mem=0., move=None, z=z); N = (W @ np.append(X, 1))[:3]; t['X'] = t['X'] + (.4 if t['n'] > 3 else .6) * (N - t['X']); t['n'] += 1; t['ev'].step(q)
        for j, (q, b) in enumerate(D):
            if j in used or q < .1: continue
            X, z, nr = s.place(b, R)
            if not 3 < z < 90: continue
            s.id += 1; s.P.append(dict(id=s.id, X=(W @ np.append(X, 1))[:3], z=z, n=1, age=0., first=k, ev=Evidence(), firm=False, u=(b[0] + b[2]) / 2, hit=dict(b=b, s=q, animal=q, nr=nr, nm=0, mem=0., move=None, z=z))); s.P[-1]['ev'].step(q); s.P[-1]['new'] = True
        K = []
        for t in s.P:
            if t['hit'] is None: t['age'] += dt
            else: t['age'] = 0.
            X = loc(t['X']); t['z'] = max(float(d.proj(X)[2]), 1.); inside = X[0] > 2 and 12 < t['u'] < 468
            if t['hit'] is None and inside: t['ev'].step(None)
            t['firm'] = t['ev'].on
            if t['hit'] is not None and th is not None and not t.get('stands'): t['up'] = flat.step(t.get('up', 0.), d, k, t['hit']['b'], s.pics); t['stands'] = t['up'] <= -flat.PROOF
            if t['age'] <= (3. if t['firm'] and not inside else .6 if t['firm'] else .25): K.append(t)
        s.P = K; return [dict(id=t['id'], X=loc(t['X'])[:2], n=max(t['n'], 4) if t['firm'] else 1, age=t['age'], a=t['hit'], ride=0., first=t['first'], animal=True, stands=bool(t.get('stands')) or not s.pics) for t in s.P if t['firm']]
