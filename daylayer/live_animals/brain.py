"""The current system (daylayer/joined, 86 % on ten dark drives), picture by picture, for live use. numpy and OpenCV only. Same arithmetic as joined.py; check_same.py compares both."""
import os, json, numpy as np, cv2
PH, GROUND = 1.72, -1.75
def lg(q): q = min(max(q, .01), .99); return float(np.log(q / (1 - q)))
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


class Drive:
    """a recorded drive: pictures, radar, where the cameras sit, and the car's own movement"""
    def __init__(s, folder):
        s.dir = folder; m = json.load(open(os.path.join(folder, 'meta.json'))); s.m = m; s.name = m['name']; s.n = len(m['t']); A = lambda k: np.array(m[k], float); s.Kt, s.Kc, s.Lt, s.Lc, s.Rt, s.t = A('Kt'), A('Kc'), A('Lt'), A('Lc'), A('Rt'), A('t'); s.pose = A('pose')
        W = m['weights']; s.m1, s.m2 = [{k: np.array(v) if isinstance(v, list) else v for k, v in q.items()} for q in (W['m1'], W['m2'])]
    def file(s, what, k): return os.path.join(s.dir, what, f'{k:03d}' + ('.npy' if what == 'radar' else s.m['ext'][what]))
    def lift(s, u, v, z, cam='t'): K, L = (s.Kt, s.Lt) if cam == 't' else (s.Kc, s.Lc); q = np.array([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z]); return L[:3, :3].T @ (q - L[:3, 3])
    def proj(s, X, cam='t'): K, L = (s.Kt, s.Lt) if cam == 't' else (s.Kc, s.Lc); q = L[:3, :3] @ X + L[:3, 3]; return q[0] / q[2] * K[0, 0] + K[0, 2], q[1] / q[2] * K[1, 1] + K[1, 2], q[2]
    def cam2th(s, b): z = s.Kc[1, 1] * PH / max(b[3] - b[1], 1); u, v, zt = s.proj(s.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z, 'c')); f = s.Kt[0, 0] / zt * z / s.Kc[0, 0]; w, h = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2; return [u - w, v - h, u + w, v + h]
    def th2cam(s, b, z=None): z = z or s.Kt[1, 1] * PH / max(b[3] - b[1], 2); u, v, zc = s.proj(s.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z), 'c'); f = s.Kc[0, 0] / zc * z / s.Kt[0, 0] / 2; w, h = (b[2] - b[0]) * f, (b[3] - b[1]) * f; return [u - w, v - h, u + w, v + h]
    def height(s, b):
        a, c = s.lift((b[0] + b[2]) / 2, b[3], 1.), s.lift((b[0] + b[2]) / 2, b[3], 2.); d = c - a
        if d[2] > -.015: return None
        z = 1 + (GROUND - a[2]) / d[2]; return (b[3] - b[1]) * z / s.Kt[1, 1], z
    def speed(s, k): a = max(k - 3, 0); b = k if k else 3; return float(np.linalg.norm(s.pose[b][:3, 3] - s.pose[a][:3, 3]) / (s.t[b] - s.t[a]))      # as the car knows it from its wheels
    def radar(s, k):
        r = np.load(s.file('radar', k)); X = r[:, :3].astype(float); D = np.linalg.norm(X, axis=1); ok = D > 2; X, D, vd, pw = X[ok], D[ok], r[ok, 3].astype(float), r[ok, 4].astype(float); A = X[:, :2] / D[:, None]; best = None; g = np.random.default_rng(k)
        for _ in range(80):
            i = g.choice(len(A), 2, replace=False)
            try: v = np.linalg.solve(A[i], vd[i])
            except np.linalg.LinAlgError: continue
            m = abs(A @ v - vd) < .25
            if best is None or m.sum() > best.sum(): best = m
        v = np.linalg.lstsq(A[best], vd[best], rcond=None)[0]; q = X @ s.Rt[:3, :3].T + s.Rt[:3, 3]; z = np.maximum(q[:, 2], .1); o = s.speed(k); w = np.array([0., -o])
        for _ in range(3):                               # for vehicles and the display: supported by the car's own speed
            m = abs(A @ w - vd) < .4 + .05 * o
            if m.sum() < 15: break
            n = np.linalg.lstsq(A[m], vd[m], rcond=None)[0]
            if np.linalg.norm(n - [0., -o]) > .1 * o + .4: break
            w = n
        return dict(u=q[:, 0] / z * s.Kt[0, 0] + s.Kt[0, 2], v=q[:, 1] / z * s.Kt[1, 1] + s.Kt[1, 2], z=q[:, 2], res=vd - A @ v, pw=np.log10(np.maximum(pw, 1) * (D / 20) ** 2), own=vd - A @ w, q=q)


class Joined:
    """thermal, normal camera, radar and memory in one list of finds. Past pictures only"""
    def __init__(s, d): s.d, s.TR, s.last = d, [], None
    def sensors(s, c, R, im, sd, car):
        d = s.d; b = c['b']; w, h = b[2] - b[0], max(b[3] - b[1], 2); z = d.Kt[1, 1] * PH / h; e = .012 * d.Kt[0, 0]; m = (R['u'] > b[0] - e) & (R['u'] < b[2] + e) & (R['v'] > b[1] - .3 * h - e) & (R['v'] < b[3] + .2 * h + e) & (R['z'] > z * .7) & (R['z'] < z * 1.35)
        c['z'] = z; c['nr'] = int(m.sum()); c['nm'] = int((abs(R['res'][m]) > .4).sum()); c['pw'] = float(R['pw'][m].max()) if m.any() else 2.; c['rz'] = float(np.median(R['z'][m])) if m.any() else 0.; mv = m & (abs(R['own']) > .4); c['move'] = float(np.median(R['own'][mv])) if mv.any() else None
        g = d.height(b); c['tall'] = float(np.clip(abs(np.log(g[0] / PH)), 0, 1.5)) if g and g[1] < 60 else .5; x0, y0, x1, y1 = [int(round(v)) for v in b]; p = lambda a: float(a.mean()) if a.size else 0.
        c['heat'] = float(np.clip((p(im[max(y0, 0):y1, max(x0, 0):x1]) - p(im[max(y0, 0):y1, max(int(x0 - w), 0):int(x1 + w)])) / 20, -2, 3)); U, V, _ = d.proj(d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z), 'c'); c['incar'] = max([k for k, B in car if B[0] < U < B[2] and B[1] < V < B[3]], default=0.); c['sd'] = sd; c['vis'] = float(20 < U < 1900)
    def feat(s, c):
        a, b = lg(c.get('old', 0)), lg(c.get('rain', 0)); return [a, b, max(a, b), c['sd'], a * (c['sd'] - 3), b * (c['sd'] - 3), np.log(c['z']), c['tall'], c['heat'], np.log((c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1)), lg(c.get('cam', 0)), c['incar'], c['vis'], np.log1p(c['nr']), np.log1p(c['nm']), c['pw'], float(c['nm'] > 0)]
    @staticmethod
    def judge(m, X): return (np.array(X, float) - m['mean']) / m['scale'] @ m['coef'] + m['b']
    def step(s, k, th, dets, R):
        """th: heat picture. dets: old, rain in the heat picture, cam in the normal picture. Returns finds, strongest first"""
        d = s.d; im = th.astype(np.float32); sd = float(np.log(im[100:300].std() + 1)); cam = [[q, d.cam2th(b)] for q, c, *b in dets['cam'] if c in (0, 1) and q >= .05]; car = [[q, b] for q, c, *b in dets['cam'] if c > 1 and q >= .3]; S = [[q, 'old', b] for q, c, *b in dets['old'] if q >= .03] + [[q, 'rain', b] for q, c, *b in dets['rain'] if q >= .03] + [[q * .8, 'cam', b] for q, b in cam if b[2] > 2 and b[0] < 478]; S.sort(key=lambda x: -x[0]); C = []
        for q, src, b in S:
            m = next((c for c in C if iou(b, c['b']) > (.3 if src == 'cam' else .5)), None); q = q / (.8 if src == 'cam' else 1)
            if m: m[src] = max(m.get(src, 0), q)
            else: C.append({'b': [float(v) for v in b], src: q})
        for c in C: s.sensors(c, R, im, sd, car)
        for c, p in zip(C, s.judge(d.m1, [s.feat(c) for c in C]) if C else []): c['p'] = float(p); c['mem'] = -4.; c['age'] = 0
        W = d.pose[k]; Wi = np.linalg.inv(W); dt = d.t[k] - d.t[s.last] if s.last is not None else .1; s.last = k; TR = s.TR
        for t in TR:
            t['X'] = t['X'] + t['V'] * dt; X = (Wi @ np.append(t['X'], 1))[:3]; t['b'] = None
            if X[0] > 2: u, v, z = d.proj(X); h = d.Kt[1, 1] * PH / z / 2; w = h * t['r']; t['b'] = [u - w, v - h, u + w, v + h]
        world = lambda c: (W @ np.append(d.lift((c['b'][0] + c['b'][2]) / 2, (c['b'][1] + c['b'][3]) / 2, c['z']), 1))[:3]; shape = lambda c: (c['b'][2] - c['b'][0]) / max(c['b'][3] - c['b'][1], 1); used, hit = set(), set()
        for v, i, j in sorted(((iou(t['b'], c['b']), i, j) for i, t in enumerate(TR) if t['b'] for j, c in enumerate(C)), reverse=True):
            if v < .15: break
            t = TR[i]
            if t['E'] > C[j]['mem']: C[j]['mem'] = t['E']; C[j]['age'] = t['n']
            if i in hit or j in used: continue
            hit.add(i); used.add(j); c = C[j]; e = world(c) - t['X']; t['X'] = t['X'] + .45 * e; t['V'] = np.clip(t['V'] + .08 * e / max(dt, .05), -3, 3) * .97; t['r'] = .7 * t['r'] + .3 * shape(c); t['next'] = .8 * t['E'] + .35 * c['p']; t['n'] += 1; t['miss'] = 0
        for i, t in enumerate(TR):
            if i in hit: continue
            t['miss'] += 1; t['next'] = .8 * t['E'] - .5
            if t['b'] and t['E'] > 0 and t['miss'] <= 8 and t['b'][2] > 0 and t['b'][0] < 480: c = dict(b=t['b']); s.sensors(c, R, im, sd, car); c.update(p=None, mem=t['E'], age=t['n'], ghost=t['miss']); C.append(c)
        for t in TR: t['E'] = float(np.clip(t['next'], -4, 6))
        for j, c in enumerate(C):
            if j not in used and c.get('p') is not None and c['p'] > -3: TR.append(dict(X=world(c), V=np.zeros(3), E=.35 * c['p'], n=1, miss=0, r=shape(c), next=0, b=None))
        s.TR = [t for t in TR if t['E'] > -3.5 and t['miss'] <= 15]
        G = [s.feat(c) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)] for c in C]; K = []
        for q, c in sorted(zip(s.judge(d.m2, G) if C else [], C), key=lambda x: -x[0]):
            if all(iou(c['b'], a['b']) < .5 for a in K): c['s'] = float(1 / (1 + np.exp(-q))); K.append(c)
        return K


class Places:
    """for the display: one place on the road for every person, also after he has left the picture; and every moving vehicle"""
    def __init__(s, d): s.d, s.P, s.C, s.id, s.cid, s.last = d, [], [], 0, 0, None
    def tall(s, b): h = b[3] - b[1]; return PH * s.d.Kt[1, 1] / max(h - (4. if h < 34 else 3.), 5.)
    def put(s, W, t, a, k):
        d = s.d; b = a['b']; size = s.tall(b); u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; edge = b[0] < 3 or b[2] > 477; rz = a['rz'] if .75 < a['rz'] / size < 1.33 else 0; c0 = d.lift(u, v, 0.); ray = d.lift(u, v, 1.) - c0; hor = float(np.hypot(*ray[:2])); m = (rz or size) * hor; car = W[:2, :2] @ c0[:2] + W[:2, 3]; dr = W[:2, :2] @ ray[:2] / hor; fast = np.hypot(*t['V']) > 4 or (a['move'] is not None and abs(a['move']) > 4)
        if fast: r = m if t['n'] == 0 else t['r'] + (.35 if rz else .1) * (m - t['r'])
        else:                                            # directions seen from different places of the car cross where he is
            t.setdefault('O', []).append((k, car, dr, None if edge else size * hor, rz * hor if rz else None)); t['O'] = t['O'][-14:]; I, y = np.zeros((2, 2)), np.zeros(2); g = t['r'] if t['n'] else m
            for kk, c_, e_, z_, q_ in t['O']:
                n_ = np.array([-e_[1], e_[0]]); w = .92 ** (k - kk); A = np.outer(n_, n_) * w / (.006 * g + .15) ** 2; I += A; y += A @ c_
                for v_, sg in ((z_, .25), (q_, .15)):
                    if v_: A = np.outer(e_, e_) * w * .3 / (sg * v_) ** 2; I += A; y += A @ (c_ + e_ * v_)
            r = float(np.clip((np.linalg.solve(I + np.eye(2) * 1e-6, y) - car) @ dr, 2., 90.))
        X = c0 + ray * r / hor; t['X'] = (W @ np.append(X, 1))[:3]; t['z'] = X[2]; t['n'] += 1; t['r'] = r; mv = a['move']; h = W[:2, :2] @ (X[:2] / max(np.hypot(*X[:2]), 1.)); t['V'] = (.4 * t['V'] + .6 * mv * h) if mv is not None and abs(mv) > 4 else t['V'] * (.97 if np.hypot(*t['V']) > 4 else .5)
    def step(s, k, finds, R, cam, limit):
        d = s.d; W = d.pose[k]; Wi = np.linalg.inv(W); dt = d.t[k] - d.t[s.last] if s.last is not None else .1; s.last = k; loc = lambda t: (Wi @ np.append(t['X'], 1))[:2]; S = []; ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
        for a in (a for a in finds if a['s'] > limit):
            b = a['b']
            if not any(max(0, min(b[2], c['b'][2]) - max(b[0], c['b'][0])) * max(0, min(b[3], c['b'][3]) - max(b[1], c['b'][1])) > .45 * min(ar(b), ar(c['b'])) for c in S): S.append(a)
        for t in s.P: t['X'] = t['X'] + np.append(t['V'], 0.) * dt; X = loc(t); t['u'] = d.proj(np.append(X, t['z']))[0] if X[0] > 1 else -999; t['hit'] = None; t['r'] = float(np.linalg.norm(X))
        done = set()
        for e, i, j in sorted(((abs(t['u'] - (a['b'][0] + a['b'][2]) / 2), i, j) for i, t in enumerate(s.P) for j, a in enumerate(S) if t['u'] > -900), key=lambda x: x[0]):
            t, a = s.P[i], S[j]; b = a['b']
            if t['hit'] or j in done or e > 9 + .35 * (b[3] - b[1]) + 6 * t['age'] + (12 if np.hypot(*t['V']) > 3 else 0) or not .45 < s.tall(b) / t['r'] < 2.6: continue
            done.add(j); s.put(W, t, a, k); t['hit'] = a
        for j, a in enumerate(S):
            if j not in done: s.id += 1; t = dict(id=s.id, n=0, age=0., V=np.zeros(2), first=k); s.put(W, t, a, k); t['hit'] = a; s.P.append(t)
        K = []
        for t in s.P:
            t['age'] = 0. if t['hit'] else t['age'] + dt; f = np.hypot(*t['V']) > 4
            if t['age'] <= 3 and not (f and t['age'] > 1.2) and not (t['age'] > .5 and 12 < t.get('u', 0) < 468 and loc(t)[0] > 2): K.append(t)
        s.P = K; people = [dict(id=t['id'], X=loc(t), n=t['n'], age=t['age'], a=t['hit'], ride=float(np.hypot(*t['V'])) if np.hypot(*t['V']) > 4 else 0., first=t['first']) for t in s.P]; return people, s.vehicles(k, R, cam, people, W, Wi, dt)
    def groups(s, R, cam):
        d = s.d; K = d.Kt; q = R['q']; X = (q - d.Lt[:3, 3]) @ d.Lt[:3, :3] if False else (np.stack([(R['u'] - K[0, 2]) / K[0, 0] * R['z'], (R['v'] - K[1, 2]) / K[1, 1] * R['z'], R['z']], 1) - d.Lt[:3, 3]) @ d.Lt[:3, :3]; c = X @ d.Lc[:3, :3].T + d.Lc[:3, 3]; z = np.maximum(c[:, 2], .1); U, V = c[:, 0] / z * d.Kc[0, 0] + d.Kc[0, 2], c[:, 1] / z * d.Kc[1, 1] + d.Kc[1, 2]; r = np.hypot(X[:, 0], X[:, 1]); o = []; road = (X[:, 2] > -1.6) & (X[:, 2] < 1.5) & (X[:, 0] > 2); mv = road & (abs(R['own']) > 2.); idx = np.flatnonzero(mv); lab = -np.ones(len(r), int); g = 0
        for i in idx:
            if lab[i] >= 0: continue
            st = [i]; lab[i] = g
            while st: j = st.pop(); n = idx[(lab[idx] < 0) & (np.hypot(*(X[idx, :2] - X[j, :2]).T) < 2.5) & (abs(R['own'][idx] - R['own'][j]) < 1.5)]; lab[n] = g; st += list(n)
            g += 1
        for i in range(g):
            m = lab == i
            if m.sum() >= 6: o.append(dict(X=np.median(X[m], 0), v=float(np.median(R['own'][m])), n=int(m.sum()), box=None, cam=0.))
        for q_, cl, *b in cam:
            if cl < 2 or q_ < .3 or b[3] - b[1] < 14: continue
            w = b[2] - b[0]; guess = d.Kc[1, 1] * 1.5 / (b[3] - b[1]); near = [t for t in o if t['box'] is None and b[0] - .15 * w < d.proj(t['X'], 'c')[0] < b[2] + .15 * w and .5 < t['X'][0] / guess < 2.]
            if near: t = min(near, key=lambda t: abs(np.log(t['X'][0] / guess))); t['box'], t['cam'] = b, q_; continue
            m = road & ~mv & (U > b[0] + .1 * w) & (U < b[2] - .1 * w) & (V > b[1]) & (V < b[3] + 5) & (r > guess * .6) & (r < guess * 1.6)
            if m.sum() >= 3: o.append(dict(X=np.median(X[m], 0), v=0., n=int(m.sum()), box=b, cam=q_))
        return o
    def vehicles(s, k, R, cam, people, W, Wi, dt):
        pp = [p['X'] for p in people if p['a']]; G = []
        for c in sorted(s.groups(R, cam), key=lambda c: c['X'][0]):
            if not (2 < c['X'][0] < 80 and abs(c['X'][1]) < 9) or (abs(c['v']) < 2 and c['cam'] < .4) or any(np.linalg.norm(c['X'][:2] - p) < 5 and abs(np.arctan2(c['X'][1], c['X'][0]) - np.arctan2(p[1], p[0])) < .06 for p in pp): continue
            m = next((g for g in G if abs(g['v'] - c['v']) < 1.5 and abs(g['X'][1] - c['X'][1]) < 2.2 and c['X'][0] - g['far'] < 11 and abs(c['v']) > 2), None)
            if m: m['far'] = c['X'][0]; m['n'] += c['n']
            else: G.append(dict(c, far=c['X'][0]))
        for t in s.C: t['X'] = t['X'] + t['V'] * dt; t['hit'] = False
        for c in G:
            X = (W @ np.append(c['X'], 1))[:2]; h = W[:2, :2] @ (c['X'][:2] / np.hypot(*c['X'][:2])); t = min((t for t in s.C if not t['hit'] and abs(t['v'] - c['v']) < 5), key=lambda t: np.linalg.norm(t['X'] - X), default=None)
            if t is None or np.linalg.norm(t['X'] - X) > 5 + 12 * t['age']: s.cid += 1; t = dict(id=s.cid, X=X, n=0, v=c['v']); s.C.append(t)
            t['X'] = t['X'] + .45 * (X - t['X']); t['v'] += .5 * (c['v'] - t['v']); t['V'] = t['v'] * h; t['n'] += 1; t['hit'] = True; t['age'] = 0.; t['echo'] = c['n']
        for t in s.C:
            if not t['hit']: t['age'] += dt; t['echo'] = 0
        L = lambda t: (Wi @ np.array([*t['X'], W[2, 3], 1]))[:2]; s.C = [t for t in s.C if t['age'] < .8 and L(t)[0] > 1]; ride = [p['ride'] for p in people if p['ride']]; return [dict(id=t['id'], X=L(t), v=t['v'], echo=t['echo']) for t in s.C if t['n'] >= 4 and not (t['echo'] == 0 and any(abs(z - t['v']) < 5.5 for z in ride))]
