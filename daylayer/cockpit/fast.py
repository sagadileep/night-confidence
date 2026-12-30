"""The same screen at speed: stop line, vehicles with speed, first sight.
usage: python fast.py <data> <detections> <out.mp4> <readings.pkl> [part/parts | still seconds ...]"""
import sys, os, json, pickle, subprocess; H1 = os.path.dirname(os.path.abspath(__file__)); PK = sys.argv[4]; REST = sys.argv[5:]; OUT = sys.argv[3]; sys.argv = sys.argv[:4]
sys.path.insert(0, os.path.join(H1, '..', 'joined')); sys.path.insert(1, os.path.join(H1, '..', 'wiper'))
import importlib.util as iu; _s = iu.spec_from_file_location('film_base', os.path.join(H1, '..', 'joined', 'film.py')); F = iu.module_from_spec(_s); sys.modules['film_base'] = F; _s.loader.exec_module(F)
from film_base import font, np, cv2, text, col, PH, Drive, H; import blade
SC = [('Heavy_Rain/2025_07_16_23_28_52', 18, 96, 5, 'Heavy rain', 5., 'wet'), ('Clear/2025_06_27_02_07_01', 14, 87, 4, 'Dry night, fast road', 7., 'dry'), ('Heavy_Snow/2025_02_12_05_26_58', 4, 122, 3, 'Heavy snow, fast road', 2.5, 'snow'), ('Light_Rain/2025_07_16_21_16_02', 8, 121, 3, 'Light rain', 5., 'wet')]
GRIP = {x[0]: (x[5], x[6]) for x in SC}; CARS = {}; FIRST = {}
stop = lambda n, v: v * 1. + v * v / 2 / GRIP[n][0]                # 1 s reaction, then braking; grip is assumed
CX, CY, CW, CH = 460, 72, 1000, 625; LX, RX, PW = 16, 1476, 428; F.MW, F.MH, F.S = CW, CH, CW / 1920; BG, CARD, LINE = (28, 22, 20), (44, 36, 33), (76, 64, 58)
W, G, Y, OK, OR = (245, 243, 238), (160, 160, 160), (255, 200, 40), (120, 220, 120), (255, 170, 60)          # RGB, for text
b2 = lambda c: c[::-1]; WIPE = 40; SW = blade.SWEEP; RD = pickle.load(open(PK, 'rb')); D = {}; DATA = {}; E_ = {}


def prepare(n):
    """one line per person for the display: finds of the system, joined over time by their place in the picture. Distance from radar or size, smoothed with the car's own movement"""
    d = D[n] = Drive(n); F.DR = D; TR = []; o = []; nid = 0
    for k in range(d.n):
        q = RD[n][k]; W_ = d.pose[k]; Wi = np.linalg.inv(W_); loc = lambda t: (Wi @ np.append(t['X'], 1))[:2]; S = []; ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])
        for b, a in [(np.array(a['b'], float), a) for a in sorted(q['al'], key=lambda a: -a['s'])] + [(np.array(p, float), None) for p in q['pl']]:
            if not any(max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])) > .45 * min(ar(b), ar(c)) for c, _ in S): S.append((b, a))
        dt = d.t[k] - d.t[k - 1] if k else .1
        for t in TR: t['X'] = t['X'] + np.append(t['V'], 0.) * dt; X = loc(t); u, v, z = d.proj(np.append(X, t['z'])) if X[0] > 1 else (-999, 0, 1); t['u'] = u; t['hit'] = False; t['r'] = float(np.linalg.norm(X))
        P = sorted(((abs(t['u'] - (b[0] + b[2]) / 2), i, j) for i, t in enumerate(TR) for j, (b, a) in enumerate(S) if t['u'] > -900), key=lambda x: x[0]); done = set(); vis = []
        for e, i, j in P:
            t = TR[i]; b, a = S[j]; size = tall(d, b)
            if t['hit'] or j in done or e > 9 + .35 * (b[3] - b[1]) + 6 * t['age'] + (12 if np.hypot(*t['V']) > 3 else 0) or not .45 < size / t['r'] < 2.6: continue
            t['hit'] = True; done.add(j); step(d, W_, t, b, a, size, k); vis.append((t, b, a))
        for j, (b, a) in enumerate(S):
            if j in done or a is None: continue
            nid += 1; size = tall(d, b); t = dict(id=nid, n=0, age=0., hit=True, V=np.zeros(2)); step(d, W_, t, b, a, size, k); TR.append(t); vis.append((t, b, a))
        K = []
        for t in TR:
            t['age'] = 0. if t['hit'] else t['age'] + dt
            if t['age'] <= 3 and not (np.hypot(*t['V']) > 4 and t['age'] > 1.2) and not (t['age'] > (1.2 if np.hypot(*t['V']) > 4 else .5) and 12 < t.get('u', 0) < 468 and loc(t)[0] > 2): K.append(t)
        TR = K; o.append(dict(vis=[dict(id=t['id'], b=b, a=a) for t, b, a in vis], pl={t['id']: (loc(t), t['age'], t['n']) for t in TR}, R=dict(d.radar(k), res=q['res']), ego=q['ego'], ride={t['id']: float(np.hypot(*t['V'])) for t in TR if np.hypot(*t['V']) > 4}))
    DATA[n] = o; cars(n); first(n); eyes(n)
def tall(d, b):
    """distance from size. The heat picture blurs people: about 4 pixels too tall, measured on nine other drives (3 px for near ones)"""
    h = b[3] - b[1]; return PH * d.Kt[1, 1] / max(h - (4. if h < 34 else 3.), 5.)
def step(d, W_, t, b, a, size, k_):
    u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; edge = b[0] < 3 or b[2] > 477; rz = a['rz'] if a and .75 < a['rz'] / size < 1.33 else 0; c0 = d.lift(u, v, 0.); ray = d.lift(u, v, 1.) - c0; m = (rz or size) * float(np.hypot(*ray[:2]))                 # depth straight ahead -> distance to the person
    hor = float(np.hypot(*ray[:2])); car = W_[:2, :2] @ c0[:2] + W_[:2, 3]; dr = W_[:2, :2] @ ray[:2] / hor; ride = np.hypot(*t['V']) > 4 or (a and a['move'] is not None and abs(a['move']) > 4)
    if ride or a is None: r = m if t['n'] == 0 else t['r'] if a is None else t['r'] + (.35 if rz else .1) * (m - t['r'])
    else:
        # somebody on foot: directions seen from different places of the car cross where he is. Size and radar only support this
        t.setdefault('O', []).append((k_, car, dr, None if edge else size * hor, rz * hor if rz else None)); t['O'] = t['O'][-14:]; I, y = np.zeros((2, 2)), np.zeros(2)
        g = t['r'] if t['n'] else m
        for kk, c_, e_, z_, q_ in t['O']:
            n_ = np.array([-e_[1], e_[0]]); w = .92 ** (k_ - kk); A = np.outer(n_, n_) * w / (.006 * g + .15) ** 2; I += A; y += A @ c_
            for v_, sg in ((z_, .25), (q_, .15)):
                if v_: A = np.outer(e_, e_) * w * .3 / (sg * v_) ** 2; I += A; y += A @ (c_ + e_ * v_)
        P = np.linalg.solve(I + np.eye(2) * 1e-6, y); r = float(np.clip((P - car) @ dr, 2., 90.))
    X = c0 + ray * r / float(np.hypot(*ray[:2])); t['X'] = (W_ @ np.append(X, 1))[:3]; t['z'] = X[2]; t['n'] += 1; t['r'] = r; mv = a['move'] if a else None; h = W_[:2, :2] @ (X[:2] / max(np.hypot(*X[:2]), 1.))
    t['V'] = (.4 * t['V'] + .6 * mv * h) if mv is not None and abs(mv) > 4 else t['V'] * (.97 if np.hypot(*t['V']) > 4 else .5)


def cars(n):
    """vehicles for the display: groups of the radar and boxes of the normal camera, joined over time. Two groups in a row at the same speed are one long vehicle"""
    d = D[n]; TR = []; o = []; nid = 0
    for k in range(d.n):
        W_ = d.pose[k]; Wi = np.linalg.inv(W_); dt = d.t[k] - d.t[k - 1] if k else .1; G_ = []
        pp = [DATA[n][k]['pl'][p['id']][0] for p in DATA[n][k]['vis'] if p['id'] in DATA[n][k]['pl']]
        for c in sorted(RD[n][k]['cars'], key=lambda c: c['X'][0]):
            if not (2 < c['X'][0] < 80 and abs(c['X'][1]) < 9) or (abs(c['v']) < 2 and c['cam'] < .4) or any(np.linalg.norm(c['X'][:2] - p) < 5 and abs(np.arctan2(c['X'][1], c['X'][0]) - np.arctan2(p[1], p[0])) < .06 for p in pp): continue
            m = next((g for g in G_ if abs(g['v'] - c['v']) < 1.5 and abs(g['X'][1] - c['X'][1]) < 2.2 and c['X'][0] - g['far'] < 11 and abs(c['v']) > 2), None)
            if m: m['far'] = c['X'][0]; m['n'] += c['n']; m['cam'] = max(m['cam'], c['cam']); m['box'] = m['box'] or c['box']
            else: G_.append(dict(c, far=c['X'][0]))
        for t in TR: t['X'] = t['X'] + t['V'] * dt; t['hit'] = False
        for c in G_:
            X = (W_ @ np.append(c['X'], 1))[:2]; h = W_[:2, :2] @ (c['X'][:2] / np.hypot(*c['X'][:2])); t = min((t for t in TR if not t['hit'] and abs(t['v'] - c['v']) < 5), key=lambda t: np.linalg.norm(t['X'] - X), default=None)
            if t is None or np.linalg.norm(t['X'] - X) > 5 + 12 * t['age']: nid += 1; t = dict(id=nid, X=X, n=0, v=c['v']); TR.append(t)
            t['X'] = t['X'] + .45 * (X - t['X']); t['v'] += .5 * (c['v'] - t['v']); t['V'] = t['v'] * h; t['n'] += 1; t['hit'] = True; t['age'] = 0.; t['echo'] = c['n']; t['cam'] = c['cam']; t['box'] = c['box']
        for t in TR:
            if not t['hit']: t['age'] += dt; t['echo'] = 0; t['cam'] = 0.; t['box'] = None
        TR = [t for t in TR if t['age'] < .8 and (Wi @ np.array([*t['X'], W_[2, 3], 1]))[0] > 1]; o.append({t['id']: dict(X=(Wi @ np.array([*t['X'], W_[2, 3], 1]))[:2], v=t['v'], echo=t['echo'], cam=t['cam'], box=t['box']) for t in TR if t['n'] >= 4})
    CARS[n] = o
def ahead(n, k):
    c = [(t['X'][0], i) for i, t in CARS[n][k].items() if t['v'] > 2 and abs(t['X'][1]) < 4.5]; return min(c)[1] if c else None
def first(n):
    """when was each person first known to the system (third find), and first seen by the normal camera alone"""
    o = {}
    for k, x in enumerate(DATA[n]):
        for p in x['vis']:
            i = p['id']
            if i not in x['pl'] or x['pl'][i][2] < 3: continue
            r = float(np.linalg.norm(x['pl'][i][0])); o.setdefault(i, dict(k=k, r=r, cam=None))
            if p['a'] and SC_(p['a']) > .5 and o[i]['cam'] is None: o[i]['cam'] = r
    FIRST[n] = o


MAIN = {}
def main_person(n, k):
    """the person we are talking about: the nearest one seen, else the nearest one remembered beside the car. Changes only if another is clearly nearer"""
    if n not in MAIN:
        MAIN[n] = []; last = None
        for o in DATA[n]:
            v = {p['id']: float(np.linalg.norm(o['pl'][p['id']][0])) for p in o['vis'] if p['id'] in o['pl'] and o['pl'][p['id']][2] >= 3}; v = {i: x for i, x in v.items() if x < 75}
            g = {i: float(np.linalg.norm(X)) for i, (X, a, c) in o['pl'].items() if c >= 4 and a > .05 and X[0] > -4 and np.linalg.norm(X) < 18 and abs(np.degrees(np.arctan2(X[1], X[0]))) > 23}
            if g and (not v or min(g.values()) < .6 * min(v.values())): i = last if last in g else min(g, key=g.get); MAIN[n].append((i, False))
            elif v: i = last if last in v and v[last] < min(v.values()) + 2 else min(v, key=v.get); MAIN[n].append((i, True))
            else: i = last; MAIN[n].append((None, False))
            last = i
    return MAIN[n][min(k, len(MAIN[n]) - 1)]
SG = lambda ra: max(ra['old'] / (ra['old'] + .165), ra['rain'] / (ra['rain'] + .046)) if ra else 0.             # 0.5 = the detector's own alarm limit
SC_ = lambda ra: ra['cam'] / (ra['cam'] + .207) if ra else 0.
word = lambda v: 'clear' if v > .7 else 'yes' if v > .5 else 'weak' if v > .15 else 'nothing'
lev = lambda s: 0 if s > 5 else 1 if s > 3 else 2 if s > 1.8 else 3


def eyes(n):
    """simulated: a new or grown danger calls the eyes, half a second later the driver looks, then it is quiet"""
    s = next(x for x in SC if x[0] == n); ev = []; best = {}
    for k in range(s[1], s[2]):
        i, seen = main_person(n, k)
        if i is None or not seen: continue
        o = DATA[n][k]; l = lev(np.linalg.norm(o['pl'][i][0]) / max(o['ego'], .5))
        if i not in best or l > best[i]:
            if not ev or k - ev[-1][0] > 14: ev.append((k, i)); best[i] = l
    E_[n] = ev
def gaze(n, t):
    e = [x for x in E_[n] if x[0] <= t]
    if not e: return 'road', None, 0
    s = (t - e[-1][0]) / 10; return ('cue' if s < .6 else 'look' if s < 1.3 else 'quiet'), e[-1][1], s


ph = lambda t: (t % WIPE if t % WIPE < SW else None, (t - WIPE // 2) % WIPE if (t - WIPE // 2) % WIPE < SW else None)      # thermal, normal camera
FC = {}
def lift(e):
    """very dark nights a little brighter, dark areas smoothed so that no blotches appear"""
    f = e.astype(np.float32); g = cv2.GaussianBlur(f, (0, 0), 3.5); w = np.clip((cv2.GaussianBlur(f.max(2), (0, 0), 2) - 14) / 30, 0, 1)[..., None]; f = g * (1 - w) + f * w; return np.clip(255 * (f / 255) ** .66 + np.random.default_rng(1).normal(0, .6, f.shape[:2])[..., None], 0, 255).astype(np.uint8)
def clear(n, k):
    """tonight's picture, brightened. Where the blade is, the last free picture stays"""
    if (n, k) in FC: return FC[(n, k)]
    e = F.raw(n, k, True); m = e.reshape(-1, 3).mean(); e = cv2.convertScaleAbs(e, alpha=min(1., 62. / m)) if m > 62 else lift(e) if m < 26 else e; ca = ph(k)[1]
    if ca is not None and k > 0: q = blade.mask(e.shape, ca); e = (e * (1 - q) + clear(n, k - 1) * q).astype(np.uint8)
    if len(FC) > 6: FC.pop(next(iter(FC)))
    FC[(n, k)] = e; return e


def panel(im, x, y, w, h, on=1.): cv2.rectangle(im, (x, y), (x + w, y + h), CARD, -1)
def bar(im, x, y, w, h, v, c, lim=None):
    cv2.rectangle(im, (x, y), (x + w, y + h), (62, 52, 48), -1); cv2.rectangle(im, (x, y), (x + int(w * np.clip(v, 0, 1)), y + h), b2(c), -1)
    if lim: cv2.line(im, (x + int(w * lim), y - 5), (x + int(w * lim), y + h + 5), b2(W), 2)


def scene(q, t, show=11., head=None):
    n, k0, k1, mm, name, grip, road = SC[q]; d = D[n]; k = int(t); a = t - k; k2 = min(k + 1, d.n - 1); A, B = DATA[n][k], DATA[n][k2]; near = A if a < .5 else B; im = np.full((1080, 1920, 3), BG, np.uint8); L = []; th, ca = ph(t); T_ = lambda x, y, s, z=17, c=W, w='Medium', an='lm': L.append((x, y, s, font(z, w), c, an))
    ego = A['ego'] * (1 - a) + B['ego'] * a; mid, seen = main_person(n, k if a < .5 else k2); pid = {p['id']: p for p in A['vis']}; pi2 = {p['id']: p for p in B['vis']}
    pos = lambda i: A['pl'][i][0] * (1 - a) + (B['pl'][i][0] if i in B['pl'] else A['pl'][i][0]) * a if i in A['pl'] else B['pl'][i][0]
    dist = float(np.linalg.norm(pos(mid))) if mid is not None else None; sec = dist / max(ego, .5) if dist else None; slow = ego < 1.2; me = next((p for p in near['vis'] if p['id'] == mid), None); ra = me['a'] if me else None
    ds = stop(n, ego); CA, CB = CARS[n][k], CARS[n][k2]; VH = {i: dict(c, X=c['X'] * (1 - a) + (CB[i]['X'] if i in CB else c['X']) * a) for i, c in CA.items() if not (c['echo'] == 0 and any(abs(z * 3.6 - c['v'] * 3.6) < 20 for z in A['ride'].values()))}; av = ahead(n, k); av = av if av in VH else None; fr_ = FIRST[n].get(mid); new = lambda i: i in FIRST[n] and k - FIRST[n][i]['k'] < 15 and i in A['pl'] and np.linalg.norm(A['pl'][i][0]) > 22
    hv = F.heat(n, k if a < .5 else k2)
    if th is not None: hv = blade.wiped(hv, th - .5, True)
    # ---------- middle: what the driver sees
    m = F.between(clear(n, k), clear(n, k2), a, (n, k, 1)); st, gid, gs = gaze(n, t); GZ = np.array([CW * .5, CH * .52])
    def box(b):
        z = d.Kt[1, 1] * PH / (b[3] - b[1]); X = d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z); c = d.Lc[:3, :3] @ X + d.Lc[:3, 3]; f = d.Kc[0, 0] / c[2] * z / d.Kt[0, 0]; u, v = c[0] / c[2] * d.Kc[0, 0] + d.Kc[0, 2], c[1] / c[2] * d.Kc[1, 1] + d.Kc[1, 2]; w, h = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2; return np.array([u - w, v - h, u + w, v + h]) * F.S
    tags = []; target = None
    def cam3(X): c = d.Lc[:3, :3] @ np.asarray(X, float) + d.Lc[:3, 3]; return np.array([c[0] / c[2] * d.Kc[0, 0] + d.Kc[0, 2], c[1] / c[2] * d.Kc[1, 1] + d.Kc[1, 2]]) * F.S, c[2]
    rider = near['ride'].get(mid, 0.) if mid is not None else 0.; off = rider > ego + 1; late = dist is not None and seen and dist < ds and not off
    if show > 9:
        hw = min(5.5, .5 * ds); P = np.int32([cam3((np.sqrt(ds * ds - y * y), y, -1.75))[0] for y in np.linspace(-hw, hw, 25)]); lay = m.copy(); cv2.polylines(lay, [P], False, (60, 90, 255) if late else (250, 250, 250), 5, 16); m = cv2.addWeighted(lay, .8, m, .2, 0); sx, sy = P[0] if P[0][0] > P[-1][0] else P[-1]; STOP = (int(np.clip(sx - 40, 0, CW - 170)), int(sy) + 18)
    if show > 10:
        for i, c in VH.items():
            X = c['X']; w = 1.0 if abs(c['v']) < 34 / 3.6 * 0 else 1.0; p, z = cam3((X[0], X[1], -.95))
            if z < 3: continue
            hw, hh = 1.05 * d.Kc[0, 0] / z * F.S, .85 * d.Kc[1, 1] / z * F.S; x0, y0, x1, y1 = int(p[0] - hw), int(p[1] - hh), int(p[0] + hw), int(p[1] + hh)
            if x1 < 5 or x0 > CW - 5: continue
            e = max(int(hw * .5), 5); cl = (235, 205, 150)
            for (xx, yy, sx_, sy_) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)): cv2.line(m, (xx, yy), (xx + sx_ * e, yy), cl, 2, 16); cv2.line(m, (xx, yy), (xx, yy + sy_ * e), cl, 2, 16)
            tags.append(((x0 + x1) / 2, y0 - 30, f"{np.linalg.norm(X):.0f} m  {abs(c['v']) * 3.6:.0f} km/h" + ('  oncoming' if c['v'] < -2 else ''), cl))
    for i, p in pid.items():
        if i not in A['pl'] or A['pl'][i][2] < 2: continue
        bt = p['b'] * (1 - a) + (pi2[i]['b'] if i in pi2 else p['b']) * a; c = box(bt); x0, y0, x1, y1 = [int(round(v)) for v in c]; r = float(np.linalg.norm(pos(i))); rv = near['ride'].get(i, 0.); cc = (205, 205, 200) if rv > ego + 1 else col(r / max(ego, .5))
        if x1 < 0 or x0 > CW: continue
        bn = p['b'] if a < .5 or i not in pi2 else pi2[i]['b']; hx0, hy0, hx1, hy1 = [int(v) for v in np.r_[bn[:2] - 2, bn[2:] + 3]]; hx0, hy0 = max(hx0, 0), max(hy0, 0); h = hv[hy0:hy1, hx0:hx1]
        if h.size and h.shape[1] > 3 and h.shape[0] > 5 and int(h.max()) - int(h.min()) > 8:
            w, hh = max(int(h.shape[1] / (bt[2] - bt[0]) * (x1 - x0)), 3), max(int(h.shape[0] / (bt[3] - bt[1]) * (y1 - y0)), 6); g = cv2.GaussianBlur(cv2.resize(h, (w, hh), interpolation=cv2.INTER_CUBIC).astype(np.float32), (0, 0), 1.); lo, hi = np.percentile(g, [45, 97]); M = np.clip((g - lo - .35 * (hi - lo)) / (.4 * (hi - lo) + 1), 0, 1); ox, oy = (x0 + x1) // 2 - w // 2, (y0 + y1) // 2 - hh // 2; X0, Y0, X1, Y1 = max(ox, 0), max(oy, 0), min(ox + w, CW), min(oy + hh, CH)
            if X1 > X0 and Y1 > Y0: M = M[Y0 - oy:Y1 - oy, X0 - ox:X1 - ox, None] * .75; m[Y0:Y1, X0:X1] = (m[Y0:Y1, X0:X1] * (1 - M) + np.float32(cc) * M).astype(np.uint8)
        if p['a'] is None:
            for z in range(x0 - 4, x1 + 4, 10): cv2.line(m, (z, y0 - 4), (min(z + 5, x1 + 4), y0 - 4), cc, 2); cv2.line(m, (z, y1 + 4), (min(z + 5, x1 + 4), y1 + 4), cc, 2)
            for z in range(y0 - 4, y1 + 4, 10): cv2.line(m, (x0 - 4, z), (x0 - 4, min(z + 5, y1 + 4)), cc, 2); cv2.line(m, (x1 + 4, z), (x1 + 4, min(z + 5, y1 + 4)), cc, 2)
        else: cv2.rectangle(m, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), cc, 3 if i == gid and st in ('cue', 'look') else 1, 16)
        tags.append(((x0 + x1) / 2, y0 - 38, ('~' if new(i) else '') + f'{r:.0f} m' + (f'  {rv * 3.6:.0f} km/h' if rv else ''), cc))
        if i == gid: target = np.array([(x0 + x1) / 2, (y0 + y1) / 2 - 4])
    if target is None and gid in A['pl'] and st != 'quiet': X = pos(gid); target = np.array([CW - 60. if X[1] < 0 else 60., CH * .55])
    g = GZ.copy()
    if target is not None and st == 'look': e = min(gs - .6, .18) / .18; z = max(0, (gs - 1.12) / .18); e = e * e * (3 - 2 * e) * (1 - z); g = GZ + (target - GZ) * e
    elif st == 'cue' and target is not None and gs < .6:
        v = (target - GZ) / max(np.linalg.norm(target - GZ), 1); c = GZ + v * 34; an = float(np.degrees(np.arctan2(v[1], v[0]))); cv2.ellipse(m, tuple(int(z) for z in GZ), (34, 34), an, -45, 45, (0, 190, 255), 7, 16)
        for z in (56, 74, 92):
            if z < np.linalg.norm(target - GZ) - 30: p = GZ + v * z; r_ = np.array([-v[1], v[0]]); cv2.polylines(m, [np.int32([p - v * 7 + r_ * 8, p, p - v * 7 - r_ * 8])], False, (0, 190, 255), 3, 16)
    cv2.circle(m, tuple(int(z) for z in g), 14, (255, 255, 255), 2, 16); im[CY:CY + CH, CX:CX + CW] = m
    used = []
    for x, y, s, c in sorted(tags, key=lambda z: -z[1]):
        f = font(18, 'SemiBold'); w = f.getlength(s) + 14; x = int(np.clip(x - w / 2, 3, CW - w - 3)) + CX; y = int(max(y, 3)) + CY
        while any(x < q[0] + q[2] + 4 and q[0] < x + w + 4 and abs(y - q[1]) < 28 for q in used): y -= 6
        used.append((x, y, w)); cv2.rectangle(im, (x, y), (int(x + w), y + 26), c, -1); L.append((x + 7, y + 13, s, f, (20, 20, 24), 'lm'))
    if show > 9: T_(CX + STOP[0], CY + STOP[1] - 2, f'we stop here: {ds:.0f} m', 16, (255, 110, 90) if late else W, 'SemiBold')
    if mid is not None and not seen:
        lf = pos(mid)[1] > 0; x = CX + 24 if lf else CX + CW - 24; s = -1 if lf else 1; y = CY + 330; cv2.polylines(im, [np.int32([[x - s * 12, y - 22], [x + s * 8, y], [x - s * 12, y + 22]])], False, (0, 170, 255), 6, 16); f = font(19, 'SemiBold'); z = f'Remembered: {dist:.0f} m'; w = int(f.getlength(z) + 16); xx = CX + 8 if lf else CX + CW - w - 8; cv2.rectangle(im, (xx, y - 62), (xx + w, y - 34), (0, 170, 255), -1); L.append((xx + 8, y - 48, z, f, (20, 20, 24), 'lm'))
    # ---------- left 1: normal camera
    def head_(x, y, s, r, c): cv2.circle(im, (x + 13, y + 15), 6, b2(c), -1, 16); T_(x + 28, y + 15, s, 18, W, 'SemiBold'); T_(x + PW - 10, y + 15, r, 16, c, 'SemiBold', 'rm')
    if show > 1:
        panel(im, LX, 72, PW, 297); r = F.between(F.raw(n, k, False), F.raw(n, k2, False), a, (n, k, 0)); r = blade.wiped(r, ca - .5, False) if ca is not None else r; im[102:102 + 267, LX:LX + PW] = cv2.resize(r, (PW, 267), interpolation=cv2.INTER_AREA); v = SC_(ra); head_(LX, 72, 'Normal camera', 'being wiped' if ca is not None else 'person: ' + word(v), OR if ca is not None else OK if v > .5 else G)
    # ---------- left 2: thermal camera
    if show > 2:
        y = 381; panel(im, LX, y, PW, 280); lo, hi = np.percentile(hv[80:330], [1, 99.8]); z = np.clip((hv.astype(np.float32) - lo) * 235 / (hi - lo + 1), 0, 255).astype(np.uint8); s = PW / 480; z = cv2.cvtColor(cv2.resize(z[58:58 + int(250 / s)], (PW, 250), interpolation=cv2.INTER_CUBIC), 8)
        for p in near['vis']:
            if p['a']: b = [int(v) for v in (p['b'] - np.array([0, 58, 0, 58])) * s]; cv2.rectangle(z, (b[0] - 2, b[1] - 2), (b[2] + 2, b[3] + 2), (0, 200, 255), 2 if p['id'] == mid else 1, 16)
        im[y + 30:y + 280, LX:LX + PW] = z; v = SG(ra); head_(LX, y, 'Thermal camera', 'being wiped' if th is not None else 'person: ' + word(v), OR if th is not None else OK if v > .5 else G)
    # ---------- left 3: radar
    R = near['R']; mv = abs(R['res']) > .5
    if show > 3:
        y = 673; h = 391; panel(im, LX, y, PW, h); sc = 4.1; ox, oy = LX + PW // 2, y + h - 58; xs = (R['u'] - d.Kt[0, 2]) / d.Kt[0, 0] * R['z']; dx = ego * .1 * (a if a < .5 else a - 1)
        for r in (20, 40, 60): cv2.ellipse(im, (ox, oy), (int(r * sc), int(r * sc)), 0, 180 + 42, 360 - 42, LINE, 1, 16); T_(ox + int(r * sc * .7) + 6, oy - int(r * sc * .7), f'{r} m', 13, (120, 120, 120), 'Regular')
        for u, z, v, q_ in zip(xs, R['z'], R['res'], mv):
            p = (int(ox + u * sc), int(oy - (z - dx) * sc))
            if z > 1 and LX + 3 < p[0] < LX + PW - 3 and y + 34 < p[1] < oy: cv2.circle(im, p, 4 if q_ else 2, (60, 170, 255) if q_ and v < 0 else (255, 200, 90) if q_ else (135, 118, 110), -1, 16)
        for i, c in VH.items():
            p = (int(ox - c['X'][1] * sc), int(oy - c['X'][0] * sc))
            if y + 40 < p[1] < oy: cv2.rectangle(im, (p[0] - 7, p[1] - 9), (p[0] + 7, p[1] + 9), (235, 205, 150), 2, 16); lf = c['X'][1] > 0; T_(p[0] + (-14 if lf else 14), p[1], f"{abs(c['v']) * 3.6:.0f}", 15, (150, 205, 235), 'SemiBold', 'rm' if lf else 'lm')
        cv2.rectangle(im, (ox - 5, oy + 2), (ox + 5, oy + 22), (225, 225, 225), -1); e = ra['echo'] if ra else 0; head_(LX, y, 'Radar', f'person: {e} echoes' if mid is not None and seen else f"{len(VH)} vehicle{'s' if len(VH) > 1 else ''}, km/h" if VH else 'on', OK if e or VH else G)
        s = abs(ra['move']) * 3.6 if ra and ra['move'] else None; T_(LX + 12, y + h - 20, f'{len(R["z"])} echoes, {int(mv.sum())} moving', 16, G, 'Regular'); T_(LX + PW - 10, y + h - 20, f'person: {s:.0f} km/h ' + ('towards us' if ra['move'] < 0 else 'away') if s else f'own speed {ego * 3.6:.0f} km/h', 16, W, 'Medium', 'rm')
    # ---------- right 1: memory, from above
    if show > 4:
        y = 72; h = 350; panel(im, RX, y, PW, h); full = im; im = im.copy(); sc = 3.9; ox, oy = RX + PW // 2, y + h - 62; pt = lambda X: (int(ox - X[1] * sc), int(oy - X[0] * sc)); ins = lambda p: RX + 8 < p[0] < RX + PW - 8 and y + 34 < p[1] < y + h - 6
        for r in (20, 40, 60): cv2.ellipse(im, (ox, oy), (int(r * sc), int(r * sc)), 0, 180, 360, LINE, 1, 16); T_(ox + 4, oy - int(r * sc) - 9, f'{r} m', 13, (120, 120, 120), 'Regular')
        for u in (29, -31): v = np.radians(u); cv2.line(im, pt((0, 0)), pt((62 * np.cos(v), 62 * np.sin(v))), LINE, 1, 16)
        if ds * sc < h - 100: cv2.ellipse(im, (ox, oy), (int(ds * sc), int(ds * sc)), 0, 270 - 32, 270 + 32, (60, 90, 255) if late else (235, 235, 235), 2, 16)
        for v_ in VH.values():
            p = pt(v_['X'])
            if ins(p): cv2.rectangle(im, (p[0] - 5, p[1] - 9), (p[0] + 5, p[1] + 9), (235, 205, 150), -1, 16)
        c = 0
        for i in set(A['pl']) | set(B['pl']):
            X = pos(i); cn = (A['pl'].get(i) or B['pl'][i])[2]; p = pt(X)
            if cn < 3: continue
            vs = i in pid or i in pi2
            if not vs and ins(p): c += 1
            if ins(p): cv2.circle(im, p, 9, col(np.linalg.norm(X) / max(ego, .5)), -1, 16) if vs else cv2.circle(im, p, 10, (0, 170, 255), 2, 16)
        cv2.rectangle(im, (ox - 5, oy), (ox + 5, oy + 20), (225, 225, 225), -1); full[y:y + h, RX:RX + PW] = im[y:y + h, RX:RX + PW]; im = full; head_(RX, y, 'Memory, seen from above', f'{c} remembered' if c else 'nobody', OR if c else G); T_(RX + 12, y + h - 18, 'dot = person, ring = remembered, arc = we can stop', 14, G, 'Regular')
    # ---------- right 2: danger and stopping
    if show > 5:
        y = 434; h = 190; panel(im, RX, y, PW, h); cc = b2(col(sec)) if sec else G; gap = VH[av]['X'][0] / max(ego, .5) if av in VH else None; jst = dist and seen and not off and dist < ds * 1.25; head_(RX, y, 'Danger: can we stop?', *(('beside us', OR) if dist and not seen else ('no', b2((60, 90, 255))) if late else ('only just', OR) if jst else ('drives away', G) if off else ('yes', OK) if dist else ('gap under 2 s', OR) if gap and gap < 2 else ('gap over 2 s', OK) if gap else ('nobody ahead', G)))
        if off: T_(RX + 14, y + 66, f'{rider * 3.6:.0f} km/h', 40, W, 'SemiBold'); T_(RX + PW - 12, y + 54, f'motorbike, {dist:.0f} m', 18, W, 'Medium', 'rm'); T_(RX + PW - 12, y + 80, f'faster than we are', 17, G, 'Medium', 'rm')
        elif sec: T_(RX + 14, y + 66, 'over 9 s' if sec > 9 else f'{sec:.1f} s', 40, cc if sec <= 5 else W, 'SemiBold'); T_(RX + PW - 12, y + 54, ('~' if new(mid) else '') + (f'person {dist:.0f} m' if seen else f'{dist:.0f} m, remembered'), 18, W, 'Medium', 'rm'); T_(RX + PW - 12, y + 80, f'we need {ds:.0f} m', 18, b2((60, 90, 255)) if late else W, 'Medium', 'rm')
        elif gap: T_(RX + 14, y + 66, f'{gap:.1f} s', 40, W, 'SemiBold'); T_(RX + PW - 12, y + 54, f"behind a vehicle, {VH[av]['X'][0]:.0f} m", 17, W, 'Medium', 'rm'); T_(RX + PW - 12, y + 80, f'we need {ds:.0f} m to stop', 17, G, 'Medium', 'rm')
        else: T_(RX + 14, y + 66, 'free', 40, W, 'SemiBold'); T_(RX + PW - 12, y + 80, f'we need {ds:.0f} m to stop', 17, G, 'Medium', 'rm')
        x0 = RX + 14; w = PW - 28; X = lambda s: x0 + int(w * min(s, 9) / 9)
        for s0, s1, c in ((0, 1.8, (40, 60, 240)), (1.8, 3, (0, 140, 255)), (3, 5, (0, 212, 255)), (5, 9, (110, 100, 95))): cv2.rectangle(im, (X(s0), y + 116), (X(s1) - 2, y + 130), c, -1)
        if sec and not off: x = X(sec); cv2.fillPoly(im, [np.int32([[x, y + 114], [x - 8, y + 101], [x + 8, y + 101]])], (255, 255, 255), 16)
        T_(x0, y + 152, f'Stopping: 1 s to react, then braking on a {road} road', 14, G, 'Regular'); T_(x0, y + 172, f'(assumed {grip:.1f} m/s\u00b2)', 14, G, 'Regular')
    # ---------- right 3: eyes
    if show > 6:
        y = 636; h = 210; panel(im, RX, y, PW, h); s = {'road': ('on the road', G), 'cue': ('cue: look here', OR), 'look': ('looks at the person', OK), 'quiet': ('seen, alert is quiet', OK)}[st]; head_(RX, y, 'Driver\'s eyes (simulated)', s[0], s[1]); vx, vy, vw, vh = RX + 14, y + 40, 224, 140; cv2.rectangle(im, (vx, vy), (vx + vw, vy + vh), LINE, 1); cv2.line(im, (vx, vy + 74), (vx + vw, vy + 74), LINE, 1); [cv2.line(im, (vx + int(vw * .5) + z, vy + 74), (vx + int(vw * .5) + z * 14, vy + vh), LINE, 1, 16) for z in (-6, 6)]
        if target is not None: cv2.circle(im, (vx + int(np.clip(target[0] / CW, .03, .97) * vw), vy + int(np.clip(target[1] / CH, .05, .95) * vh)), 6, (0, 190, 255), -1, 16)
        cv2.circle(im, (vx + int(g[0] / CW * vw), vy + int(g[1] / CH * vh)), 9, (255, 255, 255), 2, 16); lum = float(m.mean()) / 255; T_(RX + 252, y + 58, 'Night comfort', 16, W, 'SemiBold'); T_(RX + 252, y + 84, f'brightness {100 * lum:.0f} %', 15, G, 'Regular'); bar(im, RX + 252, y + 100, 162, 10, lum / .5, (190, 190, 190), .5); T_(RX + 252, y + 130, 'kept below 25 %, so', 15, G, 'Regular'); T_(RX + 252, y + 150, 'it does not dazzle', 15, G, 'Regular')
    # ---------- right 4: wipers
    if show > 7:
        y = 858; h = 206; panel(im, RX, y, PW, h); wp = 'thermal takes over' if ca is not None else 'camera and radar take over' if th is not None else 'both eyes open'; head_(RX, y, 'Wipers (virtual)', wp, OR if ca is not None or th is not None else G)
        for x, s, nm in ((RX + 112, ca, 'Normal camera'), (RX + 316, th, 'Thermal camera')):
            cv2.circle(im, (x, y + 96), 50, (92, 71, 51) if x < RX + 200 else (72, 81, 91), -1, 16); cv2.circle(im, (x, y + 96), 50, (150, 150, 150), 2, 16); cv2.circle(im, (x, y + 96), 21, (19, 15, 13), -1, 16); an = np.radians(-150 + (120 * s / SW if s is not None else 0)); p0 = np.array([x, y + 140.]); p1 = p0 + 84 * np.array([np.cos(an), np.sin(an)]); cv2.line(im, tuple(np.int32(p0)), tuple(np.int32(p1)), (235, 240, 242), 6, 16); T_(x, y + 172, nm, 15, OR if s is not None else G, 'Medium', 'mm')
    # ---------- below the middle: who sees the person now
    if show > 8:
        y = 709; h = 214; panel(im, CX, y, CW, h); veh = mid is None and av in VH; cv_ = VH.get(av); T_(CX + 16, y + 21, 'Who sees the vehicle ahead right now?' if veh else 'Who sees the motorbike right now?' if off else 'Who sees the person right now?', 18, W, 'SemiBold'); v = [('Thermal camera', SG(ra), None, th), ('Normal camera', SC_(ra), None, ca), ('Radar', min((ra['echo'] if ra else 0) / 12, 1), f"{ra['echo'] if ra else 0} echoes", None), ('Memory', 1 / (1 + np.exp(-ra['mem'])) if ra else max(0, 1 - near['pl'][mid][1] / 3) if mid in near['pl'] else 0, None if ra or mid not in near['pl'] else f"{near['pl'][mid][1]:.1f} s ago", None)]
        if veh: v = [('Radar', min(cv_['echo'] / 12, 1), f"{cv_['echo']} echoes", None), ('Normal camera', cv_['cam'] / (cv_['cam'] + .3), None, ca), ('Thermal camera', 0, 'people only', None), ('Memory', .8 if not cv_['echo'] else 0, 'holds it' if not cv_['echo'] else 'not needed', None)]
        for j, (nm, x, s, wi) in enumerate(v): yy = y + 50 + j * 29; T_(CX + 16, yy, nm, 17, W if x > .02 else G); bar(im, CX + 170, yy - 7, 230, 14, x, OR if wi is not None else (255, 170, 0) if nm == 'Memory' else (110, 190, 240), None if (nm == 'Radar' or (veh and nm != 'Normal camera')) else .5); T_(CX + 412, yy, word(x) + ', wiper' if wi is not None and x > .15 else 'wiped' if wi is not None else s or word(x), 16, OR if wi is not None else G, 'Regular')
        J = 1 / (1 + np.exp(-ra['s'])) if ra else 0; yy = y + 50 + 4 * 29 + 6; J = 0 if veh else J; T_(CX + 16, yy, 'All together', 18, Y, 'SemiBold'); veh or bar(im, CX + 170, yy - 9, 230, 18, J, Y, .5); T_(CX + (170 if veh else 412), yy, f"vehicle, {abs(cv_['v']) * 3.6:.0f} km/h, gap {cv_['X'][0]:.0f} m" if veh else 'alarm' if ra else 'from memory' if mid is not None else 'no alarm', 17, Y if ra or veh or mid is not None else G, 'SemiBold'); T_(CX + 285, yy + 21, '' if veh else 'white line = alarm limit', 12, G, 'Regular', 'mm')
        gx, gy, gw, gh = CX + 560, y + 42, 420, 142; T_(gx, y + 21, 'Distance to the vehicle' if veh else 'Distance to the person', 18, W, 'SemiBold'); T_(gx + gw, y + 21, 'last 4 s, white: we need to stop', 13, G, 'Regular', 'rm')
        for r in (0, 20, 40, 60): yy = gy + gh - int(gh * r / 76); cv2.line(im, (gx + 40, yy), (gx + gw, yy), LINE, 1); T_(gx + 32, yy, f'{r} m', 13, G, 'Regular', 'rm')
        last = None; lt = None; px = lambda kk, r: (gx + gw - int((t - kk) / 40 * (gw - 40)), gy + gh - int(gh * min(r, 76) / 76))
        for kk in range(max(k0, k - 40), k + 1):
            p = px(kk, stop(n, DATA[n][kk]['ego'])); lt and kk % 2 and cv2.line(im, lt, p, (225, 225, 225), 2, 16); lt = p; i, s_ = main_person(n, kk)
            if veh: r = CARS[n][kk][av]['X'][0] if av in CARS[n][kk] else None; i, s_ = av, True
            else: r = float(np.linalg.norm(DATA[n][kk]['pl'][i][0])) if i is not None else None
            if r is None: last = None; continue
            p = px(kk, r); c = (235, 205, 150) if veh else col(r / max(DATA[n][kk]['ego'], .5)) if s_ else (0, 170, 255)
            if last and last[1] == i: cv2.line(im, last[0], p, c, 3, 16)
            else: cv2.circle(im, p, 3, c, -1, 16)
            last = (p, i)
        T_(gx + gw, gy + gh + 16, 'now', 12, G, 'Regular', 'rm')
        np_ = len([1 for p in near['vis'] if p['id'] in near['pl'] and near['pl'][p['id']][2] >= 3]); nr = len([1 for i, (X, g_, c) in near['pl'].items() if c >= 4 and g_ > .05]); ti = (('Road', {'wet': 'rain, wet', 'dry': 'dry', 'snow': 'snow'}[road]), ('Our speed', f'{ego * 3.6:.0f} km/h'), ('To stop we need', f'{ds:.0f} m'), ('First found', (f"{fr_['r']:.0f} m" if fr_ else 'nobody')), ('Normal camera alone', ('finds nobody' if not fr_ or not fr_['cam'] or t < fr_['k'] else f"{fr_['cam']:.0f} m") if fr_ else '-'), ('People, vehicles', f'{np_ + nr}, {len(VH)}')); tw = (CW - 5 * 8) / 6
        for j, (u, v) in enumerate(ti): x = int(CX + j * (tw + 8)); cv2.rectangle(im, (x, 931), (int(x + tw), 985), CARD, -1); T_(x + 10, 946, u, 13, G, 'Regular'); T_(x + 10, 968, v, 18, W, 'SemiBold')
    T_(18, 38, 'Night Confidence', 28, W, 'SemiBold'); T_(CX, 38, name, 24, W, 'Medium'); T_(CX + CW, 38, f'{ego * 3.6:.0f} km/h', 28, W, 'SemiBold', 'rm'); T_(1904, 38, {3: 'real speed', 4: '3/4 of real speed', 5: '0.6 of real speed'}[mm] if not head else 'stopped', 17, G, 'Regular', 'rm')
    if head: T_(CX + CW // 2, 1016, head[0], 27, W, 'SemiBold', 'mm'); T_(CX + CW // 2, 1050, head[1], 18, G, 'Regular', 'mm')
    else:
        c = caption(q, t, st, mid, seen, th, ca, slow); T_(CX + CW // 2, 1016, c[0], 27, W, 'SemiBold', 'mm'); T_(CX + CW // 2, 1050, c[1], 18, G, 'Regular', 'mm')
    text(im, L); return im
SPD = 'slowed down'


def caption(q, t, st, mid, seen, th, ca, slow):
    n = SC[q][0]; k = int(t); av = ahead(n, k); ds = stop(n, DATA[n][k]['ego'])
    if mid is not None and not seen: return 'Beside us and out of sight. The memory holds the place.', 'The ring stays on the map while the car drives on.'
    if mid is not None and q == 1: return 'A motorbike overtakes us at about 100 km/h.', 'Speed from the radar, held in the moments without an echo.'
    if mid is not None and st == 'cue': return 'A person at the road. The cue calls the driver\'s eyes.', '~ means: first guess of the distance, still rough.'
    if mid is not None:
        r = float(np.linalg.norm(DATA[n][k]['pl'][mid][0]))
        return ('Closer than our stopping distance now.', 'From here on only slowing down early would have helped.') if r < ds else ('A person ahead, and we could still stop.', 'White line on the road: here we would stand.')
    if ca is not None or th is not None: return 'One eye is wiped, the other one watches.', 'The radar has no wiper.'
    if q == 2: return 'Both cameras almost blind. The radar still drives with us.', 'Every vehicle with its distance and its speed.'
    return {0: ('Heavy rain, almost 60 km/h.', 'The view looks far ahead for people.'), 1: ('70 km/h. A car ahead is faster than we are.', 'Distance and speed come from the radar.'), 3: ('Oncoming cars and a car ahead.', 'All with distance and speed, through rain and glare.')}[q]


INTRO = [('The same screen, now at speed.', 'In the middle: what the driver sees.'), ('New: the stop line.', 'Here we would stand if we braked now: 1 second to react, then braking on a wet road.'), ('New: every vehicle with distance and speed.', 'Measured by the radar, through rain and glare.'), ('New: the numbers below.', 'First found, by the system and by the normal camera alone. And how far we need to stop.')]


def sequence():
    s = [('card0', i, 75) for i in range(75)]; s += [('intro', i) for i in range(len(INTRO) * 84)]
    for q, x in enumerate(SC): N = (x[2] - x[1]) * x[3]; s += [('scene', q, x[1] + i / x[3], i, N) for i in range(N)]
    return s + [('card1', i, 300) for i in range(300)] + [('card2', i, 190) for i in range(190)]
def card(L, i, N):
    im = np.full((1080, 1920, 3), BG, np.uint8); text(im, L); f = max(0, min(1, i / 12, (N - 1 - i) / 10)); return cv2.addWeighted(im, f, np.full_like(im, BG), 1 - f, 0)
LAST = {}
def draw(p):
    if p[0] == 'card0': return card([(960, 470, 'Night Confidence', font(76, 'SemiBold'), W, 'mm'), (960, 550, 'The whole system at speed', font(32), (190, 190, 190), 'mm'), (960, 604, 'Real night recordings, 25 to 70 km/h, Korea, 2025', font(24, 'Regular'), (150, 150, 150), 'mm')], p[1], p[2])
    if p[0] == 'intro':
        j, r = divmod(p[1], 84)
        for z in (j, j + 1):
            if z not in LAST and z > 0: LAST[z] = scene(0, 66., {1: 8.5, 2: 9.5, 3: 10.5, 4: 10.5}[z], INTRO[z - 1])
        if j == 0: b = np.full((1080, 1920, 3), BG, np.uint8)
        else: b = LAST[j]
        f = min(1, r / 9); return cv2.addWeighted(LAST[j + 1], f, b, 1 - f, 0)
    if p[0] == 'scene':
        im = scene(p[1], p[2]); f = min(1, (p[3] + 1) / 8, (p[4] - p[3]) / 8); return im if f >= 1 else cv2.addWeighted(im, f, np.full_like(im, BG), 1 - f, 0)
    c = json.load(open(os.path.join(H1, 'fast_check.json'))); L = [(110, 90, 'Checked against the true distances of the recordings', font(38, 'SemiBold'), W, 'lm')]
    if p[0] == 'card1':
        h = c['Heavy rain']; v = [c[x[4]] for x in SC]; f1 = lambda q, i: ' to '.join(f'{z:.1f}' for z in sorted({x[q][i] for x in v if x[q]})[::max(len({x[q][i] for x in v if x[q]}) - 1, 1)])
        for j, (a_, b_, e_) in enumerate((('Heavy rain: person first found', '62 m or more', 'true distance when the labels begin'), ('We needed to stop from 58 km/h', f"{h['first']['1']['stop']} m" if '1' in h['first'] else '42 m', 'wet road, assumed grip'), ('The normal camera alone', 'never found the person', 'in this drive'), ('Vehicle speed, typical error', f"{f1('vehicle_speed_km_h', 0)} km/h", 'four drives'), ('Vehicle distance, typical error', f"{f1('vehicle_distance', 0)} m", 'against the middle of the vehicle'), ('Person distance, typical error', f"{f1('person_seen', 0)} m", 'the first second is rough, up to 20 m too near'))): L += [(110, 210 + j * 105, a_, font(30), W, 'lm'), (900, 210 + j * 105, b_, font(38, 'SemiBold'), Y, 'lm'), (1370, 210 + j * 105, e_, font(20, 'Regular'), G, 'lm')]
        return card(L + [(110, 900, 'Four chosen drives. This shows how it works at speed, it is not a count of how often it works.', font(22, 'Regular'), G, 'lm')], p[1], p[2])
    return card([(160, 300 + i * 56, s, font(28), W, 'lm') for i, s in enumerate(('Calculated afterwards from recorded drives. Not live and not a driving aid.', 'Sensor readings are real. The driver\'s eyes and the wipers are simulated.', 'The stop line assumes 1 second to react and an assumed grip of the road.', 'Our own speed comes from the recording, as a car would know it from its wheels.', 'Some boxes are false alarms.'))] + [(160, 640, 'Data: DSERT-RoLL dataset (Jeong et al.), CC BY-NC 4.0, pictures modified. Number plates and faces cannot be read.', font(21, 'Regular'), G, 'lm'), (160, 674, 'Independent student project by Saga Dileep Sai, made with AI help.', font(21, 'Regular'), G, 'lm')], p[1], p[2])


if __name__ == '__main__':
    seq = sequence(); part = REST and '/' in REST[0]; i, m = [int(v) for v in REST[0].split('/')] if part else (0, 1); cut = [len(seq) * j // m for j in range(m + 1)]; my = [seq[int(float(s) * 30)] for s in REST] if REST and not part else seq[cut[i]:cut[i + 1]]
    for q in sorted({p[1] for p in my if p[0] == 'scene'} | ({0} if any(p[0] == 'intro' for p in my) else set())): prepare(SC[q][0])
    print(len(seq) / 30, 's', flush=True)
    if REST and not part: [cv2.imwrite(f'{OUT}_{float(s):05.1f}.jpg', draw(p), [1, 93]) for s, p in zip(REST, my)]
    else:
        w = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1920x1080', '-r', '30', '-i', '-', '-vf', 'scale=out_color_matrix=bt709', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', OUT + '.part.mp4'], stdin=subprocess.PIPE)
        for p in my: w.stdin.write(draw(p).tobytes())
        w.stdin.close(); assert w.wait() == 0; os.replace(OUT + '.part.mp4', OUT)
