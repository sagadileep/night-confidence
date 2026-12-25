"""readings for the fast-car film: people as in readings.py, plus cars and other moving things from radar and normal camera
usage: python readings_fast.py <data> <detections ten drives> <detections exam drives> <blade.json> <blade2.json> <out.pkl>"""
import sys, os, json, pickle; H1 = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H1, '..', 'wiper'); sys.path.insert(0, W); B2, OUTF = sys.argv[5:7]; sys.argv = sys.argv[:5]
import blade; SN = 'Heavy_Snow/2025_02_12_05_26_58'; blade.SNOW.append(SN)
import test as Q; from test import *
for k, v in json.load(open(B2)).items(): Q.bd[k].update(v)
FD = ['Clear/2025_06_27_02_07_01', 'Heavy_Rain/2025_07_16_23_28_52', SN, 'Light_Rain/2025_07_16_21_16_02']


def speed(d, k):
    """own speed as the car knows it from its wheels; here from the recorded movement of the last 0.3 s"""
    a = max(k - 3, 0); b = k if k else 3; return float(np.linalg.norm(d.pose[b][:3, 3] - d.pose[a][:3, 3]) / (d.t[b] - d.t[a]))
RR = {}
def radar_own(d, k):
    """radar with the own speed as support: still echoes must fit it within 10 %"""
    if (d.name, k) in RR: return RR[(d.name, k)]
    r = np.load(os.path.join(ROOT, d.F[k]['sensor']['radar_path'])); X = np.stack([r['x'], r['y'], r['z']], 1).astype(float); D_ = np.linalg.norm(X, axis=1); ok = D_ > 2; X, D_, vd = X[ok], D_[ok], r['doppler'][ok].astype(float); A = X[:, :2] / D_[:, None]; o = speed(d, k); v = np.array([0., -o])
    for _ in range(3):
        m = abs(A @ v - vd) < .4 + .05 * o
        if m.sum() < 15: break
        n = np.linalg.lstsq(A[m], vd[m], rcond=None)[0]
        if np.linalg.norm(n - [0., -o]) > .1 * o + .4: break
        v = n
    R = dict(d.radar(k)); R['res'] = vd - A @ v; R['own'] = o; RR[(d.name, k)] = R; return R


def things(d, k, cam):
    """moving groups of radar echoes, and cars of the normal camera with the distance and speed the radar gives them"""
    R = radar_own(d, k); K = d.Kt; q = np.stack([(R['u'] - K[0, 2]) / K[0, 0] * R['z'], (R['v'] - K[1, 2]) / K[1, 1] * R['z'], R['z']], 1); X = (q - d.Lt[:3, 3]) @ d.Lt[:3, :3]; c = X @ d.Lc[:3, :3].T + d.Lc[:3, 3]; z = np.maximum(c[:, 2], .1); U, V = c[:, 0] / z * d.Kc[0, 0] + d.Kc[0, 2], c[:, 1] / z * d.Kc[1, 1] + d.Kc[1, 2]; r = np.hypot(X[:, 0], X[:, 1]); o = []
    use = np.zeros(len(r), bool); road = (X[:, 2] > -1.6) & (X[:, 2] < 1.5) & (X[:, 0] > 2)
    mv = road & (abs(R['res']) > 2.); idx = np.flatnonzero(mv); lab = -np.ones(len(r), int); g = 0
    for i in idx:
        if lab[i] >= 0: continue
        st = [i]; lab[i] = g
        while st:
            j = st.pop(); n = idx[(lab[idx] < 0) & (np.hypot(*(X[idx, :2] - X[j, :2]).T) < 2.5) & (abs(R['res'][idx] - R['res'][j]) < 1.5)]; lab[n] = g; st += list(n)
        g += 1
    for i in range(g):
        m = lab == i
        if m.sum() >= 6: o.append(dict(X=np.median(X[m], 0), v=float(np.median(R['res'][m])), n=int(m.sum()), box=None, cam=0.))
    for s, cl, *b in cam:
        if cl < 2 or s < .3 or b[3] - b[1] < 14: continue
        w = b[2] - b[0]; near = [t for t in o if t['box'] is None and b[0] - .15 * w < d.Kc[0, 0] * (lambda p: p[0] / p[2])(d.Lc[:3, :3] @ t['X'] + d.Lc[:3, 3]) + d.Kc[0, 2] < b[2] + .15 * w]; guess = d.Kc[1, 1] * 1.5 / (b[3] - b[1])
        near = [t for t in near if .5 < t['X'][0] / guess < 2.]
        if near: t = min(near, key=lambda t: abs(np.log(t['X'][0] / guess))); t['box'], t['cam'] = b, s; continue
        m = road & ~mv & (U > b[0] + .1 * w) & (U < b[2] - .1 * w) & (V > b[1]) & (V < b[3] + 5) & (r > guess * .6) & (r < guess * 1.6)
        if m.sum() >= 3: o.append(dict(X=np.median(X[m], 0), v=0., n=int(m.sum()), box=b, cam=s))
    return o


if __name__ == '__main__':
    Q.CL = {n: [(world(n, None, 0, False)[0], set())] for n in OLD + [SN]}; Q.CV = {e: {n: [covered(n, e, st) for st in (1, 6, 11, 16)] for n in OLD} for e in 'CH'}; print('ready', flush=True); Q.mod = {}; m = learn(OLD)
    for n in FD: Q.mod[n] = m if n == SN else learn([o for o in OLD if o != n])
    Q.EVERY = 40; out = {}
    for n in FD:
        d = D[n]; O, bl = world(n, 'blade', 0, True); P = strength(d, Q.mod[n], O, True); M = memory(d, O, P); E = Bridge(d); fr = []
        for k in range(d.n):
            C = M[k]; q = second(d, Q.mod[n], O[k], C, True); al = [x for x in pick(q, C) if x[0] > 0]; E.step(k, al, k in bl, O[k]); pl = E.places(k) if k in bl else []; L = []
            for x in al:
                c = min(zip(q, C), key=lambda t: abs(t[0] - x[0]) + sum(abs(a - b) for a, b in zip(t[1]['b'], x[2:6])))[1]; R = radar_own(d, k); b = c['b']; z = c['z']; h = b[3] - b[1]; e = 5.3; s = (R['u'] > b[0] - e) & (R['u'] < b[2] + e) & (R['v'] > b[1] - .3 * h - e) & (R['v'] < b[3] + .2 * h + e) & (R['z'] > z * .7) & (R['z'] < z * 1.35); mv = s & (abs(R['res']) > .4)
                L.append(dict(b=x[2:6], s=float(x[0]), old=c.get('old', 0.), rain=c.get('rain', 0.), cam=c.get('cam', 0.), echo=int(s.sum()), move=float(np.median(R['res'][mv])) if mv.any() else None, rz=x[6], ghost='ghost' in c, mem=float(c['mem']), age=int(c['age'])))
            wiped_cam = (k - 20) % 40 < 4; fr.append(dict(al=L, pl=[p[2:6] for p in pl], th=O[k]['th'], ca=O[k]['ca'], ego=speed(d, k), res=radar_own(d, k)['res'].astype(np.float32), cars=things(d, k, bd['cam'].get(f'{n}/{k}', []) if wiped_cam else dets['cam'][f'{n}/{k}'])))
        out[n] = fr; print(n, 'people', sum(len(f['al']) for f in fr), 'things', sum(len(f['cars']) for f in fr), flush=True)
    pickle.dump(out, open(OUTF, 'wb'))
    # check against the labels
    for n in FD:
        d = D[n]; T = {}; hit = []; tot = 0
        for k in range(d.n):
            a = d.F[k]['annos']
            for nm, i, g in zip(a['name'], a['obj_ids'], a['gt_boxes_livox']):
                if str(nm) == 'Vehicle': T.setdefault(str(i), {})[k] = np.array(g[:3], float)
        for i, tr in T.items():
            for k, g in tr.items():
                if not 5 < np.hypot(*g[:2]) < 80 or g[0] < 3 or abs(np.degrees(np.arctan2(g[1], g[0]))) > 30: continue
                tot += 1; w = lambda kk: (d.pose[kk] @ np.append(tr[kk], 1))[:2]; ks = [kk for kk in (k - 3, k + 3) if kk in tr]; sp = None
                if len(ks) == 2: vv = (w(ks[1]) - w(ks[0])) / (d.t[ks[1]] - d.t[ks[0]]); u = d.pose[k][:2, :2] @ (g[:2] / np.hypot(*g[:2])); sp = float(vv @ u)
                c = [t for t in out[n][k]['cars'] if np.hypot(*(t['X'][:2] - g[:2])) < 4]
                if c: t = min(c, key=lambda t: np.hypot(*(t['X'][:2] - g[:2]))); hit.append((abs(np.hypot(*t['X'][:2]) - np.hypot(*g[:2])), abs(t['v'] - sp) * 3.6 if sp is not None else np.nan))
        fa = sum(1 for k in range(d.n) for t in out[n][k]['cars'] if t['X'][0] < 80 and all(np.hypot(*(t['X'][:2] - np.array(g[:2]))) > 5 for g in d.F[k]['annos']['gt_boxes_livox']))
        print(n, 'labelled car moments', tot, 'found', len(hit), 'distance off %.1f m' % np.median([h[0] for h in hit]) if hit else '', 'speed off %.1f km/h' % np.nanmedian([h[1] for h in hit]) if hit else '', 'without label', fa, 'in', d.n)
