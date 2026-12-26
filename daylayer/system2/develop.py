"""choosing the parts of system 2: weights from the ten old drives, looked at only on the 32 exam drives. usage: python develop.py <data> <ten> <exam> <cache>"""
import sys, os, json, pickle; ROOT_, TEN, EX, CA = sys.argv[1:5]; sys.argv = sys.argv[:3]
import system2 as S; from system2 import *
def glass(folder, dets):                                 # finds through the magnifying glass, if there
    import glob
    for n in ('zold', 'zrain', 'zcam'):
        q = {}; [q.update(json.load(open(f))) for f in glob.glob(os.path.join(folder, n + '_*.json'))]
        if q: dets[n] = q
    return dets
def load(CA, TEN, EX, names=None, glas=None):
    E = json.load(open(os.path.join(HERE, '..', 'joined', 'night_exam_drives.json'))); N = E['snow'] + E['rain'] + E['dry']; rd = lambda f: {k: json.load(open(os.path.join(f, k + '.json'))) for k in ('old', 'rain', 'cam')}; do, dn = rd(TEN), rd(EX); D, O = {}, {}
    if glas: glass(glas, do); glass(glas, dn)
    os.makedirs(CA, exist_ok=True)
    for n in names or list(T) + N:
        D[n] = Drive(n); D[n].full(); f = os.path.join(CA, n.replace('/', '_') + '.pkl')
        if not os.path.exists(f): pickle.dump(candidates(D[n], do if n in T else dn), open(f + '.p', 'wb')); os.replace(f + '.p', f)
        O[n] = pickle.load(open(f, 'rb'))
    return E, N, D, O
def count(R, drives, D):
    """strength of each labelled person and of each false alarm"""
    G, FA, n = [], [], 0
    for key, X in R.items():
        s, k = key.rsplit('/', 1)
        if s not in drives: continue
        n += 1; a = D[s].F[int(k)]['annos']; gt = []
        for nm, i, g, br, bt, ok in zip(a['name'], a['obj_ids'], a['gt_boxes_livox'], a['gt_boxes_rgb'], a['gt_boxes_thermal'], a['thermal_seen']):
            if str(nm) not in ('Pedestrian', 'Bike') or bt[2] < 1: continue
            t = [bt[0], bt[1], bt[0] + bt[2], bt[1] + bt[3]]; r = float(np.hypot(g[0], g[1])); gt.append([t, r, bool(ok and r <= 60 and t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385), 0., str(i)])
        X = [x for x in sorted(X, key=lambda x: -x[0]) if 0 <= (x[2] + x[4]) / 2 <= 480]; used, ug = set(), set()
        for o, c, i, j in sorted(((iou(x[2:6], g[0]), x[0], i, j) for i, g in enumerate(gt) for j, x in enumerate(X)), key=lambda t: -t[1]):
            if o >= .3 and i not in ug and j not in used: ug.add(i); used.add(j); gt[i][3] = c
        for j, x in enumerate(X):
            if j in used or any(iou(x[2:6], g[0]) > .1 for g in gt) or any(iou(x[2:6], X[m][2:6]) > .3 for m in range(j)): continue
            FA.append((x[0], key, x[2:6]))
        G += [(s, g[1], g[3], g[4], key) for g in gt if g[2]]
    return G, sorted(FA, reverse=True), n


def summary(R, D, E, N, fx=None):
    G, F, n = count(R, E['snow'], D); l = F[int(.1 * n)][0] if len(F) > .1 * n else 0.; l5 = F[int(.05 * n)][0] if len(F) > .05 * n else 0.; Ga, Fa, na = count(R, N, D); la = Fa[int(.1 * na)][0]; la3 = Fa[int(.03 * na)][0]; sh = lambda t, g=G: round(100 * float(np.mean([x[2] > t for x in g])), 1)
    o = dict(snow_equal=sh(l), snow_half=sh(l5), all_equal=sh(la), all_3_in_100=sh(la3)); o.update({'fixed': (sh(fx), round(sum(f[0] > fx for f in Fa) / na, 3))} if fx else {}); return o
def ap(R, D, N):
    """one number over the whole range from 1 false alarm in 100 to 3 in 10 pictures"""
    G, F, n = count(R, N, D); return round(100 * float(np.mean([np.mean([g[2] > F[min(int(r * n), len(F) - 1)][0] for g in G]) for r in np.geomspace(.01, .3, 12)])), 1)
if __name__ == '__main__':
    import time; t0 = time.time(); E, N, D, O = load(CA, TEN, EX); print('ready', round(time.time() - t0), flush=True)
    old = json.load(open(os.path.join(EX, 'finds.json'))); old = {k: v for k, v in old['JOINED'].items() if int(k.rsplit('/', 1)[1]) % 3 == 0}; print('old system'.ljust(34), summary(old, D, E, N), 'range', ap(old, D, N), flush=True)
    for nm, kw in (('new, single pictures', dict(mem=False)), ('new, single, no light', dict(mem=False, light=False)), ('new, memory, no light', dict(light=False)), ('new, memory', {}), ('new, memory, trees', dict(boost=True))):
        s = System(D, O, list(T), **kw); R = {}; [R.update(s.run(D[n], O[n])) for n in N]; print(nm.ljust(34), summary(R, D, E, N), 'range', ap(R, D, N), round(time.time() - t0), 's', flush=True)
