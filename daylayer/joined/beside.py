"""Test C: people beside the car, outside the thermal picture, kept by memory. Rules: RULES.md
usage: python beside.py <data folder> <folder with detections>"""
import joined as J, json, os, numpy as np, collections
from joined import *; from memory import Memory
J.WIDE = True; dets = {k: json.load(open(os.path.join(DET, k + '.json'))) for k in ('old', 'rain', 'cam')}; D = {n: Drive(n) for n in T}; [d.full() for d in D.values()]
O = {n: candidates(D[n], dets) for n in T}; R = run(D, O, ('cam', 'radar', 'memory'), every=1); TH = json.load(open('results/scores2.json'))['B whole view']['JOINED']['threshold']
hit = []; false = []; places = 0; pics = 0; per = collections.defaultdict(list)
for n in T:
    d = D[n]; E = Memory(d)
    for k in range(d.n):
        E.step(k, [x for x in R[f'{n}/{k}'] if x[0] > TH]); TR = E.TR; W, Wi, car, t = d.pose[k], E.Wi, d.pose[k][:3, 3], d.t[k]
        an = d.F[k]['annos']; W3 = [(W @ np.append(np.array(g[:3], float), 1))[:2] for nm, g in zip(an['name'], an['gt_boxes_livox']) if str(nm) in ('Pedestrian', 'Bike')]
        for s in TR:
            if s['k'] == k and any(np.linalg.norm(s['X'] - p) < 4 for p in W3): s['real'] = True
        if k % 3: continue
        pics += 1; an = d.F[k]['annos']; P = [(np.array(g[:2], float), str(i), br[2] >= 1, ok) for nm, i, g, br, ok in zip(an['name'], an['obj_ids'], an['gt_boxes_livox'], an['gt_boxes_rgb'], an['thermal_seen']) if str(nm) in ('Pedestrian', 'Bike')]; M = []
        for s in TR:
            if s['n'] < 2: continue
            X = (Wi @ np.append(np.append(s['X'], car[2]), 1))[:2]; r = np.linalg.norm(X); a = np.degrees(np.arctan2(X[1], X[0]))
            if X[0] > 0 and r <= 60 and abs(a) <= 62: u = d.proj(np.append(X, -.8))[0]; M.append((X, u < 0 or u > 480, t - s['t'], bool(s.get('real')), id(s)))
        for X, i, cam, ok in P:
            if ok or np.linalg.norm(X) > 60: continue
            e = min([np.linalg.norm(X - m[0]) for m in M], default=99.); hit.append((n, k, i, bool(cam), round(float(np.linalg.norm(X)), 1), round(float(e), 1))); per[(n, i)].append(round(float(e), 1))
        for X, out, age, real, sid in M:
            if out: places += 1; false.append((n, k, round(float(X[0])), round(float(X[1])), round(age, 1), real, sid)) if all(np.linalg.norm(X - p[0]) > 4 for p in P) else None
for a, b in per.items(): print(a, 'error in m:', b)
g = lambda f: [int(sum(h[5] <= 2 for h in hit if f(h))), sum(1 for h in hit if f(h))]
S = dict(beside_the_car=g(lambda h: True), outside_both_cameras=g(lambda h: not h[3]), people=[sum(any(e <= 2 for e in v) for v in per.values()), len(per)], median_error_m=float(np.median([h[5] for h in hit])), kept_places=places, false_memories=len(false), of_these_labelled_as_a_person_before=sum(f[5] for f in false), pictures=pics, false_seconds=round(len(false) * .3, 1), drive_seconds=round(pics * .3)); print(S); print(collections.Counter(f[0] for f in false), false[:12]); print('different places never labelled:', len({f[6] for f in false if not f[5]}), 'labelled before:', len({f[6] for f in false if f[5]})); json.dump(dict(S, moments=hit, false=[f[:6] for f in false]), open('results/beside.json', 'w'), indent=1)
