"""cuts the pieces for eye_test.py: clear view as pictures, the live system's own dangers, first picture with a labelled person.
usage: python pack_eye_test.py <folder with new/ known/ quiet/ drives> <data with labels> <detections.json ...> <out>"""
import sys, os, json, numpy as np, cv2
SRC, LAB, OUT = sys.argv[1], sys.argv[2], sys.argv[-1]; FILES = sys.argv[3:-1]; H = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0], SRC]; sys.path[:0] = [H, os.path.join(H, '..', 'thermal_rain')]
import live, rain; from brain import Drive, Joined, Places
live.CW, live.CH = 1440, 900; live.my.update(clear=True, light=1.); TOP, VH = 70, 760; S = .75
P = [('new/a', 10, 72, 'person'), ('new/b', 0, 46, 'person'), ('new/c', 86, 134, 'person'), ('new/d', 74, 112, 'person'), ('new/e', 0, 40, 'person'), ('known/1_heavy_rain', 20, 84, 'person'), ('known/4_light_rain', 5, 65, 'person'), ('known/4_light_rain', 75, 123, 'person'), ('known/2_dry_people', 50, 116, 'practice')] + [(f'quiet/q{i}', 2, 70 - 4 * (i % 4), 'seen by us' if i == 3 else 'quiet') for i in range(7)]      # q3: a real person without a label, found by our system and checked by eye
DET = {n: {} for n in ('old', 'rain', 'cam')}
for f in FILES:
    for n, v in json.load(open(f)).items(): DET[n].update(v)
M = []
for i, (f, k0, k1, kind) in enumerate(P):
    d = Drive(os.path.join(SRC, f)); B, V, W = Joined(d), Places(d), live.View(d); L = None if kind in ('quiet', 'seen by us') else rain.Safe(open(os.path.join(LAB, d.name, 'label.pkl'), 'rb')).load()['info']; o = os.path.join(OUT, f'p{i:02d}'); os.makedirs(o, exist_ok=True); G, first, seen = [], 0. if kind == 'seen by us' else None, []; kind = 'person' if kind == 'seen by us' else kind
    for k in range(k1):
        th = cv2.imread(d.file('thermal', k), 0); R = d.radar(k); q = {n: DET[n][f'{d.name}/{k}'] for n in DET}; ppl, _ = V.step(k, B.step(k, th, q, R), R, q['cam'], d.m['limit']); ego = d.speed(k); m, _s = W.make(cv2.imread(d.file('rgb', k)), th)
        if k < k0: continue
        cv2.imwrite(os.path.join(o, f'{k - k0:03d}.jpg'), m[TOP:TOP + VH], [cv2.IMWRITE_JPEG_QUALITY, 88]); D = []
        for p in ppl:
            r = float(np.linalg.norm(p['X']))
            if p['ride'] > ego + 1: continue
            if p['a'] and p['n'] >= 3 and r < 75: b = [v * S for v in d.th2cam(p['a']['b'])]; D.append(dict(id=int(p['id']), sec=round(r / max(ego, .5), 2), x=round((b[0] + b[2]) / 2, 1), y=round((b[1] + b[3]) / 2 - TOP, 1), r=round((b[3] - b[1]) / 2, 1), out=0))
            elif not p['a'] and p['n'] >= 4 and p['age'] > .05 and -4 < p['X'][0] and r < 20: sd = -1 if p['X'][1] > 0 else 1; D.append(dict(id=int(p['id']), sec=round(r / max(ego, .5), 2), x=30 if sd < 0 else 1410, y=400, r=20, out=sd))
        old = {g['id'] for g in D if g['out']} if k == k0 else old; D = [g for g in D if g['id'] not in old]; G.append(D)      # somebody passed before the piece starts does not belong to it
        if L is not None:
            a = L[k]['annos']; t = [b for nm, X, b in zip(a['name'], a['gt_boxes_livox'], a['gt_boxes_rgb']) if 'ehicle' not in str(nm) and b[2] >= 1 and X[0] > 2 and np.hypot(X[0], X[1]) <= 60 and TOP < b[1] * S + b[3] * S / 2 < TOP + VH]; seen.append(len(t))
            if t and first is None: first = float(d.t[k] - d.t[k0])
    call = next((k for k, q in enumerate(G) if any(g['sec'] < 5.5 or g['out'] for g in q)), None); M.append(dict(id=f'p{i:02d}', kind=kind, new=not f.startswith('known'), drive=d.name, n=k1 - k0, t=[round(float(v - d.t[k0]), 3) for v in d.t[k0:k1]], first=first, dangers=G)); print(M[-1]['id'], f, kind, k1 - k0, 'first person', first, 'first call', call, 'people pictures', sum(v > 0 for v in seen), flush=True)
json.dump(M, open(os.path.join(OUT, 'pieces.json'), 'w'))
