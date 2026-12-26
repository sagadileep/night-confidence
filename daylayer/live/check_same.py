"""does the live brain give the same finds as the tested system? usage: python check_same.py <packed drives> <ten>"""
import sys, os, json, time; from brain import *; P, TEN = sys.argv[1:3]; dets = {k: json.load(open(os.path.join(TEN, k + '.json'))) for k in ('old', 'rain', 'cam')}; old = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'joined', 'results', 'joined_thermal_picture.json')))
for f in sorted(os.listdir(P)):
    d = Drive(os.path.join(P, f)); B, V = Joined(d), Places(d); w = []; n = 0; tm = [0, 0, 0]
    for k in range(d.n):
        th = cv2.imread(d.file('thermal', k), 0); t0 = time.time(); R = d.radar(k); t1 = time.time(); x = B.step(k, th, {q: dets[q][f'{d.name}/{k}'] for q in dets}, R); t2 = time.time(); V.step(k, x, R, dets['cam'][f'{d.name}/{k}'], d.m['limit']); t3 = time.time(); tm = [a + b for a, b in zip(tm, (t1 - t0, t2 - t1, t3 - t2))]
        if k % 3: continue
        o = old[f'{d.name}/{k}']; n += len(o); w.append(abs(len(o) - len(x)) + max([abs(a[0] - b['s']) + max(abs(p - q) for p, q in zip(a[2:6], b['b'])) for a, b in zip(o, x)], default=0))
    print(f, 'pictures', len(w), 'finds', n, 'biggest difference', round(max(w), 6), 'ms: radar, joining, places', [round(1000 * v / d.n, 1) for v in tm])
