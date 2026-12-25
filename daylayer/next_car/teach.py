"""Teaches the thermal detector the thermal camera of this car. Rules: RULES_TEACH.md. Runs on the own computer (NVIDIA card). Can be stopped and started again.
usage: python teach.py <fog_night> <found> <test folder with lists> <start.pt> <teach folder>"""
import sys, os, json, time, shutil, numpy as np, cv2
sys.path.insert(0, sys.argv[3]) if len(sys.argv) > 3 else None
from fog import *
R1, R2, SIZE, SMALL = int(os.environ.get('T_R1', 12)), int(os.environ.get('T_R2', 24)), int(os.environ.get('T_SIZE', 960)), os.environ.get('T_CPU')


def split(A):
    """by recording: 70 % for teaching the detector, 30 % kept back for the joining weights"""
    r = sorted({k[:19] for k in A.keys if A.when[k] == 'learn'}); r = np.random.default_rng(5).permutation(r).tolist(); t = set(r[:round(.7 * len(r))])
    return [k for k in A.keys if A.when[k] == 'learn' and k[:19] in t], [k for k in A.keys if A.when[k] == 'learn' and k[:19] not in t]


def line_up(T, F, side, mn=.5):
    """which find belongs to which labelled person: height and size must fit, to the side a little is allowed. One find per person"""
    pr = sorted(((near(f[2:], t, side) - .006 * abs(f[2] + f[4] - t[0] - t[2]) / 2 + .15 * f[0], i, j) for i, t in enumerate(T) for j, f in enumerate(F) if near(f[2:], t, side) >= mn), reverse=True); u, w = {}, set()
    for o, i, j in pr:
        if i in u or j in w or any(iou(F[j][2:], F[q][2:]) > .5 for q in w): continue
        u[i] = j; w.add(j)
    return u


def cover(im, b, keep):
    """paints over a place where the label does not tell exactly enough where somebody is; lined-up people stay"""
    x0, y0, x1, y1 = max(int(b[0]), 0), max(int(b[1]), 0), min(int(b[2]) + 1, TW), min(int(b[3]) + 1, TH)
    if x1 - x0 < 2 or y1 - y0 < 2: return
    m = np.ones((y1 - y0, x1 - x0), bool)
    for k in keep: m[max(int(k[1]) - 2 - y0, 0):max(int(k[3]) + 3 - y0, 0), max(int(k[0]) - 2 - x0, 0):max(int(k[2]) + 3 - x0, 0)] = False
    row = im[y0:y1].astype(np.float32); a = np.median(row, 1)[:, None]; n = np.random.default_rng(x0 * 1000 + y0).normal(0, 1.5, m.shape); im[y0:y1, x0:x1][m] = np.clip(np.broadcast_to(a, m.shape) + n, 0, 255)[m].astype(np.uint8)


def build(A, G, K, det, out, name):
    d = os.path.join(out, name); [os.makedirs(os.path.join(d, x), exist_ok=True) for x in ('images', 'labels')]; L = []; s = dict(further_to_the_side=0, on_vehicles_learned_as_nobody=0, people=0, lined_up=0, covered=0, unlabelled_strong_covered=0)
    for k in K:
        G.moment(A.vs(k)); P, N = A.labels(k); T = [G.box(b, z) for b, z, r, o in P]; T = [t for t in T if t[2] > 4 and t[0] < TW - 4 and t[3] > 4 and t[1] < TH - 4 and t[3] - t[1] >= 8]; F = [f for f in det(k) if f[0] >= .05]; u = line_up(T, F, G.side * 1.3)
        rt, rf = [i for i in range(len(T)) if i not in u], [j for j, f in enumerate(F) if f[0] > .5 and all(iou(f[2:], F[q][2:]) < .4 for q in u.values())]      # strong finds of the right size and height may be further to the side
        for i, j in line_up([T[i] for i in rt], [F[j] for j in rf], 60., .55).items(): u[rt[i]] = rf[j]; s['further_to_the_side'] += 1
        cars = [G.box(b, z) for b, z in A.vehicles(k)]; pos = [F[j][2:] for j in u.values()]; im = A.thermal(k).copy(); e = G.side * 1.3
        for i, t in enumerate(T):
            if i not in u: cover(im, [t[0] - e, t[1] - 3, t[2] + e, t[3] + 3], pos); s['covered'] += 1
        for b, z in N: t = G.box(b, z); cover(im, [t[0] - e, t[1] - 2, t[2] + e, t[3] + 2], pos)
        for f in F:                                      # strong finds without a label may be people the labels do not know; on a labelled car they are not
            if f[0] <= .6 or any(iou(f[2:], p) >= .3 for p in pos): continue
            if any(inside(f[2:], [v[0] - e, v[1] - 5, v[2] + e, v[3] + 5]) > .6 for v in cars) and all(near(f[2:], t, 60.) < .25 for t in T): s['on_vehicles_learned_as_nobody'] += 1; continue
            cover(im, [f[2] - 2, f[3] - 2, f[4] + 2, f[5] + 2], pos); s['unlabelled_strong_covered'] += 1
        s['people'] += len(T); s['lined_up'] += len(u); p = os.path.join(d, 'images', k + '.png'); cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]); L.append(os.path.abspath(p))
        rows = []
        for b in pos: x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], TW), min(b[3], TH); rows.append(f'0 {(x0 + x1) / 2 / TW:.6f} {(y0 + y1) / 2 / TH:.6f} {(x1 - x0) / TW:.6f} {(y1 - y0) / TH:.6f}')
        open(os.path.join(d, 'labels', k + '.txt'), 'w').write('\n'.join(rows))
    open(os.path.join(d, 'train.txt'), 'w').write('\n'.join(L)); open(os.path.join(d, 'val.txt'), 'w').write('\n'.join(L[::40])); print(name, 'pictures', len(L), s, flush=True); json.dump(s, open(os.path.join(d, 'counts.json'), 'w')); return d


def train(d, start, out, name, rounds):
    from ultralytics import YOLO
    import torch; done = os.path.join(out, name + '.pt'); run = os.path.join(os.path.abspath(out), 'runs'); last = os.path.join(run, name, 'weights', 'last.pt')
    if os.path.exists(done): return done
    n = YOLO(start).names; y = os.path.join(d, 'data.yaml'); json.dump({'path': os.path.abspath(d), 'train': 'train.txt', 'val': 'val.txt', 'names': {int(k): v for k, v in n.items()}}, open(y, 'w'))
    if os.path.exists(last):
        print(name, 'goes on where it stopped', flush=True); m = YOLO(last)
        try: m.train(resume=True)
        except AssertionError as e: print('already complete:', str(e)[:80], flush=True)
    else:
        for b in ((2,) if SMALL else (6, 4, 2)):
            try:
                m = YOLO(start); m.train(data=y, epochs=rounds, imgsz=SIZE, batch=b, device='cpu' if SMALL else 0, cos_lr=True, close_mosaic=4, patience=0, seed=1, hsv_h=0, hsv_s=0, hsv_v=.3, project=run, name=name, exist_ok=True, workers=0 if SMALL else 2, cache=False if SMALL else 'ram', plots=False, val=False); break
            except RuntimeError as e:
                if 'out of memory' not in str(e).lower() or b == 2: raise
                print('card memory is too small for', b, 'pictures at once, trying fewer', flush=True); shutil.rmtree(os.path.join(run, name), ignore_errors=True); torch.cuda.empty_cache()
    shutil.copy(last, done + '.part'); os.replace(done + '.part', done); return done


def finds(A, weights, K, f):
    """like finds.py: every find of the new detector, kept picture by picture"""
    from ultralytics import YOLO
    have = {json.loads(l)[0]: json.loads(l)[1] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else {}; todo = [k for k in K if k not in have]; m = YOLO(weights) if todo else None; t0 = time.time()
    with open(f, 'a') as o:
        for i, k in enumerate(todo):
            r = m.predict(cv2.cvtColor(A.thermal(k), cv2.COLOR_GRAY2BGR), imgsz=(SIZE * 4 // 5, SIZE), conf=.02, iou=.7, classes=[0, 1], device='cpu' if SMALL else 0, verbose=False)[0]; have[k] = [[round(float(q), 3), int(c), *[round(float(v), 1) for v in b]] for q, c, b in zip(r.boxes.conf, r.boxes.cls, r.boxes.xyxy)]; o.write(json.dumps([k, have[k]]) + '\n')
            if i % 100 == 99: print(f'  finding people: {i + 1} of {len(todo)}, about {(time.time() - t0) / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left   ', end='\r', flush=True)
    print(); return have


if __name__ == '__main__':
    ROOT, FOUND, LI, START, OUT = sys.argv[1:6]; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if not SMALL:
        import torch
        if not torch.cuda.is_available(): raise SystemExit('STOP: PyTorch does not see the NVIDIA card. Copy this line to Claude.')
        print('Card:', torch.cuda.get_device_name(0), f'{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB', flush=True)
    A = Data(ROOT, FOUND, LI); G = Geometry(*json.load(open(os.path.join(FOUND, 'lens.json')))); TK, BK = split(A); json.dump({'teach': TK, 'back': BK}, open(os.path.join(OUT, 'split.json'), 'w')); print('teaching with', len(TK), 'pictures, kept back', len(BK), flush=True)
    both = lambda k: A.D['old'][k] + A.D['rain'][k]
    if not os.path.exists(os.path.join(OUT, 'round1.pt')): build(A, G, TK, both, OUT, 'data1') if not os.path.exists(os.path.join(OUT, 'data1', 'counts.json')) else None
    w1 = train(os.path.join(OUT, 'data1'), START, OUT, 'round1', R1); print('ROUND 1 OF 2 READY', flush=True); f1 = finds(A, w1, TK, os.path.join(OUT, 'finds1.jsonl'))
    if not os.path.exists(os.path.join(OUT, 'data2', 'counts.json')): build(A, G, TK, lambda k: f1[k] + [[q * .8, *b] for q, *b in both(k)], OUT, 'data2')
    w2 = train(os.path.join(OUT, 'data2'), START, OUT, 'round2', R2); print('ROUND 2 OF 2 READY', flush=True); finds(A, w2, A.keys, os.path.join(FOUND, 'new.jsonl')); print(f'READY after {(time.time() - t0) / 60:.0f} min. Write "done" to Claude.')
