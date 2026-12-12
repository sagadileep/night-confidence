"""Score eval/range_test.py: share of people found by height in pixels, pooled over all shrink factors.

A person counts as found when a detection overlaps it with IoU >= 0.3 (tiny boxes: a one-pixel shift
already breaks IoU 0.5, and a warning does not need a pixel-exact box). Only standing-shaped people
(height >= 1.8 x width in the original frame) are scored, as in eval/distance.py.
The score threshold is chosen per setup so that false alarms (detections that hit no labelled person)
stay at <= 0.1 per frame over all shrunk frames: a calm HUD, as in the KAIST test.

usage: python eval/range_score.py "label" dets.json ["label" dets.json ...] [--json out.json] [--plot out.png]
"""
import json, sys
import numpy as np

SUB = '/home/claude/flir/sub_validation_thermal.json'
BINS = [(5, 7), (7, 10), (10, 14), (14, 20), (20, 28), (28, 40), (40, 1e9)]
BUDGET = 0.1


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def collect(items, dets):
    """per detection: (score, hit-person-index or -1, frame); per scored person: height px"""
    people, dl, nframes = [], [], 0
    for s, per in dets.items():
        s = float(s)
        for e in items:
            nframes += 1
            W, H = e['w'], e['h']
            w2, h2 = round(W / s), round(H / s); x0, y0 = (W - w2) // 2, (H - h2) // 2
            sx, sy = w2 / W, h2 / H
            gts = [[x0 + x*W*sx, y0 + y*H*sy, x0 + (x+w)*W*sx, y0 + (y+h)*H*sy]
                   for lab, x, y, w, h in e['gt'] if lab == 'pedestrian']
            base = len(people)
            for g in gts:
                h, w = g[3]-g[1], g[2]-g[0]
                people.append(h if h >= 1.8 * w else -1)   # -1: labelled but not scored
            for c, p, *xy in per[e['file']]:
                best, bj = 0.3, -1
                for j, g in enumerate(gts):
                    v = iou(xy, g)
                    if v >= best: best, bj = v, base + j
                dl.append((p, bj))
    return np.array(people), dl, nframes


def score(people, dl, nframes, thr):
    found = np.zeros(len(people), bool); fa = 0
    for p, j in dl:
        if p < thr: continue
        if j < 0: fa += 1
        else: found[j] = True
    return found, fa / nframes


if __name__ == '__main__':
    args = sys.argv[1:]
    opts = {'--json': None, '--plot': None}
    for k in list(opts):
        if k in args:
            i = args.index(k); opts[k] = args[i+1]; del args[i:i+2]
    items = json.load(open(SUB))['night']
    res = {}
    for lab, path in zip(args[::2], args[1::2]):
        people, dl, nf = collect(items, json.load(open(path)))
        thr = next(t for t in np.arange(0.05, 0.96, 0.01) if score(people, dl, nf, t)[1] <= BUDGET)
        found, fa = score(people, dl, nf, thr)
        rows = []
        for lo, hi in BINS:
            k = (people >= lo) & (people < hi)
            rows.append(dict(bin=f'{lo}-{hi} px' if hi < 1e9 else f'{lo}+ px', n=int(k.sum()), found=float(found[k].mean())))
        res[lab] = dict(threshold=round(float(thr), 2), false_alarms_per_frame=round(fa, 3), bins=rows)
        print(f'{lab}: threshold {thr:.2f}, {fa:.3f} false alarms/frame')
        for r in rows: print(f"   {r['bin']:9s} n={r['n']:5d}  found {r['found']*100:5.1f}%")
    if opts['--json']:
        json.dump(res, open(opts['--json'], 'w'), indent=1)
