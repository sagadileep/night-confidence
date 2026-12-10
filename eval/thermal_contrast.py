"""How does thermal detection depend on how much a person stands out from the background?

For every labelled person in the thermal images, contrast = mean brightness inside the
box (central 60%) minus the mean of a ring around the box, in 8-bit image values.
FLIR images use automatic gain, so this is relative contrast, not degrees Celsius.
Then: share of people found (score >= 0.25, IoU >= 0.5) per contrast band.

usage: python eval/thermal_contrast.py subset_thermal.json dets.json img_dir --split night
"""
import argparse, json, os
import cv2, numpy as np

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)

ap = argparse.ArgumentParser()
ap.add_argument('subset'); ap.add_argument('dets'); ap.add_argument('img_dir'); ap.add_argument('--split', required=True)
ap.add_argument('--min-h', type=float, default=0, help='only people at least this many px tall')
a = ap.parse_args()
items = json.load(open(a.subset))[a.split]; dets = json.load(open(a.dets))
items = [e for e in items if e['file'] in dets]   # (all of them in a full run)
rows = []
for e in items:
    W, H = e['w'], e['h']
    img = cv2.imread(os.path.join(a.img_dir, e['file']), 0).astype(np.float32)
    gts = [[x*W, y*H, (x+w)*W, (y+h)*H] for lab, x, y, w, h in e['gt'] if lab == 'pedestrian']
    d = sorted([x for x in dets[e['file']] if x[0] == 0 and x[1] >= 0.25], key=lambda x: -x[1])
    found = [False]*len(gts)
    for x in d:
        best, bj = 0.5, -1
        for j, g in enumerate(gts):
            if not found[j]:
                v = iou(x[2:], g)
                if v >= best: best, bj = v, j
        if bj >= 0: found[bj] = True
    for g, f in zip(gts, found):
        x1, y1, x2, y2 = g; w, h = x2-x1, y2-y1
        if h < a.min_h or w < 3 or h < 6: continue
        ix1, iy1, ix2, iy2 = int(x1+.2*w), int(y1+.2*h), int(x2-.2*w), int(y2-.2*h)
        if ix2 <= ix1 or iy2 <= iy1: continue
        inner = img[iy1:iy2, ix1:ix2].mean()
        m = np.zeros(img.shape, bool)
        X1, Y1, X2, Y2 = int(max(0, x1-.3*w)), int(max(0, y1-.3*h)), int(min(W, x2+.3*w)), int(min(H, y2+.3*h))
        m[Y1:Y2, X1:X2] = True; m[int(y1):int(y2), int(x1):int(x2)] = False
        if m.sum() < 10: continue
        rows.append((inner - img[m].mean(), f, h))
c = np.array([r[0] for r in rows]); f = np.array([r[1] for r in rows])
print(f'{len(rows)} people; darker than surroundings: {np.mean(c < 0)*100:.1f}%')
bands = [(-999, 0, 'darker than background'), (0, 10, 'warmer, low contrast (0-10)'),
         (10, 25, 'warmer, medium (10-25)'), (25, 999, 'warmer, high (25+)')]
out = []
for lo, hi, name in bands:
    k = (c >= lo) & (c < hi)
    if k.sum():
        print(f'  {name:30s} n={k.sum():5d}  found {f[k].mean()*100:5.1f}%')
        out.append(dict(band=name, n=int(k.sum()), found=float(f[k].mean())))
print(json.dumps(out))
