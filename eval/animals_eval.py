"""Score the animal detector on the held-out camera views.

For each class: AP50, and at the operating point (score >= conf): recall ("found as an
animal": a box of any animal class overlaps at IoU >= 0.5) and species recall (the overlapping
box also has the right species). Reported for all test images, night (infrared) and day.
Also writes example images with the animal's outline (MobileSAM, prompted with the box).

usage: python eval/animals_eval.py data_dir model.pt out_dir [--conf 0.25]
"""
import argparse, json, os
import numpy as np
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('model'); ap.add_argument('out')
ap.add_argument('--conf', type=float, default=0.25); ap.add_argument('--examples', type=int, default=12)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
meta = json.load(open(os.path.join(a.data, 'test_meta.json'))); NAMES = meta['names']
model = YOLO(a.model)


def iou(p, q):
    ix = max(0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0, min(p[3], q[3]) - max(p[1], q[1]))
    i = ix * iy
    return i / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - i + 1e-9)


dets = {}
for k, e in enumerate(meta['test']):
    r = model.predict(os.path.join(a.data, 'test', 'images', e['file']), conf=0.01, imgsz=640, verbose=False)[0]
    H, W = r.orig_shape
    dets[e['file']] = [(int(c), float(s), *(b / np.array([W, H, W, H])).tolist())
                       for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.cpu().numpy())]
    if k % 200 == 0: print('detect', k, len(meta['test']), flush=True)
json.dump(dets, open(os.path.join(a.out, 'animal_dets.json'), 'w'))


def evaluate(items):
    res = {}
    for c, name in enumerate(NAMES):
        sc, tp, n_gt, found_any, found_sp = [], [], 0, 0, 0
        for e in items:
            gts = [[x, y, x + w, y + h] for cc, x, y, w, h in [(b[0], b[1], b[2], b[3], b[4]) for b in e['boxes']] if cc == c]
            n_gt += len(gts)
            d = dets[e['file']]
            # AP for this class
            dc = sorted([x for x in d if x[0] == c], key=lambda x: -x[1]); used = [False] * len(gts)
            for x in dc:
                best, bj = 0.5, -1
                for j, g in enumerate(gts):
                    if not used[j] and iou(x[2:], g) >= best: best, bj = iou(x[2:], g), j
                sc.append(x[1]); tp.append(bj >= 0)
                if bj >= 0: used[bj] = True
            # recall at the operating point
            for g in gts:
                ok = [x for x in d if x[1] >= a.conf and iou(x[2:], g) >= 0.5]
                found_any += bool(ok); found_sp += any(x[0] == c for x in ok)
        if n_gt == 0:
            continue
        o = np.argsort(-np.array(sc)); t = np.array(tp)[o] if tp else np.array([])
        ctp = np.cumsum(t); prec = ctp / np.arange(1, len(t) + 1) if len(t) else np.array([0.0]); rec = ctp / n_gt if len(t) else np.array([0.0])
        mp = np.concatenate([[0], prec, [0]]); mr = np.concatenate([[0], rec, [rec[-1]]])
        for i in range(len(mp) - 2, -1, -1): mp[i] = max(mp[i], mp[i + 1])
        idx = np.where(mr[1:] != mr[:-1])[0]
        res[name] = dict(n=n_gt, AP50=float(np.sum((mr[idx + 1] - mr[idx]) * mp[idx + 1])),
                         found_as_animal=found_any / n_gt, right_species=found_sp / n_gt)
    return res


out = {k: evaluate([e for e in meta['test'] if f(e)]) for k, f in
       [('all', lambda e: True), ('night', lambda e: e['night']), ('day', lambda e: not e['night'])]}
json.dump(out, open(os.path.join(a.out, 'animal_scores.json'), 'w'), indent=1)
for k, v in out.items():
    print(f'== {k}')
    for name, m in v.items():
        print(f"  {name:10s} n={m['n']:4d}  AP50 {m['AP50']:.2f}  found as animal {m['found_as_animal']*100:5.1f}%  right species {m['right_species']*100:5.1f}%")

# outline examples: night images with a deer / boar / fox found
try:
    from ultralytics import SAM
    sam = SAM('mobile_sam.pt')
    picks = [e for e in meta['test'] if e['night'] and any(b[0] in (0, 1, 2) for b in e['boxes'])][::7][:a.examples]
    tiles = []
    for e in picks:
        img = cv2.imread(os.path.join(a.data, 'test', 'images', e['file'])); H, W = img.shape[:2]
        d = sorted([x for x in dets[e['file']] if x[1] >= 0.5], key=lambda x: -x[1])[:3]   # confident ones only
        view = img.copy()
        for c, s, x0, y0, x1, y1 in d:
            box = [x0 * W, y0 * H, x1 * W, y1 * H]
            m = sam(img, bboxes=[box], verbose=False)[0].masks
            if m is not None:
                mask = m.data[0].cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
                lift = view.copy(); lift[mask > 0] = np.clip(lift[mask > 0] * 1.6 + 25, 0, 255)
                view = lift
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(view, cnts, -1, (61, 179, 242), max(2, W // 400), cv2.LINE_AA)
            cv2.putText(view, f'{NAMES[c]} {s:.2f}', (int(box[0]), max(30, int(box[1]) - 10)), cv2.FONT_HERSHEY_DUPLEX,
                        W / 1300, (61, 179, 242), max(1, W // 600), cv2.LINE_AA)
        tiles.append(cv2.resize(view, (640, 360)))
    while len(tiles) % 3: tiles.append(np.zeros((360, 640, 3), np.uint8))
    if tiles:
        cv2.imwrite(os.path.join(a.out, 'animal_outlines.jpg'),
                    np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
except Exception as ex:
    print('outline examples skipped:', ex)
