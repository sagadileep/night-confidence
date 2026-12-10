"""Score saved detections against BDD100K ground truth.

Groups (BDD label -> COCO class ids of the detector):
  people       : pedestrian, rider, other person -> person
  two-wheelers : bicycle, motorcycle             -> bicycle, motorcycle
  vehicles     : car, truck, bus                 -> car, truck, bus
A detection matches a ground-truth box of its group at IoU >= 0.5 (greedy, highest
score first). AP50 uses all detections; recall and precision use the demo's operating
point (score >= 0.25). 'Near' = ground-truth box at least 60 px tall in a 1280x720 frame.
The 'ground check' drops detections whose bottom edge is in the upper half of the frame,
as the demo does.

usage: python eval/score.py subset.json det_night_raw.json det_night_lift.json ... --split night
"""
import argparse, json, os
import numpy as np

GROUPS = {
    'people':       ({'pedestrian', 'rider', 'other person'}, {0}),
    'two-wheelers': ({'bicycle', 'motorcycle'}, {1, 3}),
    'vehicles':     ({'car', 'truck', 'bus'}, {2, 5, 7}),
}
CONF = 0.25
NEAR_PX = 60


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)


def per_image(items, dets, group, ground):
    """Return list per image of (scores, tp flags, n_gt, n_gt_near, tp_near flags)."""
    gl, cl = GROUPS[group]
    out = []
    for e in items:
        W, H = e['w'], e['h']
        gts = [[x*W, y*H, (x+w)*W, (y+h)*H] for lab, x, y, w, h in e['gt'] if lab in gl]
        near = [(g[3]-g[1]) >= NEAR_PX for g in gts]
        d = [x for x in dets[os.path.basename(e['file'])] if x[0] in cl]
        if ground:
            d = [x for x in d if x[5] >= 0.5 * H]
        d.sort(key=lambda x: -x[1])
        used = [False]*len(gts); sc, tp, tpn = [], [], []
        for x in d:
            best, bj = 0.5, -1
            for j, g in enumerate(gts):
                if not used[j]:
                    v = iou(x[2:], g)
                    if v >= best: best, bj = v, j
            sc.append(x[1]); tp.append(bj >= 0); tpn.append(bj >= 0 and near[bj])
            if bj >= 0: used[bj] = True
        out.append((np.array(sc), np.array(tp, bool), len(gts), sum(near), np.array(tpn, bool)))
    return out


def metrics(rows):
    sc = np.concatenate([r[0] for r in rows]); tp = np.concatenate([r[1] for r in rows])
    tpn = np.concatenate([r[4] for r in rows])
    ngt = sum(r[2] for r in rows); nnear = sum(r[3] for r in rows)
    o = np.argsort(-sc, kind='stable'); tp_s = tp[o]
    ctp = np.cumsum(tp_s); cfp = np.cumsum(~tp_s)
    rec = ctp / max(ngt, 1); prec = ctp / np.maximum(ctp + cfp, 1)
    mprec = np.concatenate([[0], prec, [0]]); mrec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]])
    for i in range(len(mprec)-2, -1, -1): mprec[i] = max(mprec[i], mprec[i+1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx+1]-mrec[idx]) * mprec[idx+1]))
    k = sc >= CONF
    n_tp = int(tp[k].sum()); n_det = int(k.sum())
    return dict(AP50=ap, recall=n_tp/max(ngt, 1), precision=n_tp/max(n_det, 1),
                recall_near=int(tpn[k].sum())/max(nnear, 1), n_gt=ngt, n_near=nnear,
                fp_per_img=(n_det-n_tp)/len(rows))


def bootstrap_diff(rows_a, rows_b, key, n=1000, seed=0):
    rng = np.random.default_rng(seed); m = len(rows_a); d = []
    for _ in range(n):
        ix = rng.integers(0, m, m)
        d.append(metrics([rows_b[i] for i in ix])[key] - metrics([rows_a[i] for i in ix])[key])
    return np.percentile(d, [2.5, 97.5])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('subset'); ap.add_argument('dets', nargs='+'); ap.add_argument('--split', required=True)
    ap.add_argument('--ground', action='store_true'); ap.add_argument('--json')
    ap.add_argument('--near-px', type=float, default=NEAR_PX, help='min box height for "nearby" (60 for 720p BDD100K, 43 for 512p FLIR)')
    a = ap.parse_args()
    NEAR_PX = a.near_px
    items = json.load(open(a.subset))[a.split]
    allres = {}
    for f in a.dets:
        dets = json.load(open(f))
        missing = [e for e in items if os.path.basename(e['file']) not in dets]
        if missing:
            print(f'WARNING {f}: {len(missing)} images have no detections saved; scoring the other {len(items)-len(missing)}')
            items_f = [e for e in items if os.path.basename(e['file']) in dets]
        else:
            items_f = items
        allres[f] = {g: metrics(per_image(items_f, dets, g, a.ground)) for g in GROUPS}
        print(f)
        for g, m in allres[f].items():
            print(f"  {g:13s} AP50 {m['AP50']:.3f}  recall {m['recall']:.3f}  near-recall {m['recall_near']:.3f}"
                  f"  precision {m['precision']:.3f}  false alarms/img {m['fp_per_img']:.2f}  (gt {m['n_gt']}, near {m['n_near']})")
    if a.json:
        json.dump(allres, open(a.json, 'w'), indent=1)
