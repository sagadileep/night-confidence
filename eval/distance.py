"""How far away does each setup find pedestrians? Share of people found, by estimated distance.

Distance comes from the box height with a pinhole camera model:
    distance = focal_px * real_height / box_height_px
FLIR ADAS thermal camera (Tau 2, 640x512, VFOV 37 deg): focal_px = 256 / tan(18.5 deg) = 765 px.
Assumed person height 1.7 m. Only standing-shaped boxes (height >= 1.8 x width) are used,
so that people cut off by the image edge or hidden behind cars, which look further away
than they are, are left out. "Found" = a detection with score >= conf at IoU >= 0.5.

usage: python eval/distance.py "label" subset.json dets.json ["label" subset.json dets.json ...] --split night [--json out.json] [--plot out.png]
"""
import argparse, json, math, os, sys
import numpy as np

FOCAL = 256 / math.tan(math.radians(37 / 2))
BINS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 1e9)]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def people_found(items, dets, conf, height_m=1.7, min_aspect=1.8):
    out = []   # (distance_m, found)
    for e in items:
        W, H = e['w'], e['h']
        gts = [[x*W, y*H, (x+w)*W, (y+h)*H] for lab, x, y, w, h in e['gt'] if lab == 'pedestrian']
        d = sorted([x for x in dets[os.path.basename(e['file'])] if x[0] == 0 and x[1] >= conf], key=lambda x: -x[1])
        found = [False]*len(gts)
        for x in d:
            best, bj = 0.5, -1
            for j, g in enumerate(gts):
                if not found[j]:
                    v = iou(x[2:], g)
                    if v >= best: best, bj = v, j
            if bj >= 0: found[bj] = True
        for g, f in zip(gts, found):
            h, w = g[3]-g[1], g[2]-g[0]
            if h < 4 or h < min_aspect * w: continue
            out.append((FOCAL * height_m / h, f))
    return out


if __name__ == '__main__':
    args = sys.argv[1:]
    opts = {'--split': None, '--json': None, '--plot': None, '--conf': '0.25'}
    for k in list(opts):
        if k in args:
            i = args.index(k); opts[k] = args[i+1]; del args[i:i+2]
    setups = [(args[i], args[i+1], args[i+2]) for i in range(0, len(args), 3)]
    res = {}
    for lab, sub, det in setups:
        items = json.load(open(sub))[opts['--split']]; dets = json.load(open(det))
        rows = people_found(items, dets, float(opts['--conf']))
        d = np.array([r[0] for r in rows]); f = np.array([r[1] for r in rows])
        res[lab] = []
        print(lab)
        for lo, hi in BINS:
            k = (d >= lo) & (d < hi)
            name = f'{lo}-{hi} m' if hi < 1e9 else f'{lo}+ m'
            res[lab].append(dict(bin=name, n=int(k.sum()), found=float(f[k].mean()) if k.sum() else None))
            print(f'  {name:9s} n={k.sum():4d}  found {f[k].mean()*100 if k.sum() else float("nan"):5.1f}%')
    if opts['--json']:
        json.dump(res, open(opts['--json'], 'w'), indent=1)
    if opts['--plot']:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        colors = ['#257de0', '#f47230', '#00b894']
        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
        first = next(iter(res.values()))
        keep = [i for i, b in enumerate(first) if b['n'] >= 20]   # too few people in a bin: not plotted
        x = np.arange(len(keep)); n = len(res); w = 0.78 / n
        for k, (lab, r) in enumerate(res.items()):
            v = [r[i]['found'] for i in keep]
            bars = ax.bar(x + (k - (n-1)/2) * (w + 0.01), v, w, color=colors[k], label=lab)
            for b, y in zip(bars, v):
                ax.text(b.get_x() + b.get_width()/2, y + 0.012, f'{y*100:.0f}', ha='center', color='#191919', fontsize=9)
        ax.set_xticks(x, [f"{first[i]['bin']}\n({first[i]['n']} people)" for i in keep], color='#191919')
        ax.set_ylim(0, 1.17); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
        for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
        ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
        ax.legend(frameon=False, loc='upper left', ncol=n, fontsize=10, bbox_to_anchor=(0, 1.03))
        ax.set_title('Pedestrians found at night, by estimated distance', loc='left', fontsize=14, color='#191919', pad=22)
        fig.text(0.01, 0.01, 'FLIR ADAS night test frames. Distance from box height (1.7 m person, 765 px focal length), standing-shaped boxes.\nScore ≥ 0.25, IoU ≥ 0.5. Beyond 60 m the test set has almost no labelled people (6), so those distances are not shown.',
                 fontsize=8.5, color='#666666')
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(opts['--plot'], facecolor='white')
