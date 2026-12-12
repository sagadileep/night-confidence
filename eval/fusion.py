"""Combine thermal and normal-camera detections of the same moment, and find a calm alert threshold.

Both images of a FLIR aligned pair share one pixel frame, so boxes can be compared directly.

Fusion (late fusion, per image and per group: people / two-wheelers / vehicles):
  - boxes from the two cameras that overlap (IoU >= 0.5) are treated as one object; the box is
    the score-weighted average, the score combines both:
        noisy-OR:  s = 1 - (1 - s_thermal) * (1 - s_camera)   (two weak hints make a strong one)
  - a box seen by only one camera keeps its own score.
Then, for each alert threshold, it counts nearby people found and false alarms per frame, and
reports the share of nearby people found at a fixed false-alarm budget (a calm HUD).

usage: python eval/fusion.py sub_thermal.json det_thermal.json sub_rgb.json det_rgb.json --split night
            [--json out.json] [--plot out.png]
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import score

GROUP_OF = {c: g for g, (_, cl) in score.GROUPS.items() for c in cl}
REP = {'people': 0, 'two-wheelers': 1, 'vehicles': 2}     # class id used for a fused box


def fuse(dt, dr, how='noisy_or', iou_thr=0.5):
    out = []
    used = [False] * len(dr)
    for t in sorted(dt, key=lambda x: -x[1]):
        g = GROUP_OF.get(t[0])
        if g is None: continue
        best, bj = iou_thr, -1
        for j, r in enumerate(dr):
            if not used[j] and GROUP_OF.get(r[0]) == g:
                v = score.iou(t[2:], r[2:])
                if v >= best: best, bj = v, j
        if bj < 0:
            out.append([REP[g], t[1], *t[2:]]); continue
        r = dr[bj]; used[bj] = True
        s = 1 - (1 - t[1]) * (1 - r[1]) if how == 'noisy_or' else max(t[1], r[1])
        w = np.array([t[1], r[1]]) / (t[1] + r[1])
        box = (w[0] * np.array(t[2:]) + w[1] * np.array(r[2:])).tolist()
        out.append([REP[g], s, *box])
    for j, r in enumerate(dr):
        g = GROUP_OF.get(r[0])
        if not used[j] and g is not None:
            out.append([REP[g], r[1], *r[2:]])
    return out


def curve(items, dets, group='people'):
    """Nearby recall and false alarms per frame over score thresholds."""
    rows = score.per_image(items, dets, group, False)
    out = []
    for c in np.round(np.arange(0.05, 0.96, 0.01), 2):
        score.CONF = float(c); m = score.metrics(rows)
        out.append((float(c), m['recall_near'], m['fp_per_img'], m['precision']))
    score.CONF = 0.25
    return out


def at_budget(cv, budget):
    ok = [c for c in cv if c[2] <= budget]
    return max(ok, key=lambda c: c[1]) if ok else None


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('sub_t'); ap.add_argument('det_t'); ap.add_argument('sub_r'); ap.add_argument('det_r')
    ap.add_argument('--split', required=True); ap.add_argument('--json'); ap.add_argument('--plot')
    ap.add_argument('--near-px', type=float, default=43)
    a = ap.parse_args()
    score.NEAR_PX = a.near_px
    it_t = json.load(open(a.sub_t))[a.split]; it_r = json.load(open(a.sub_r))[a.split]
    dt = json.load(open(a.det_t)); dr = json.load(open(a.det_r))
    fused_or, fused_max = {}, {}
    rgb_as_t = {}
    for et, er in zip(it_t, it_r):
        assert et['file'].split('_')[1] == er['file'].split('_')[1]
        T, R = dt[et['file']], dr[er['file']]
        fused_or[et['file']] = fuse(T, R, 'noisy_or'); fused_max[et['file']] = fuse(T, R, 'max')
        rgb_as_t[et['file']] = R
    setups = {'Normal camera': rgb_as_t, 'Thermal (trained)': dt, 'Fused (noisy-OR)': fused_or, 'Fused (max)': fused_max}
    res = {}
    for name, d in setups.items():
        res[name] = {g: curve(it_t, d, g) for g in ('people', 'vehicles')}
    budgets = [0.05, 0.1, 0.2, 0.5]
    print(f'{a.split}: nearby people found at a false-alarm budget (people false alarms per frame)')
    for name in setups:
        line = []
        for b in budgets:
            c = at_budget(res[name]['people'], b)
            line.append(f'<= {b}: {c[1]*100:5.1f}% (thr {c[0]:.2f})' if c else f'<= {b}: -')
        print(f'  {name:18s} ' + ' | '.join(line))
    if a.json:
        json.dump({'budgets': budgets, 'curves': res}, open(a.json, 'w'))
    if a.plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        colors = {'Normal camera': '#257de0', 'Thermal (trained)': '#f47230', 'Fused (noisy-OR)': '#00b894'}
        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
        for name, col in colors.items():
            cv = res[name]['people']
            ax.plot([c[2] for c in cv], [c[1] for c in cv], color=col, lw=2, label=name)
            c = at_budget(cv, 0.2)
            if c: ax.plot([c[2]], [c[1]], 'o', color=col, ms=7, mec='white', mew=1.5)
        ax.axvline(0.2, color='#bbbbbb', lw=1, ls='--')
        ax.text(0.205, 0.08, 'calm HUD:\n≤ 0.2 false alarms\nper frame', fontsize=9, color='#666666')
        ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
        ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
        ax.set_xlabel('false alarms per frame (people)', color='#444444')
        ax.set_ylabel('nearby people found', color='#444444')
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
        ax.spines['left'].set_color('#cccccc'); ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
        ax.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
        ax.legend(frameon=False, loc='lower right')
        ax.set_title(f'Nearby people found vs false alarms, {"at night" if a.split == "night" else "by day"} (same FLIR scenes)',
                     loc='left', fontsize=13.5, color='#191919', pad=12)
        fig.tight_layout(); fig.savefig(a.plot, facecolor='white')
