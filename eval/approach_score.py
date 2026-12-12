"""Score eval/approach_sim.py: at what distance does the warning come?

A frame "sees" the person when a detection with score >= threshold overlaps them at IoU >= 0.3.
Thresholds are the calm-HUD ones from eval/range_score.py (<= 0.1 false alarms per frame).
  * first sighting : the first frame that sees the person (would flicker if shown at once)
  * steady warning : the first frame where 3 of the last 5 frames (1/3 s at 15 fps) saw the person
  * stays on       : after the steady warning, the share of frames where the warning is still on
                     (on while at least 1 of the last 5 frames saw the person)

usage: python eval/approach_score.py "label" sim.json threshold ["label" sim.json threshold ...] [--json out.json] [--plot out.png]
"""
import json, sys
import numpy as np


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i + 1e-9)


def seq_result(frames, thr, k=3, n=5):
    seen = [any(p >= thr and iou(xy, f['gt']) >= 0.3 for p, *xy in f['det']) for f in frames]
    d = [f['d'] for f in frames]
    first = next((d[i] for i, s in enumerate(seen) if s), None)
    steady_i = next((i for i in range(len(seen)) if sum(seen[max(0, i-n+1):i+1]) >= k), None)
    if steady_i is None:
        return dict(first=first, steady=None, stays_on=None, end=d[-1])
    on = [any(seen[max(0, i-n+1):i+1]) for i in range(steady_i, len(seen))]
    return dict(first=first, steady=d[steady_i], stays_on=float(np.mean(on)), end=d[-1])


if __name__ == '__main__':
    args = sys.argv[1:]
    opts = {'--json': None, '--plot': None}
    for kk in list(opts):
        if kk in args:
            i = args.index(kk); opts[kk] = args[i+1]; del args[i:i+2]
    res = {}
    for lab, path, thr in zip(args[::3], args[1::3], args[2::3]):
        seqs = json.load(open(path))['seqs']
        rs = [seq_result(s['frames'], float(thr)) for s in seqs]
        st = np.array([r['steady'] if r['steady'] is not None else 0 for r in rs], float)
        fi = np.array([r['first'] if r['first'] is not None else 0 for r in rs], float)
        on = [r['stays_on'] for r in rs if r['stays_on'] is not None]
        summ = dict(threshold=float(thr), people=len(rs),
                    steady_by={m: float((st >= m).mean()) for m in (240, 190, 150, 100)},
                    steady_median_m=float(np.median(st)), first_median_m=float(np.median(fi)),
                    never_steady=int(sum(r['steady'] is None for r in rs)),
                    stays_on=float(np.mean(on)) if on else None, per_person=rs)
        res[lab] = summ
        print(f"{lab}: {len(rs)} people, threshold {thr}")
        print(f"   first sighting, median {summ['first_median_m']:.0f} m;  steady warning, median {summ['steady_median_m']:.0f} m")
        for m, v in summ['steady_by'].items(): print(f"   steady warning at >= {m} m: {v*100:.0f}%")
        print(f"   never steady before the end: {summ['never_steady']};  stays on afterwards: {summ['stays_on']*100:.0f}% of frames")
    if opts['--json']:
        json.dump(res, open(opts['--json'], 'w'), indent=1)
    if opts['--plot']:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        colors = ['#f47230', '#00b894']
        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
        grid = np.arange(250, 39, -1)
        for c, (lab, r) in zip(colors, res.items()):
            st = np.array([p['steady'] if p['steady'] is not None else -1 for p in r['per_person']])
            ax.plot(grid, [(st >= g).mean() for g in grid], color=c, lw=2, label=lab)
        for m, t in ((257, 'calm stop\n120 km/h'), (186, 'hard braking\n120 km/h')):
            ax.axvline(m, color='#999999', lw=1, ls='--')
            ax.text(m - 3, 0.04, t, color='#666666', fontsize=8.5, ha='right')
        ax.set_xlim(260, 40); ax.set_ylim(0, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
        ax.set_xlabel('Distance to the person (m), car approaching at 120 km/h', color='#666666')
        for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
        ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
        ax.legend(frameon=False, loc='lower right', fontsize=9.5)
        ax.set_title('Share of people with a steady warning, by distance (simulated approach)', loc='left', fontsize=13, color='#191919', pad=12)
        fig.text(0.01, 0.01, '48 real FLIR night thermal frames, shrunk and re-noised to imitate a 640x512 thermal camera with a 12° tele lens.\n'
                 'Steady = seen in 3 of the last 5 frames (15 per second). Calm threshold (<= 0.1 false alarms per frame). Straight road, person standing.',
                 fontsize=8.5, color='#666666')
        fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(opts['--plot'], facecolor='white')
