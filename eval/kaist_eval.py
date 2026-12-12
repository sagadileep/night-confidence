"""Score setups on the KAIST night test: nearby people found and false alarms, overall and by darkness.

usage: python eval/kaist_eval.py kaist_dir "label" sub.json dets.json ["label" sub.json dets.json ...]
            [--json out.json] [--plot out.png]
Detections on ignore regions (crowds, unsure people) are dropped first (IoA >= 0.5).
"Nearby" = at least 43 px tall in the 640x512 frame (the same rule as the FLIR tests).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import score

score.NEAR_PX = 43
args = sys.argv[1:]
opts = {'--json': None, '--plot': None}
for k in list(opts):
    if k in args:
        i = args.index(k); opts[k] = args[i + 1]; del args[i:i + 2]
kd = args[0]; setups = [(args[i], args[i + 1], args[i + 2]) for i in range(1, len(args), 3)]
ignore = json.load(open(os.path.join(kd, 'ignore.json'))); dark = json.load(open(os.path.join(kd, 'darkness.json')))


def ioa(d, g):   # share of the detection box inside the ignore box
    ix = max(0, min(d[2], g[2]) - max(d[0], g[0])); iy = max(0, min(d[3], g[3]) - max(d[1], g[1]))
    return ix * iy / max(1e-9, (d[2] - d[0]) * (d[3] - d[1]))


ids = sorted(dark, key=dark.get); n = len(ids)
bands = {'all': set(ids), 'darkest third': set(ids[:n // 3]), 'middle third': set(ids[n // 3:2 * n // 3]),
         'brightest third': set(ids[2 * n // 3:])}
res = {}
for lab, sub, det in setups:
    items = json.load(open(sub))['night']; dets = json.load(open(det))
    clean = {}
    for e in items:
        fid = e['file'].rsplit('_', 1)[0]
        clean[e['file']] = [d for d in dets[e['file']] if not any(ioa(d[2:], g) >= 0.5 for g in ignore[fid])]
    res[lab] = {}
    for b, keep in bands.items():
        it = [e for e in items if e['file'].rsplit('_', 1)[0] in keep]
        m = score.metrics(score.per_image(it, clean, 'people', False))
        res[lab][b] = m
    print(lab)
    for b, m in res[lab].items():
        print(f"  {b:16s} nearby people found {m['recall_near']*100:5.1f}% (n={m['n_near']})  AP50 {m['AP50']:.2f}  "
              f"false alarms/frame {m['fp_per_img']:.2f}  precision {m['precision']*100:.1f}%")
if opts['--json']:
    json.dump(res, open(opts['--json'], 'w'), indent=1)
if opts['--plot']:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    colors = ['#257de0', '#7aa7d8', '#f47230', '#00b894']
    bl = ['darkest third', 'middle third', 'brightest third']
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    x = np.arange(3); k = len(res); w = 0.8 / k
    for j, (lab, r) in enumerate(res.items()):
        v = [r[b]['recall_near'] for b in bl]
        bars = ax.bar(x + (j - (k - 1) / 2) * (w + 0.01), v, w, color=colors[j % 4], label=lab)
        for bb, y in zip(bars, v):
            ax.text(bb.get_x() + bb.get_width() / 2, y + 0.012, f'{y*100:.0f}', ha='center', fontsize=9.5, color='#191919')
    first = next(iter(res.values()))
    ax.set_xticks(x, [f"{b.capitalize()}\n({first[b]['n_near']} nearby people)" for b in bl], color='#191919')
    ax.set_ylim(0, 1.17); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
    ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='upper left', ncol=2, fontsize=10, bbox_to_anchor=(0, 1.04))
    ax.set_title('KAIST night drives (Korea, new cameras): nearby people found, by darkness', loc='left', fontsize=13.5, color='#191919', pad=30)
    fig.text(0.01, 0.01, '796 night frames, thermal + normal camera of the same moment. Score ≥ 0.25, IoU ≥ 0.5, nearby = ≥ 43 px tall. '
             'Darkness = lit share of the road area.', fontsize=8.3, color='#666666')
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(opts['--plot'], facecolor='white')
