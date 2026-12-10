"""Chart: nearby road users found at night on the FLIR aligned pairs, for 2-3 setups.

usage: python eval/plot_thermal.py out.png "Normal camera" sub_validation_rgb.json det_rgb_night.json \
                                           "Thermal camera" sub_validation_thermal.json det_thermal_night.json \
                                           ["Thermal, trained on thermal" sub_validation_thermal.json det_thermal_ft_night.json]
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import score
score.NEAR_PX = 43   # 60 px at 720p, scaled to FLIR's 512 px height

out = sys.argv[1]; a = sys.argv[2:]
setups = [(a[i], a[i+1], a[i+2]) for i in range(0, len(a), 3)]
groups = [('people', 'People'), ('two-wheelers', 'Cyclists & motorbikes'), ('vehicles', 'Vehicles')]
vals = []
for _, s, d in setups:
    items = json.load(open(s))['night']; det = json.load(open(d))
    vals.append([score.metrics(score.per_image(items, det, g, False))['recall_near'] for g, _ in groups])
colors = ['#257de0', '#f47230', '#00b894']

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
x = np.arange(3); n = len(setups); w = 0.72 / n
for k, ((lab, _, _), v) in enumerate(zip(setups, vals)):
    bars = ax.bar(x + (k - (n-1)/2) * (w + 0.01), v, w, color=colors[k], label=lab)
    for b, y in zip(bars, v):
        ax.text(b.get_x() + b.get_width()/2, y + 0.015, f'{y*100:.0f}%', ha='center', color='#191919', fontsize=12)
ax.set_xticks(x, [n for _, n in groups], color='#191919')
ax.set_ylim(0, 1.05 if n < 3 else 1.17); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', ncol=n, fontsize=10 if n > 2 else 11, bbox_to_anchor=(0, 1.0) if n < 3 else (0, 1.03))
ax.set_title('Nearby road users found at night: normal vs thermal camera, same scenes', loc='left', fontsize=14, color='#191919', pad=14 if n < 3 else 22)
fig.text(0.01, 0.01, '311 FLIR ADAS night frames, aligned pairs, never used in training. YOLOv8s, score ≥ 0.25, IoU ≥ 0.5, nearby = ≥ 43 px tall.',
         fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, facecolor='white')
for (lab, _, _), v in zip(setups, vals): print(lab, [round(x, 3) for x in v])
