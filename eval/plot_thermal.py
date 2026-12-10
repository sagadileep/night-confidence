"""Chart: nearby road users found at night, normal camera vs thermal camera (same scenes).

usage: python eval/plot_thermal.py sub_validation_rgb.json dets_rgb_night.json sub_validation_thermal.json dets_thermal_night.json out.png
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
import score
score.NEAR_PX = 43   # 60 px at 720p, scaled to FLIR's 512 px height

sr, dr, st, dt, out = sys.argv[1:6]
groups = [('people', 'People'), ('two-wheelers', 'Cyclists & motorbikes'), ('vehicles', 'Vehicles')]
vals = []
for s, d in ((sr, dr), (st, dt)):
    items = json.load(open(s))['night']; det = json.load(open(d))
    vals.append([score.metrics(score.per_image(items, det, g, False))['recall_near'] for g, _ in groups])

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
x = np.arange(3); w = 0.36
for off, v, c, lab in [(-w/2 - 0.01, vals[0], '#257de0', 'Normal camera'),
                       (w/2 + 0.01, vals[1], '#f47230', 'Thermal camera')]:
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b, y in zip(bars, v):
        ax.text(b.get_x() + b.get_width()/2, y + 0.015, f'{y*100:.0f}%', ha='center', color='#191919', fontsize=12)
ax.set_xticks(x, [n for _, n in groups], color='#191919')
ax.set_ylim(0, 1.05); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', ncol=2)
ax.set_title('Nearby road users found at night: normal vs thermal camera, same scenes', loc='left', fontsize=14, color='#191919', pad=14)
fig.text(0.01, 0.01, '311 FLIR ADAS night frames, aligned pairs. Same YOLOv8s (COCO, never trained on thermal), score ≥ 0.25, IoU ≥ 0.5, nearby = ≥ 43 px tall.',
         fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, facecolor='white')
print('normal', [round(v, 3) for v in vals[0]], 'thermal', [round(v, 3) for v in vals[1]])
