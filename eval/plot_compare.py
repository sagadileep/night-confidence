"""Before/after chart: nearby road users found at night, original model vs night-trained model.

usage: python eval/plot_compare.py subset.json det_night_base.json det_night_ft.json out.png [label]
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from score import per_image, metrics

sub, base, ft, out = sys.argv[1:5]
label = sys.argv[5] if len(sys.argv) > 5 else 'Trained on night images'
items = json.load(open(sub))['night']
groups = [('people', 'People'), ('two-wheelers', 'Cyclists & motorbikes'), ('vehicles', 'Vehicles')]
vals = []
for f in (base, ft):
    d = json.load(open(f))
    vals.append([metrics(per_image(items, d, g, False))['recall_near'] for g, _ in groups])

fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
x = np.arange(3); w = 0.36
for off, v, c, lab in [(-w/2 - 0.01, vals[0], '#257de0', 'Original model'),
                       (w/2 + 0.01, vals[1], '#f47230', label)]:
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    for b, y in zip(bars, v):
        ax.text(b.get_x() + b.get_width()/2, y + 0.015, f'{y*100:.0f}%', ha='center', color='#191919', fontsize=12)
ax.set_xticks(x, [n for _, n in groups], color='#191919')
ax.set_ylim(0, 1.05); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', ncol=2)
ax.set_title(f'Nearby road users found at night: original vs {label[0].lower()+label[1:]}', loc='left', fontsize=14, color='#191919', pad=14)
fig.text(0.01, 0.01, 'Same 2,000 BDD100K night test images (never used in training). YOLOv8s, 960 px, score ≥ 0.25, IoU ≥ 0.5, nearby = ≥ 60 px tall.',
         fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out, facecolor='white')
print('before', [round(v, 3) for v in vals[0]], 'after', [round(v, 3) for v in vals[1]])
