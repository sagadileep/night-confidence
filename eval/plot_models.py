"""Chart: nearby road users found, by night and by day, for three models (small multiples).

usage: python eval/plot_models.py subset.json out.png \
         "Original" det_night_base.json det_day_base.json \
         "Night only" det_night_ft.json det_day_ft.json \
         "Day + night" det_night_dn.json det_day_dn.json
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from score import per_image, metrics

sub = json.load(open(sys.argv[1])); out = sys.argv[2]; args = sys.argv[3:]
models = [(args[i], args[i+1], args[i+2]) for i in range(0, len(args), 3)]
colors = ['#257de0', '#f47230', '#00b894']
groups = [('people', 'People'), ('two-wheelers', 'Cyclists &\nmotorbikes'), ('vehicles', 'Vehicles')]
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150, sharey=True)
for ax, (split, title, col) in zip(axes, [('night', 'At night (2,000 images)', 1), ('daytime', 'By day (500 images)', 2)]):
    x = np.arange(3); w = 0.26
    for k, (name, *files) in enumerate(models):
        d = json.load(open(files[col-1]))
        v = [metrics(per_image(sub[split], d, g, False))['recall_near'] for g, _ in groups]
        bars = ax.bar(x + (k-1)*(w+0.01), v, w, color=colors[k], label=name)
        for b, y in zip(bars, v):
            ax.text(b.get_x() + b.get_width()/2, y + 0.012, f'{y*100:.0f}', ha='center', color='#191919', fontsize=9.5)
    ax.set_xticks(x, [n for _, n in groups], color='#191919')
    ax.set_title(title, loc='left', fontsize=12.5, color='#191919')
    for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
    ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
axes[0].set_ylim(0, 1.08); axes[0].set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
axes[0].legend(frameon=False, loc='upper left', ncol=3, fontsize=10)
fig.suptitle('Nearby road users found (%): original vs night-trained vs day + night trained', x=0.01, ha='left', fontsize=14, color='#191919')
fig.text(0.01, 0.01, 'BDD100K test images never used in training. YOLOv8s, 960 px, score ≥ 0.25, IoU ≥ 0.5, nearby = ≥ 60 px tall.', fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(out, facecolor='white')
