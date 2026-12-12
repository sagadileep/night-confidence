"""Chart for eval/RANGE.md: share of people found by height in pixels (results/range_pixels.json).
usage: python eval/plot_range.py eval/results/range_pixels.json docs/eval_range_pixels.png
"""
import json, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np

res = json.load(open(sys.argv[1]))
colors = ['#9aa5b1', '#f47230', '#00b894']
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
first = next(iter(res.values()))['bins']
x = np.arange(len(first)); n = len(res); w = 0.78 / n
for k, (lab, r) in enumerate(res.items()):
    v = [b['found'] for b in r['bins']]
    bars = ax.bar(x + (k - (n-1)/2) * (w + 0.01), v, w, color=colors[k], label=lab)
    for b, y in zip(bars, v):
        ax.text(b.get_x() + b.get_width()/2, y + 0.012, f'{y*100:.0f}', ha='center', color='#191919', fontsize=8)
ax.set_xticks(x, [b['bin'] for b in first], color='#191919')
ax.set_xlabel('Height of the person in the thermal image', color='#666666')
ax.set_ylim(0, 1.17); ax.set_yticks([0, .25, .5, .75, 1], ['0%', '25%', '50%', '75%', '100%'], color='#666666')
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#cccccc'); ax.tick_params(length=0)
ax.yaxis.grid(True, color='#eeeeee'); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', ncol=1, fontsize=9.5)
ax.set_title('How many pixels does a person need? People found in night thermal frames', loc='left', fontsize=13, color='#191919', pad=12)
fig.text(0.01, 0.01, 'FLIR ADAS night thermal frames shrunk 1-6x to imitate larger distances. One frame at a time, IoU >= 0.3.\n'
         'Each setup at the score threshold that keeps false alarms at <= 0.1 per frame.', fontsize=8.5, color='#666666')
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(sys.argv[2], facecolor='white')
