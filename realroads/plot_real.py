"""Figure: real rural roads in 17 NRW regions. Left: share warnable in time vs speed, flatter vs hillier half.
Right: each region's line-of-sight limit at 100 km/h vs its measured mean slope.   python realroads/plot_real.py realroads/results/realroads4"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
a = json.load(open(os.path.join(sys.argv[1], 'analysis.json')))
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
FLAT, HILL = '#257de0', '#f47230'
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=200, gridspec_kw=dict(width_ratios=[1.15, 1]))
bt = a['by_terrain']; V = [70, 100, 120]
for g, col, lab in (('flatter', FLAT, 'Flatter regions'), ('hillier', HILL, 'Hillier regions')):
    d = bt[g]['sources']
    for key, ls, name in (('ceiling', '-', 'line-of-sight limit'), ('thermal 1280 px 50 + 640 px 12 deg', '--', 'best thermal (model)')):
        y = [d[key][str(v)]['pct'] for v in V]; lo = [d[key][str(v)]['lo'] for v in V]; hi = [d[key][str(v)]['hi'] for v in V]
        if key == 'ceiling': ax.fill_between(V, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(V, y, ls, color=col, lw=2, marker='o', ms=5, markeredgecolor='white', markeredgewidth=1.2)
        ax.annotate(f'{lab}: {name}', (V[-1], y[-1]), xytext=(8, {('flatter', 'ceiling'): 6, ('flatter', 'thermal 1280 px 50 + 640 px 12 deg'): -6,
                    ('hillier', 'ceiling'): 6, ('hillier', 'thermal 1280 px 50 + 640 px 12 deg'): -6}[(g, key)]),
                    textcoords='offset points', fontsize=8.5, color=TXT, va='center')
need = {70: 110, 100: 191, 120: 257}
ax.set_xticks(V); ax.set_xticklabels([f'{v} km/h\n{need[v]} m needed' for v in V], fontsize=8.5, color=TXT2)
ax.set_xlim(65, 150); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f'{y}%' for y in range(0, 101, 20)], fontsize=8.5, color=TXT2)
ax.set_ylabel('roadside pedestrians that can be warned in time', fontsize=9, color=TXT2)
ax.set_title(f"Flatter half: {bt['flatter']['pedestrians']} pedestrians, {bt['flatter']['routes']} routes   ·   "
             f"hillier half: {bt['hillier']['pedestrians']}, {bt['hillier']['routes']}", fontsize=8.5, color=TXT2, loc='left')
R = a['regions']; ks = sorted(R, key=lambda k: R[k]['terrain']['mean_slope_pct'])
for k in ks:
    t = R[k]['terrain']['mean_slope_pct']; c = R[k]['ceiling']['100']; col = FLAT if t <= bt['split_mean_slope_pct'] else HILL
    bx.errorbar(t, c['pct'], yerr=[[c['pct'] - c['lo']], [c['hi'] - c['pct']]], fmt='none', ecolor=col, alpha=0.35, lw=1.2, zorder=1)
    bx.scatter(t, c['pct'], s=12 + R[k]['pedestrians'] / 4, color=col, edgecolor='white', lw=1.2, zorder=2)
for k, dx, dy in (('juelicher_boerde', 6, 4), ('oberberg', 6, -2), ('rureifel', -6, -10), ('eifel', 6, 7), ('muensterland', 6, 4)):
    bx.annotate(k.replace('_', ' ').title(), (R[k]['terrain']['mean_slope_pct'], R[k]['ceiling']['100']['pct']), xytext=(dx, dy),
                textcoords='offset points', fontsize=7.5, color=TXT2, ha='left' if dx > 0 else 'right')
bx.set_xlabel('mean terrain slope of the region (%), measured from the 1 m laser ground model', fontsize=8.5, color=TXT2)
bx.set_ylabel('line-of-sight limit at 100 km/h', fontsize=9, color=TXT2)
bx.set_ylim(0, 100); bx.set_yticks(range(0, 101, 20)); bx.set_yticklabels([f'{y}%' for y in range(0, 101, 20)], fontsize=8.5, color=TXT2)
bx.tick_params(axis='x', labelsize=8.5, colors=TXT2)
bx.set_title(f"17 regions · rank correlation {bt['spearman_slope_vs_limit100']}\ndot size = pedestrians · bars = 95% over routes",
             fontsize=8.5, color=TXT2, loc='left')
for z in (ax, bx):
    for s in ('top', 'right'): z.spines[s].set_visible(False)
    for s in ('left', 'bottom'): z.spines[s].set_color('#bbbbbb')
    z.grid(axis='y', color=GRID, lw=0.8); z.set_axisbelow(True)
f, h = bt['flatter']['sources']['ceiling']['100'], bt['hillier']['sources']['ceiling']['100']
fig.text(0.04, 0.965, f"On real rural roads at 100 km/h, terrain halves who can be warned in time: {f['pct']:.0f}% in flatter regions, {h['pct']:.0f}% in hillier ones",
         fontsize=12, weight='bold', color=TXT)
fig.text(0.04, 0.875, f"{a['cases']} pedestrians at the edge of real main roads outside towns in 17 regions of North Rhine-Westphalia.\nSight lines through the state's "
         "1 m laser models of ground, trees and buildings (Geobasis NRW); roads from OpenStreetMap. Shaded: 95% bootstrap over routes.", fontsize=8.3, color=TXT2)
plt.subplots_adjust(left=0.06, right=0.97, top=0.78, bottom=0.14, wspace=0.42)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'fig_real_roads_terrain.png')
fig.savefig(out); print('->', os.path.abspath(out))
