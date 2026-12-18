"""Figure: share of pedestrians warned in time vs speed (from analysis.json).  python carla_sim/plot_run.py carla_sim/results/run5"""
import json, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = sys.argv[1]; a = json.load(open(os.path.join(run, 'analysis.json')))
V = a['speeds_kmh']
TXT, TXT2, GRID, NEUTRAL = '#191919', '#666666', '#e6e6e6', '#4d4d4d'
S = [('ceiling', 'Line-of-sight limit (any sensor)', NEUTRAL, '--'),
     ('thermal 640 px, 12 deg', 'Thermal camera, 12° (model, real FLIR data)', '#257de0', '-'),
     ('camera (measured, 70 km/h)', 'Normal low-light camera + detector (measured)', '#f47230', '-'),
     ('eye', 'Driver with headlights (eye check)', '#00b894', '-')]
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=200)
ax.axvspan(112, 133, color='#f4f4f4', zorder=0)
ax.text(122, 93, 'above 110 km/h the\nlimit is under-measured', ha='center', va='top', fontsize=8.5, color=TXT2)
for key, label, col, ls in S:
    d = a['sources'][key]
    y = [d[str(v)]['pct'] for v in V]; lo = [d[str(v)]['lo'] for v in V]; hi = [d[str(v)]['hi'] for v in V]
    if key in ('ceiling', 'thermal 640 px, 12 deg'): ax.fill_between(V, lo, hi, color=col, alpha=0.10, lw=0)
    ax.plot(V, y, ls, color=col, lw=2, marker='o', ms=4.5, markeredgecolor='white', markeredgewidth=1.2, zorder=3)
    ax.annotate(label, (V[-1], y[-1]), xytext=(8, {'ceiling': 10, 'thermal 640 px, 12 deg': -8, 'camera (measured, 70 km/h)': 12, 'eye': -8}[key]),
                textcoords='offset points', fontsize=9, color=TXT, va='center')
ax.axvline(100, color=GRID, lw=1, zorder=1)
c, t = a['sources']['ceiling']['100'], a['sources']['thermal 640 px, 12 deg']['100']
ax.annotate(f"100 km/h: only {c['pct']:.0f}% [{c['lo']:.0f}–{c['hi']:.0f}] are in sight early enough;\nthermal reaches {t['pct']:.0f}%, camera and eye 0%",
            (100, c['pct']), xytext=(58, 12), textcoords='data', fontsize=9, color=TXT,
            arrowprops=dict(arrowstyle='-', color=TXT2, lw=0.8))
ax.set_xlim(48, 132); ax.set_ylim(-2, 100)
ax.set_xticks(V); ax.set_xticklabels([f'{v}\n{a["need_m"][str(v)]:.0f} m' for v in V], fontsize=8.5, color=TXT2)
ax.set_yticks(range(0, 101, 20)); ax.set_yticklabels([f'{y}%' for y in range(0, 101, 20)], fontsize=8.5, color=TXT2)
ax.set_xlabel('speed (km/h) and warning distance needed to stop (2.8 s reaction, 3.4 m/s²)', fontsize=9, color=TXT2)
ax.set_ylabel('pedestrians warned in time', fontsize=9, color=TXT2)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color('#bbbbbb')
ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.text(0.06, 0.965, 'At night above ~90 km/h, the road, not the sensor, decides who can be warned in time', fontsize=12, weight='bold', color=TXT)
fig.text(0.06, 0.925, f"CARLA simulator, {a['drives']} night drives on 3 maps, {a['cases']} roadside pedestrians in view. Shaded: 95% bootstrap over drives.",
         fontsize=8.5, color=TXT2)
plt.subplots_adjust(left=0.08, right=0.66, top=0.86, bottom=0.16)
out = os.path.join(os.path.dirname(__file__), '..', 'docs', 'fig_in_time_vs_speed.png')
fig.savefig(out); print('->', os.path.abspath(out))
