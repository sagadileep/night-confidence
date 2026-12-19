"""Combine all regions of a real-road run: in-time share vs speed with bootstrap over routes, per region too.
    python realroads/analyze_real.py realroads/results/<run>
"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
import region as RG
import analyze_run as AR


def main(run_dir, draws=200, boot=2000):
    regions = sorted(glob.glob(os.path.join(run_dir, '*', 'cases.npz')))
    allc, per = [], {}
    for f in regions:
        name = os.path.basename(os.path.dirname(f)); cs = RG.load_cases(f)
        if not cs: continue
        allc += cs
        r = AR.analyze(cs, draws=max(20, draws // 4), boot=max(200, boot // 4), measured=False)
        per[name] = dict(pedestrians=len(cs), routes=r['drives'], ceiling={v: r['sources']['ceiling'][v] for v in ('70', '100', '120')})
    res = AR.analyze(allc, draws=draws, boot=boot, measured=False)
    res['regions'] = per
    # terrain, measured per region: flatter half vs hillier half (split at the median slope), and the trend over regions
    terr = {}
    for f in regions:
        name = os.path.basename(os.path.dirname(f)); rj = os.path.join(os.path.dirname(f), 'region.json')
        if name in per and os.path.exists(rj): terr[name] = json.load(open(rj)).get('terrain')
    if len(terr) >= 4 and all(terr.values()):
        import numpy as np
        for k in per: per[k]['terrain'] = terr.get(k)
        cut = float(np.median([t['mean_slope_pct'] for t in terr.values()]))
        groups = {'flatter': [c for c in allc if terr[c['meta']['region']]['mean_slope_pct'] <= cut],
                  'hillier': [c for c in allc if terr[c['meta']['region']]['mean_slope_pct'] > cut]}
        res['by_terrain'] = dict(split_mean_slope_pct=cut)
        for g, cs in groups.items():
            r = AR.analyze(cs, draws=max(20, draws // 2), boot=boot, measured=False)
            res['by_terrain'][g] = dict(regions=sorted({c['meta']['region'] for c in cs}), pedestrians=len(cs), routes=r['drives'],
                                        sources={s: {v: r['sources'][s][v] for v in ('70', '100', '120')} for s in r['sources']})
        xs = np.array([terr[k]['mean_slope_pct'] for k in per]); ys = np.array([per[k]['ceiling']['100']['pct'] for k in per])
        w = np.array([per[k]['pedestrians'] for k in per], float)
        rank = lambda a: np.argsort(np.argsort(a))
        res['by_terrain']['spearman_slope_vs_limit100'] = round(float(np.corrcoef(rank(xs), rank(ys))[0, 1]), 2)
        b = np.polyfit(xs, ys, 1, w=np.sqrt(w)); res['by_terrain']['limit100_per_slope_pct'] = round(float(b[0]), 2)
    json.dump(res, open(os.path.join(run_dir, 'analysis.json'), 'w'), indent=1)
    AR.report(res)
    for k, v in sorted(per.items(), key=lambda kv: (kv[1].get('terrain') or {}).get('mean_slope_pct', 0)):
        c = v['ceiling']['100']; t = v.get('terrain') or {}
        print(f"  {k:18s} slope {t.get('mean_slope_pct', '?'):>5}%  {v['pedestrians']:4d} pedestrians, {v['routes']:3d} routes: "
              f"limit at 100 km/h {c['pct']:.0f}% [{c['lo']:.0f}-{c['hi']:.0f}]")
    if 'by_terrain' in res:
        bt = res['by_terrain']
        for g in ('flatter', 'hillier'):
            c = bt[g]['sources']['ceiling']['100']
            print(f"  {g}: {bt[g]['pedestrians']} pedestrians, {bt[g]['routes']} routes -> limit at 100 km/h {c['pct']:.0f}% [{c['lo']:.0f}-{c['hi']:.0f}]")
        print(f"  rank correlation slope vs limit: {bt['spearman_slope_vs_limit100']}; trend {bt['limit100_per_slope_pct']} points per % slope")
    return res


if __name__ == '__main__':
    main(sys.argv[1])
