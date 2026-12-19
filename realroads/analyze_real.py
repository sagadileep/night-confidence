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
    json.dump(res, open(os.path.join(run_dir, 'analysis.json'), 'w'), indent=1)
    AR.report(res)
    for k, v in per.items():
        c = v['ceiling']['100']; print(f"  {k:14s} {v['pedestrians']:4d} pedestrians, {v['routes']:3d} routes: line-of-sight limit at 100 km/h {c['pct']:.0f}% [{c['lo']:.0f}-{c['hi']:.0f}]")
    return res


if __name__ == '__main__':
    main(sys.argv[1])
