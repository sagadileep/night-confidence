"""How much do the thermal results depend on the detector? Re-run the thermal part on all real-road pedestrians with
detectors that need fewer pixels than our measured FLIR curve: 1.4x (mild) and 2x (about the JRC field result read in full: >80% confidence at ~16 px VGA, ~11 px QVGA and
2x (about Lynred's: 80% at ~9-12 px).   python realroads/sensitivity.py realroads/results/realroads4"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
import glob, region as RG, analyze_run as AR
run = sys.argv[1]
cases = [c for f in sorted(glob.glob(os.path.join(run, '*', 'cases.npz'))) for c in RG.load_cases(f)]
lenses = ['thermal 640 px, 12 deg', 'thermal 1280 px 50 + 640 px 12 deg']
out = {}
for gain, label in ((1.0, 'our FLIR curve (measured)'), (1.4, 'JRC-like detector (1.4x fewer pixels)'), (2.0, 'Lynred-like detector (2x fewer pixels)')):
    AR.PX_GAIN = gain
    r = AR.analyze(cases, draws=60, boot=400, measured=False, thermal=lenses)
    out[label] = {s: {v: r['sources'][s][v] for v in ('70', '100', '120')} for s in r['sources']}
    print(label); [print(f"   {s:38s} " + '  '.join(f"{v}: {r['sources'][s][v]['pct']:4.0f}% [{r['sources'][s][v]['lo']:.0f}-{r['sources'][s][v]['hi']:.0f}]" for v in ('70', '100', '120'))) for s in r['sources']]
json.dump(out, open(os.path.join(run, 'sensitivity_detector.json'), 'w'), indent=1)
