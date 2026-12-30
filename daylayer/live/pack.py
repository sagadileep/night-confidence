"""packs recorded drives for the live program, with weights that never learned from the drive. usage: python pack.py <data> <ten> <out folder>"""
import sys, os, json, shutil; OUT = sys.argv[3]; sys.argv = sys.argv[:3]; H_ = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H_, '..', 'joined')); import joined as J; from joined import *
DR = [('Heavy_Rain/2025_07_16_23_28_52', '1_heavy_rain', 'Heavy rain', 'wet', 5.), ('Clear/2025_06_27_02_37_22', '2_dry_people', 'Dry night, people at the road', 'dry', 7.), ('Clear/2025_06_27_02_07_01', '3_dry_fast', 'Dry night, fast road', 'dry', 7.), ('Light_Rain/2025_07_16_21_16_02', '4_light_rain', 'Light rain', 'wet', 5.)]
if __name__ == '__main__':
    dets = {k: json.load(open(os.path.join(DET, k + '.json'))) for k in ('old', 'rain', 'cam')}; D = {n: Drive(n) for n in T}; [d.full() for d in D.values()]; O = {n: candidates(D[n], dets) for n in T}; use = ('cam', 'radar', 'memory'); js = lambda m: dict(mean=m[0].mean_.tolist(), scale=m[0].scale_.tolist(), coef=m[1].coef_[0].tolist(), b=float(m[1].intercept_[0])); S2 = json.load(open(os.path.join(H, 'results', 'scores2.json')))['A thermal picture']['JOINED']
    G = lambda c: feat(c, use) + [c['p'] if c['p'] is not None else -4., c['mem'], np.log1p(c['age']), max(c['mem'], 0) * float(c['p'] is None), float(c['p'] is None)]
    for name, short, title, road, grip in DR:
        L = [n for n in T if n != name]; X, y = [], []
        for n in L:
            for k in range(0, D[n].n, 3):
                for c in O[n][k]['C']:
                    b = truth(D[n], k, c)
                    if b is not None: X.append(feat(c, use)); y.append(b)
        m1 = fit(X, y); X, y = [], []
        for n in L:
            M = memory(D[n], O[n], [m1.decision_function(np.array([feat(c, use) for c in o['C']])).tolist() if o['C'] else [] for o in O[n]])
            for k in range(0, D[n].n, 3):
                for c in M[k]:
                    b = truth(D[n], k, c)
                    if b is not None: X.append(G(c)); y.append(b)
        m2 = fit(X, y); d = D[name]; o = os.path.join(OUT, short); [os.makedirs(os.path.join(o, q), exist_ok=True) for q in ('rgb', 'thermal', 'radar')]; ext = {}
        for k, f in enumerate(d.F):
            for q, key in (('rgb', 'rgb_left_path'), ('thermal', 'thermal_left_path')): p = os.path.join(ROOT, f['sensor'][key]); ext[q] = os.path.splitext(p)[1]; shutil.copy(p, os.path.join(o, q, f'{k:03d}' + ext[q]))
            r = np.load(os.path.join(ROOT, f['sensor']['radar_path'])); np.save(os.path.join(o, 'radar', f'{k:03d}.npy'), np.stack([r[q] for q in ('x', 'y', 'z', 'doppler', 'power')], 1).astype(np.float32))
        A = lambda v: np.asarray(v, float).tolist(); json.dump(dict(name=name, title=title, road=road, grip=grip, limit=S2['threshold'], ext=ext, Kt=A(d.Kt), Kc=A(d.Kc), Lt=A(d.Lt), Lc=A(d.Lc), Rt=A(d.Rt), t=A(d.t - d.t[0]), pose=[A(p) for p in d.pose], weights=dict(m1=js(m1), m2=js(m2)), source='DSERT-RoLL, CC BY-NC 4.0'), open(os.path.join(o, 'meta.json'), 'w')); print(short, d.n, ext, flush=True)
