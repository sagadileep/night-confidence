"""How wide should the heat camera look? Tested on the 925 real night crash sites of study1 (NRW) and study_TH (Thuringia).
python angle.py   -> result.json. Needs only the files in realroads/results."""
import numpy as np, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', '..', 'realroads', 'results')
# one look finds the person, by distance: mix "three", strict limit, LYNRED night recordings on foot (camera: 640 points, focal length 1,200 points = 30 degrees)
D = np.arange(10, 201, 10)
P = np.array([78, 99, 100, 100, 99, 95, 94, 94, 99, 98, 94, 88, 83, 56, 56, 21, 25, 17, 4, 0]) / 100
PEOPLE = {'along': 0., 'walk': 1.4, 'run': 3., 'cyclist': 4.2}; DEER = 10.                       # own speed across the road, m/s
MIXES = {'even': (.25, .25, .25, .25), 'mostly walking across': (.25, .6, .1, .05),
         'mostly along the road': (.7, .2, .05, .05), 'many cyclists': (.3, .2, .1, .4)}
SPEEDS = (70, 80, 100); ANGLES = np.arange(16, 71, 2); PH = (np.arange(6) + .5) / 6
stop = lambda v: v / 3.6 * 1.5 + (v / 3.6) ** 2 / 14                                             # 1.5 s reaction, 7 m/s2
foc = lambda a, w: w / 2 / np.tan(np.radians(a / 2))

def load():
    cases = []; grid = np.arange(0, 260.)
    for rn in ('study1', 'study_TH'):
        real = {x['cid'] for x in json.load(open(f'{R}/{rn}/sites.json'))['sites'] if x['year'] != 0}  # year 0 = random comparison spot
        for f in sorted(glob.glob(f'{R}/{rn}/chunks/*.npz')):
            z = np.load(f); off = z['offsets']
            for i, m in enumerate(json.loads(str(z['meta']))):
                if m['kind'] != 'crash' or m['cid'] not in real: continue
                sl = slice(off[i], off[i + 1]); d = z['dist'][sl].astype(float); o = np.argsort(d)
                cases.append((rn + m['cid'], m['side'], np.interp(grid, d[o], z['bearing'][sl].astype(float)[o]),
                              np.interp(grid, d[o], (z['sight'][sl] == 1)[o].astype(float), right=0) > .5))
    return np.array([c[0] for c in cases]), np.array([c[1] for c in cases]), np.array([c[2] for c in cases]), np.array([c[3] for c in cases])

def look(a, v, vp, w, sig):
    """chance per case that the person is found twice in a row (3 looks a second) before the stopping distance.
    One person is lucky or unlucky for the whole drive, this fits the exam (100, 98, 94 in time at 50, 80, 100 km/h)."""
    vm = v / 3.6; out = np.zeros(len(B))
    for q in PH:
        d = stop(v) + vm / 3 * (q + np.arange(20)); d = d[d < 255]; i = np.round(d).astype(int)
        ang = B[:, i] + side[:, None] * np.degrees(np.arctan(vp / vm))                              # on collision course: constant extra angle
        p = np.where(S[:, i] & (np.abs(ang) <= a / 2), np.interp(d / (foc(a, w) / 1200 * sig), D, P, right=0)[None], 0)
        out += np.minimum(p[:, :-1], p[:, 1:]).max(1) / len(PH)
    return out

if __name__ == '__main__':
    sites, side, B, S = load(); u, iv = np.unique(sites, return_inverse=True); cn = np.bincount(iv)
    per = lambda x: np.bincount(iv, x) / cn; W = np.random.default_rng(1).integers(0, len(u), (1000, len(u)))
    res = dict(sites=len(u), cases=len(B), road_allows={v: round(100 * per(S[:, int(stop(v) + v / 3.6 * .5)].astype(float)).mean(), 1) for v in SPEEDS}, by_mix={}, by_speed={}, deer={})
    for w in (640, 1280):
        for sig in (1., .92, .84):
            T = {(a, v, n): per(look(a, v, vp, w, sig)) for a in ANGLES for v in SPEEDS for n, vp in PEOPLE.items()}; out = {}
            for mn, mx in MIXES.items():
                M = np.array([sum(k * T[a, v, n] for k, n in zip(mx, PEOPLE) for v in SPEEDS) / len(SPEEDS) for a in ANGLES]); m = 100 * M.mean(1)
                bs = [ANGLES[M[:, k].mean(1).argmax()] for k in W[:300]]
                out[mn] = dict(best=int(ANGLES[m.argmax()]), best_95=[int(np.percentile(bs, q)) for q in (2.5, 97.5)], score={int(a): round(x, 1) for a, x in zip(ANGLES, m)})
            out['largest_loss_over_mixes'] = {int(a): round(max(max(o['score'].values()) - o['score'][int(a)] for k, o in out.items() if k in MIXES), 1) for a in ANGLES}
            res['by_mix'][f'{w}_window{sig}'] = out
            if sig == .92:
                for a in (24, 28, 30, 36, 42, 48):
                    for v in SPEEDS:
                        for n in PEOPLE: b = 100 * T[a, v, n][W].mean(1); res['by_speed'][f'{w}_{a}deg_{v}_{n}'] = [round(100 * T[a, v, n].mean(), 1), round(np.percentile(b, 2.5), 1), round(np.percentile(b, 97.5), 1)]
                        res['deer'][f'{w}_{a}deg_{v}'] = round(100 * per(look(a, v, DEER, w, sig)).mean(), 1)
    json.dump(res, open(os.path.join(HERE, 'result.json'), 'w'), indent=1)
    print(res['sites'], 'sites', res['cases'], 'cases; road allows', res['road_allows'])
    for k, o in res['by_mix'].items():
        L = o['largest_loss_over_mixes']; b = min(L, key=L.get); print(k, {m: (o[m]['best'], o[m]['best_95']) for m in MIXES}, '| safest angle', b, L[b], '| loss 24/28/30/42', [L[a] for a in (24, 28, 30, 42)], '| mean 24/28/30/42/48', [round(np.mean([o[m]['score'][a] for m in MIXES]), 1) for a in (24, 28, 30, 42, 48)])
    print({k: v for k, v in res['deer'].items() if k.split('_')[1] in ('24deg', '30deg', '42deg')}); print({k: v[0] for k, v in res['by_speed'].items() if '_100_' in k and ('30deg' in k or '1280_42' in k or '640_24' in k)})
