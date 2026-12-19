"""Offline analysis of a measure run: in-time warning vs speed, with bootstrap error bars.

    python carla_sim/analyze_run.py carla_sim/results/run5 [--out carla_sim/results/run5/analysis.json]

Every pedestrian that came into camera view is one case. For a speed V the driver needs
    R(V) = V * (2.5 s reaction + 0.3 s system) + V^2 / (2 * 3.4 m/s^2)
metres of warning. A case counts as "warned in time" at V if the first warning comes at a distance >= R(V).

Warning sources, all from the same per-frame logs (frames.csv.gz):
  ceiling   the person is in line of sight of the car's camera (no sensor can warn earlier). In run 5 "in view" needs >= 4 px in
            the 80 deg, 1280 px camera, so a person beyond about 300 m does not count: the ceiling is reliable up to ~110 km/h only.
  eye       plain night image: person stands out (contrast > 12 grey levels, > 30 px) for 3 frames in a row
  camera    YOLOv8 on the simulated low-light wide + 30 deg long-range camera, tracked, 3 of 5 frames (measured at 70 km/h)
  thermal   model: per-frame detection chance from the REAL FLIR night-thermal measurement (eval/results/range_pixels.json,
            thermal-trained model, 1280 input) as a function of the person's height in pixels for a given thermal camera,
            only while the person is in line of sight; warning after 3 of 5 frames; frames re-sampled for each speed.
            Run 5 logs have no direction, so there the person is assumed inside the lens's view (an upper bound on bends);
            from run 6 on, the lens's view is checked frame by frame and "in sight" = rendered by the camera OR reached
            by a ray (rays alone under-count: invisible collision shapes block many of them).
Error bars: 95% bootstrap over drives (people in one drive share a road).
Censoring: a person already in view at a drive's first frame is left out at speeds whose need exceeds that starting distance.
"""
import argparse, csv, glob, gzip, json, math, os
import numpy as np

REACT, SYS, DECEL = 2.5, 0.3, 3.4
SPEEDS = list(range(50, 135, 10))
HERE = os.path.dirname(os.path.abspath(__file__))
THERMAL = {'thermal 640 px, 24 deg': [(640, 24.0)], 'thermal 640 px, 12 deg': [(640, 12.0)],
           'thermal 24 + 12 deg (two lenses)': [(640, 24.0), (640, 12.0)],
           'thermal 640 px, 50 deg': [(640, 50.0)], 'thermal 1280 px, 50 deg': [(1280, 50.0)],
           'thermal 1280 px 50 + 640 px 12 deg': [(1280, 50.0), (640, 12.0)]}
WIDE_HALF = 40.0
PX_GAIN = 1.0         # sensitivity: a detector that needs 1/PX_GAIN times the pixels of our measured FLIR curve      # the simulator's 80 deg camera: the line-of-sight limit counts people inside this view
PERSON_H = 1.7


def need_m(v_kmh):
    v = v_kmh / 3.6
    return v * (REACT + SYS) + v * v / (2 * DECEL)


def pixel_curve():
    d = json.load(open(os.path.join(HERE, '..', 'eval', 'results', 'range_pixels.json')))
    key = [k for k in d if 'Thermal-trained' in k and '1280' in k][0]
    edges, probs = [], []
    for b in d[key]['bins']:
        lo = float(b['bin'].split('-')[0].rstrip('+ px')); edges.append(lo); probs.append(b['found'])
    return np.array(edges), np.array(probs), key


def load(run_dir):
    cases, seen_roads = [], {}
    for f in sorted(glob.glob(os.path.join(run_dir, '*', 'frames.csv.gz'))):
        job = os.path.basename(os.path.dirname(f))
        meta = json.load(open(os.path.join(os.path.dirname(f), 'results.json')))
        road = (meta.get('town'), meta.get('used_start'))
        if road[1] is not None and road in seen_roads:   # same map and same actual start: the same drive again
            print(f'skipping {job}: same road as {seen_roads[road]}'); continue
        seen_roads[road] = job
        rows = {}
        with gzip.open(f, 'rt') as fh:
            for r in csv.DictReader(fh):
                if r['kind'] != 'walker': continue
                rows.setdefault(r['actor'], []).append(r)
        for actor, rs in rows.items():
            rs.sort(key=lambda r: int(r['frame']))
            cases.append(dict(job=job, actor=actor,
                              car=np.array([float(r['car_m']) for r in rs]), dist=np.array([float(r['dist_m']) for r in rs]),
                              eye=np.array([int(r['eye']) for r in rs]), shown=np.array([int(r['shown']) for r in rs]),
                              frames=np.array([int(r['frame']) for r in rs])))
        lf = os.path.join(os.path.dirname(f), 'los.csv.gz')
        if os.path.exists(lf):                   # run 6+: true line of sight (ray cast) and direction for every person
            los = {}
            with gzip.open(lf, 'rt') as fh:
                for r in csv.DictReader(fh): los.setdefault(r['actor'], []).append(r)
            byid = {c['actor']: c for c in cases if c['job'] == job}
            for actor, rs in los.items():
                rs.sort(key=lambda r: int(r['frame']))
                c0 = byid.get(actor)
                rendered = set(c0['frames'].tolist()) if c0 is not None else set()
                # in sight = the camera rendered the person (>= 4 px) OR the ray reached them. The ray alone is not
                # trusted: in run 6 it called 35k rendered moments "blocked" (invisible collision shapes in the maps).
                L = dict(car=np.array([float(r['car_m']) for r in rs]), dist=np.array([float(r['dist_m']) for r in rs]),
                         bearing=np.array([float(r['bearing_deg']) for r in rs]),
                         sight=np.array([int(int(r['frame']) in rendered or int(r['los_head']) or int(r['los_torso'])) for r in rs]))
                if not (L['sight'] & (np.abs(L['bearing']) <= WIDE_HALF)).any(): continue
                c = byid.get(actor)
                if c is None:                    # in sight by ray but never big enough for the camera mask: still a case
                    c = dict(job=job, actor=actor, car=L['car'], dist=L['dist'], eye=np.zeros(len(rs), int), shown=np.zeros(len(rs), int))
                    cases.append(c)
                c['los'] = L
    return cases


def first_run(flags, dist, k):
    run = 0
    for i, f in enumerate(flags):
        run = run + 1 if f else 0
        if run >= k: return dist[i - k + 1]
    return None


def thermal_first(case, v_kmh, lenses, edges, probs, rng, draws):
    """distance of the first 3-of-5 warning, for `draws` random runs, at speed v (frames re-sampled)."""
    L = case.get('los')
    car, dist = (L['car'], L['dist']) if L else (case['car'], case['dist'])
    ds = v_kmh / 3.6 / 30.0
    s = np.arange(car[0], car[-1] + 1e-6, ds)
    idx = np.clip(np.searchsorted(car, s), 0, len(car) - 1)
    gap = np.abs(car[idx] - s)
    idx2 = np.clip(idx - 1, 0, len(car) - 1)
    better = np.abs(car[idx2] - s) < gap
    idx = np.where(better, idx2, idx); gap = np.minimum(gap, np.abs(car[idx2] - s))
    d = dist[idx] - (s - car[idx])                    # small correction for the re-sampled car position
    near = gap < 1.5                                  # no logged row nearby = not in line of sight
    miss = np.ones(len(d))
    for w_px, fov in lenses:                          # several lenses: detected if any lens detects
        seen = near & (L['sight'][idx] == 1) & (np.abs(L['bearing'][idx]) <= fov / 2) if L else near
        f = w_px / (2 * math.tan(math.radians(fov) / 2))
        h = PX_GAIN * f * PERSON_H / np.maximum(d, 1.0)
        miss *= 1 - probs[np.clip(np.searchsorted(edges, h, side='right') - 1, 0, len(probs) - 1)] * (h >= edges[0]) * seen
    p = 1 - miss
    hits = rng.random((draws, len(p))) < p[None, :]
    out = np.full(draws, -1.0)
    c = np.cumsum(np.pad(hits, ((0, 0), (1, 0))), axis=1)
    win = c[:, 5:] - c[:, :-5] if hits.shape[1] >= 5 else np.zeros((draws, 0))
    for k in range(draws):
        ok = np.nonzero(win[k] >= 3)[0] if win.shape[1] else []
        if len(ok): out[k] = d[ok[0] + 4]
        elif hits.shape[1] < 5 and hits[k].sum() >= 3: out[k] = d[np.nonzero(hits[k])[0][2]]
    return out


def analyze(cases, draws=200, boot=2000, measured=True, thermal=None):
    """cases: dicts with job (bootstrap cluster), car, dist and, when measured, eye/shown; optional los. Returns the result dict."""
    edges, probs, curve_name = pixel_curve()
    rng = np.random.default_rng(0)
    jobs = sorted({c['job'] for c in cases}); job_idx = np.array([jobs.index(c['job']) for c in cases])
    # per case, per speed: in-time indicator (thermal: probability over draws)
    TH = {k: THERMAL[k] for k in (thermal or THERMAL)}
    sources = ['ceiling'] + (['eye', 'camera (measured, 70 km/h)'] if measured else []) + list(TH)
    M = {s: np.zeros((len(cases), len(SPEEDS))) for s in sources}
    # a person already in view at the first frame of a drive has an unknown (earlier) first-sight distance:
    # at speeds where that starting distance is not enough, the case is left out (censored), for every source alike
    valid = np.ones((len(cases), len(SPEEDS)), bool)
    for i, c in enumerate(cases):
        L = c.get('los')
        if L is not None:
            vis = (L['sight'] == 1) & (np.abs(L['bearing']) <= WIDE_HALF)
            if not vis.any(): continue                 # never in sight: not censored, it simply can never be warned
            k0 = int(np.argmax(vis)); first_car, first_d = L['car'][k0], L['dist'][k0]
        else:
            first_car, first_d = c['car'][0], c['dist'][0]
        if first_car < 3:
            for j, v in enumerate(SPEEDS): valid[i, j] = first_d >= need_m(v)
    for i, c in enumerate(cases):
        if c.get('los'):
            L = c['los']; vis = (L['sight'] == 1) & (np.abs(L['bearing']) <= WIDE_HALF)
            ceil_d = L['dist'][vis].max() if vis.any() else -1.0   # never in sight during the whole approach
        else:
            ceil_d = c['dist'].max()                   # run 5: "in view" = at least 4 px in the camera mask
        if measured:
            eye_d = first_run(c['eye'], c['dist'], 3)
            cam = np.nonzero(c['shown'])[0]; cam_d = c['dist'][cam[0]] if len(cam) else None
        for j, v in enumerate(SPEEDS):
            R = need_m(v)
            M['ceiling'][i, j] = ceil_d >= R
            if measured:
                M['eye'][i, j] = eye_d is not None and eye_d >= R
                M['camera (measured, 70 km/h)'][i, j] = cam_d is not None and cam_d >= R
            for name, lenses in TH.items():
                M[name][i, j] = np.mean(thermal_first(c, v, lenses, edges, probs, rng, draws) >= R)
    res = dict(cases=len(cases), drives=len(jobs), speeds_kmh=SPEEDS, need_m={v: round(need_m(v), 1) for v in SPEEDS},
               thermal_curve=curve_name, sources={})
    def rate(m, rows):
        v = valid[rows]; return (m[rows] * v).sum(0) / np.maximum(v.sum(0), 1)
    for s in sources:
        mean = rate(M[s], np.arange(len(cases)))
        boots = []
        for _ in range(boot):
            pick = rng.integers(0, len(jobs), len(jobs))
            rows = np.concatenate([np.nonzero(job_idx == p)[0] for p in pick])
            boots.append(rate(M[s], rows))
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        res['sources'][s] = {str(v): dict(pct=round(100 * m, 1), lo=round(100 * l, 1), hi=round(100 * h, 1))
                             for v, m, l, h in zip(SPEEDS, mean, lo, hi)}
    # share of the line-of-sight ceiling that each source reaches
    res['cases_per_speed'] = {str(v): int(valid[:, j].sum()) for j, v in enumerate(SPEEDS)}
    res['share_of_ceiling'] = {s: {str(v): (round(100 * (M[s][:, j] * valid[:, j]).sum() / (M['ceiling'][:, j] * valid[:, j]).sum(), 1)
                                            if (M['ceiling'][:, j] * valid[:, j]).sum() else None)
                                   for j, v in enumerate(SPEEDS)} for s in sources if s != 'ceiling'}
    return res


def report(res):
    sources = list(res['sources'])
    print(f"{res['cases']} pedestrians in view, {res['drives']} drives/routes; cases per speed after censoring: {res['cases_per_speed']}")
    print('speed  need   ' + '  '.join(f'{s[:22]:>22}' for s in sources))
    for v in SPEEDS:
        print(f'{v:4d}  {need_m(v):5.0f}m ' + '  '.join(
            f"{res['sources'][s][str(v)]['pct']:5.1f}% [{res['sources'][s][str(v)]['lo']:4.1f}-{res['sources'][s][str(v)]['hi']:4.1f}]".rjust(22) for s in sources))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run_dir'); ap.add_argument('--out'); ap.add_argument('--draws', type=int, default=200)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    res = analyze(load(a.run_dir), a.draws, a.boot)
    out = a.out or os.path.join(a.run_dir, 'analysis.json')
    json.dump(res, open(out, 'w'), indent=1)
    report(res)
    print('->', out)


if __name__ == '__main__':
    main()
