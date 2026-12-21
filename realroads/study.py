"""study1: the full study for the journal paper.

1. ALL eligible night pedestrian crash sites in NRW 2019-2025 (no sample), town-edge sites kept and flagged.
2. The legal speed limit at each site (OpenStreetMap maxspeed; German rural default 100 km/h if untagged, flagged).
   "Sight-safe speed": the highest speed at which a perfect forward sensor could still warn in time at that spot.
3. Case-control: random spots on the same kind of roads across NRW (no crash), same rules. Does a hidden spot have higher
   odds of a night pedestrian crash, after adjusting for distance to the next village, slope, road class and speed limit?
4. Sensor requirements: field of view and horizontal pixels a forward sensor needs to reach the physical ceiling, from the
   bearing of each warnable person at the moment the car is at stopping distance, and published detection sizes
   (JRC/Lynred VGA ~16 px, Lynred/QVGA ~11 px for >80% confidence).
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
import crashes as C
import region as RG

REACT, DECEL, HALF = 2.8, 3.4, 40.0           # same as the rest of the project: 2.5 s + 0.3 s, 3.4 m/s2, +-40 deg


def need_m(v_kmh):
    v = v_kmh / 3.6
    return v * REACT + v * v / (2 * DECEL)


def sight_safe_kmh(d):
    """highest speed whose stopping need fits in the first-sight distance d (m)"""
    if d <= 0: return 0.0
    return 3.6 * DECEL * (-REACT + math.sqrt(REACT ** 2 + 2 * d / DECEL))


def network_spots(osm, n, seed=0, min_town_m=C.TOWN_MARGIN):
    """random spots on main roads outside towns, uniform per metre of road (the 'no crash' sample)."""
    from shapely.geometry import Point
    lens = np.array([ln.length for ln in osm.lines]); p = lens / lens.sum()
    rng = np.random.default_rng(seed); out, tries = [], 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        i = int(rng.choice(len(lens), p=p)); pt = osm.lines[i].interpolate(rng.random() * lens[i])
        P = np.array([[pt.x, pt.y]])
        if osm.builtup(P)[0]: continue
        out.append(dict(cid=f'net_{len(out):05d}', year=0, x=float(pt.x), y=float(pt.y), severity=None))
    return out


def per_site(run_dir):
    """one row per site with the case-level first-sight distances"""
    import glob
    rows = {}
    for f in sorted(glob.glob(os.path.join(run_dir, 'chunks', '*.npz'))):
        for c in RG.load_cases(f):
            m = c['meta']
            if m['kind'] != 'crash': continue                     # the +-150 m same-road spots are not used here
            L = c['los']; vis = (L['sight'] == 1) & (np.abs(L['bearing']) <= HALF)
            d = float(L['dist'][vis].max()) if vis.any() else -1.0
            # bearing of the person when the car is at stopping distance for 100 km/h (for the sensor requirement)
            R = need_m(100); j = np.nonzero(L['dist'] <= R)[0]
            b = float(abs(L['bearing'][j[0]])) if len(j) else np.nan
            r = rows.setdefault(m['cid'], dict(cid=m['cid'], crash=not m['cid'].startswith('net_'), first=[], bearing100=[],
                                                approach_in_town=[], slope=m.get('local_slope_pct'), speed=m.get('maxspeed_kmh'),
                                                imputed=m.get('maxspeed_imputed'), highway=m.get('highway'), dist_town=m.get('dist_town_m'),
                                                severity=m.get('severity'), year=m.get('year')))
            r['first'].append(d); r['bearing100'].append(b); r['approach_in_town'].append(bool(m.get('approach_in_town')))
    return list(rows.values())


def _share(rows, f, boot=2000, seed=0):
    x = np.array([np.mean([f(r, d) for d in r['first']]) for r in rows], float)
    rng = np.random.default_rng(seed)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(boot)] if len(x) else [np.nan]
    return dict(pct=round(100 * x.mean(), 1) if len(x) else None, lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1), sites=len(x))


def analyze(run_dir):
    rows = per_site(run_dir); crash = [r for r in rows if r['crash']]; net = [r for r in rows if not r['crash']]
    res = dict(crash_sites=len(crash), network_spots=len(net))
    open_ = [r for r in crash if not any(r['approach_in_town'])]; edge = [r for r in crash if any(r['approach_in_town'])]
    res['warnable'] = {}
    for name, grp in (('all_crash_sites', crash), ('open_country', open_), ('town_edge', edge), ('network_spots', net)):
        res['warnable'][name] = {str(v): _share(grp, lambda r, d, v=v: d >= need_m(v)) for v in (70, 100, 120)}
        res['warnable'][name]['legal_limit'] = _share(grp, lambda r, d: d >= need_m(r['speed']))
    # sight-safe speed vs the legal limit
    vs = np.array([np.median([sight_safe_kmh(d) for d in r['first']]) for r in crash])
    lim = np.array([r['speed'] for r in crash], float)
    res['sight_safe_speed'] = dict(median_kmh=round(float(np.median(vs)), 1),
                                   p25_kmh=round(float(np.percentile(vs, 25)), 1), p75_kmh=round(float(np.percentile(vs, 75)), 1),
                                   share_limit_above_sight_safe_pct=round(100 * float(np.mean(lim > vs)), 1),
                                   share_limit_above_by_20_pct=round(100 * float(np.mean(lim > vs + 20)), 1),
                                   speed_limit_imputed_pct=round(100 * float(np.mean([bool(r['imputed']) for r in crash])), 1),
                                   limits=dict(zip(*[a.tolist() for a in np.unique(lim, return_counts=True)])))
    # case-control: logistic regression crash ~ hidden at legal limit + log distance to town + slope + road class + limit
    try:
        import statsmodels.api as sm
        X, y = [], []
        for r in crash + net:
            hidden = float(np.mean([d < need_m(r['speed']) for d in r['first']]))
            X.append([hidden, math.log1p(max(r['dist_town'] or 0, 0)), r['slope'] or 0.0,
                      1.0 if r['highway'] == 'primary' else 0.0, 1.0 if r['highway'] == 'secondary' else 0.0, (r['speed'] or 100) / 10.0])
            y.append(1.0 if r['crash'] else 0.0)
        X = sm.add_constant(np.array(X)); fit = sm.Logit(np.array(y), X).fit(disp=0)
        names = ['const', 'hidden_at_limit', 'log_dist_town', 'slope_pct', 'primary', 'secondary', 'limit_per_10kmh']
        ci = fit.conf_int()
        res['case_control'] = {n: dict(odds_ratio=round(float(np.exp(fit.params[i])), 3), lo=round(float(np.exp(ci[i][0])), 3),
                                       hi=round(float(np.exp(ci[i][1])), 3), p=round(float(fit.pvalues[i]), 4)) for i, n in enumerate(names) if n != 'const'}
        res['case_control']['n'] = len(y)
    except Exception as e:
        res['case_control'] = dict(error=str(e)[:200])
    # distance-to-town bands: is the crash/no-crash difference in hiddenness the same near villages and far away?
    bands = [(0, 100), (100, 300), (300, 1000), (1000, 1e9)]; res['by_distance_to_town'] = []
    for lo, hi in bands:
        c_ = [r for r in crash if lo <= (r['dist_town'] or 0) < hi]; n_ = [r for r in net if lo <= (r['dist_town'] or 0) < hi]
        f = lambda r, d: d < need_m(r['speed'])
        res['by_distance_to_town'].append(dict(band_m=f'{lo}-{hi if hi < 1e9 else "more"}', crash_sites=len(c_), network_spots=len(n_),
                                               crash_hidden_at_limit=_share(c_, f)['pct'], network_hidden_at_limit=_share(n_, f)['pct']))
    # sensor requirements at 100 km/h: field of view to cover the warnable people, and pixels for a detector
    R = need_m(100); b = np.array([bb for r in crash for d, bb in zip(r['first'], r['bearing100']) if d >= R and np.isfinite(bb)])
    req = {}
    for cover in (80, 90, 95):
        fov = 2 * float(np.percentile(b, cover)) if len(b) else None
        req[f'{cover}pct'] = dict(fov_deg=round(fov, 1) if fov else None,
                                  h_pixels_16px=int(math.ceil(16 * math.radians(fov) * R / 1.7)) if fov else None,
                                  h_pixels_11px=int(math.ceil(11 * math.radians(fov) * R / 1.7)) if fov else None)
    res['sensor_requirement_100kmh'] = dict(stopping_distance_m=round(R, 1), warnable_cases=int(len(b)), cover=req,
                                            note='field of view = twice the bearing that covers that share of warnable people at stopping '
                                                 'distance; pixels = horizontal pixels so a 1.7 m person is 16 (JRC VGA) or 11 (QVGA) px tall there')
    json.dump(res, open(os.path.join(run_dir, 'analysis.json'), 'w'), indent=1)
    return res


def report(res):
    w = res['warnable']
    print(f"\n{res['crash_sites']} night pedestrian crash sites, {res['network_spots']} random spots on the same kind of roads")
    for name in ('all_crash_sites', 'open_country', 'town_edge', 'network_spots'):
        r = w[name]
        print(f"  {name:16s} ({r['100']['sites']:4d}): warnable at 70 {r['70']['pct']}%, 100 {r['100']['pct']}% "
              f"[{r['100']['lo']}-{r['100']['hi']}], 120 {r['120']['pct']}%, at the legal limit {r['legal_limit']['pct']}%")
    s = res['sight_safe_speed']
    print(f"  sight-safe speed at crash sites: median {s['median_kmh']} km/h (IQR {s['p25_kmh']}-{s['p75_kmh']}); "
          f"legal limit above it at {s['share_limit_above_sight_safe_pct']}% of sites, by more than 20 km/h at {s['share_limit_above_by_20_pct']}%")
    cc = res['case_control']
    if 'hidden_at_limit' in cc:
        h = cc['hidden_at_limit']
        print(f"  case-control: odds ratio for a hidden spot {h['odds_ratio']} [{h['lo']}-{h['hi']}], p={h['p']} (n={cc['n']})")
    for b in res['by_distance_to_town']:
        print(f"    {b['band_m']:>10s} m from a village: hidden at the limit, crash {b['crash_hidden_at_limit']}% ({b['crash_sites']}) "
              f"vs no-crash {b['network_hidden_at_limit']}% ({b['network_spots']})")
    q = res['sensor_requirement_100kmh']
    for k, v in q['cover'].items():
        print(f"  sensor at 100 km/h to cover {k} of warnable people: {v['fov_deg']} deg, {v['h_pixels_16px']} px wide (16 px rule) / {v['h_pixels_11px']} px (11 px)")


# ---------------------------------------------------------------- who could have prevented it? (post-processing, no new run)
def decompose(run_dir, reaches=(40, 60, 80, 150), speeds=(70, 100, 120)):
    """Split crash sites by what limits a warning in time, for a headlight reach H (m):
       road-hidden:   first sight < stopping need       -> no vehicle sensor can help; only speed or the road itself
       light-limited: road allows it, headlights do not -> a night sensor (thermal / radar / lidar) could have warned
       light-enough:  headlights alone reach the stopping need (driver could see in time, if attentive)
    H is swept because real reach depends on beam, clothing and the driver: low beam and dark clothing are often tens of metres,
    high beam reaches further but is rarely used (UMTRI: 3.1% of night distance; 25.4% on empty rural roads)."""
    rows = [r for r in per_site(run_dir) if r['crash']]
    out = {}
    for v in list(speeds) + ['legal_limit']:
        out[str(v)] = {}
        for H in reaches:
            hid = lit = ok = 0.0
            for r in rows:
                R = need_m(r['speed'] if v == 'legal_limit' else v)
                for d in r['first']:
                    w = 1.0 / len(r['first'])
                    if d < R: hid += w
                    elif min(d, H) < R: lit += w
                    else: ok += w
            n = max(1, len(rows))
            out[str(v)][f'H{H}'] = dict(road_hidden_pct=round(100 * hid / n, 1), sensor_opportunity_pct=round(100 * lit / n, 1),
                                        headlights_enough_pct=round(100 * ok / n, 1))
    json.dump(out, open(os.path.join(run_dir, 'decompose.json'), 'w'), indent=1)
    return out


# ---------------------------------------------------------------- who brakes? (post-processing, no new run)
BRAKING = {   # (reaction mean, sd [s]; deceleration mean, sd [m/s2])
    'driver_design': (2.8, 0, 3.4, 0),                 # design values + 0.3 s warning delay
    'driver_typical': (1.5, 0.4, 4.2, 0.6),            # Lerner 1995, Fambro 1997, as used by Liu et al. 2026
    'assisted': (1.8, 0.9, 4.8, 1.6),                  # partly automated, Liu et al. 2026
    'automatic': (0.7, 0.5, 6.0, 0),                   # system reaction Liu et al. 2026; AEB deceleration Utriainen 2020
    'automatic_weak': (0.7, 0.5, 4.0, 0)}              # emergency value tested by Liu et al. 2026
LANE, CAR_W, WALK = 3.5, 1.8, 1.2                      # m, m, m/s (walking speed Utriainen 2020)


def stop_sample(v_kmh, model, n=4000, seed=0):
    """sorted stopping distances (m): lognormal reaction time, normal deceleration (as in reliability studies of sight distance)"""
    tm, ts, am, asd = BRAKING[model]; rng = np.random.default_rng(seed); v = v_kmh / 3.6
    if ts:
        s2 = math.log(1 + (ts / tm) ** 2); t = rng.lognormal(math.log(tm) - s2 / 2, math.sqrt(s2), n)
    else: t = np.full(n, tm)
    a = np.clip(rng.normal(am, asd, n), 1.5, None) if asd else np.full(n, am)
    return np.sort(v * t + v * v / (2 * a))


def who_brakes(run_dir, speeds=(70, 100, 120)):
    """probability that the car can stop before the person, if it reacts as soon as the road shows the person (perfect sensor)"""
    rows = per_site(run_dir); out = {}
    p = lambda need, d: float(np.searchsorted(need, max(d, 0), side='right')) / len(need)
    for name, grp in (('crash', [r for r in rows if r['crash']]), ('network', [r for r in rows if not r['crash']])):
        out[name] = {}
        for m in BRAKING:
            need = {v: stop_sample(v, m) for v in set(speeds) | {r['speed'] for r in grp}}
            out[name][m] = {str(v): dict(median_need_m=round(float(np.median(need[v])), 1), **_share(grp, lambda r, d, v=v: p(need[v], d))) for v in speeds}
            out[name][m]['legal_limit'] = _share(grp, lambda r, d: p(need[r['speed']], d))
    json.dump(out, open(os.path.join(run_dir, 'who_brakes.json'), 'w'), indent=1)
    return out
