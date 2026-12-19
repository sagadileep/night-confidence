"""Second, independent line-of-sight method, run on real crash sites from crashes1, plus a pessimistic bound for trees over roads.

Method A (used in all results): points every 0.5 m along the sight line, obstacle height of the nearest 1 m cell.
Method B (this check): exact walk through every 1 m cell the sight line crosses (cell-boundary crossings, no sampling step);
  in each cell the LOWEST point of the line inside that cell is compared with the obstacle. Nothing can slip between samples.
Bound C: method A, but the laser surface over the road is NOT replaced by the ground (every tree canopy above the road blocks).
  This is the worst case for the airborne-data weakness that Gouda et al. 2021 point out.
Same data, same eye/target heights, tolerance and skipped ends for all three, so differences come from the method only.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import los_real as L
import region as RG
import crashes as C


def exact_visible(ter, obst, A, B):
    """method B for eye points A (K,3) and one target B (3,)"""
    out = np.ones(len(A), bool)
    H, W = obst.shape
    for k in range(len(A)):
        a = A[k]; d = B - a; dist = float(np.linalg.norm(d))
        if dist < 2 * L.END_SKIP: continue
        # cell edges lie half a cell from the cell centres (x0 + i, y0 - j)
        cx0 = (a[0] - ter.x0) / ter.res + 0.5; cx1 = (B[0] - ter.x0) / ter.res + 0.5
        cy0 = (ter.y0 - a[1]) / ter.res + 0.5; cy1 = (ter.y0 - B[1]) / ter.res + 0.5
        ts = [0.0, 1.0]
        for p0, p1 in ((cx0, cx1), (cy0, cy1)):
            if abs(p1 - p0) > 1e-12:
                lo, hi = sorted((p0, p1))
                edges = np.arange(np.ceil(lo), np.floor(hi) + 1)
                ts.append((edges - p0) / (p1 - p0))
        t = np.unique(np.clip(np.concatenate([np.atleast_1d(x) for x in ts]), 0, 1))
        t0, t1 = t[:-1], t[1:]; keep = t1 - t0 > 1e-9; t0, t1 = t0[keep], t1[keep]
        tm = (t0 + t1) / 2
        col = np.clip(np.floor(cx0 + (cx1 - cx0) * tm).astype(int), 0, W - 1)
        row = np.clip(np.floor(cy0 + (cy1 - cy0) * tm).astype(int), 0, H - 1)
        # only the part of the line that is more than END_SKIP from both ends
        s0, s1 = L.END_SKIP / dist, 1 - L.END_SKIP / dist
        a0 = np.maximum(t0, s0); a1 = np.minimum(t1, s1); use = a1 > a0
        zmin = np.minimum(a[2] + d[2] * a0, a[2] + d[2] * a1)           # the line is straight: lowest point at an end
        if (use & (obst[row, col] > zmin + L.TOL)).any(): out[k] = False
    return out


class Checked(L.Terrain):
    """Terrain whose visible() is method A (as always) and which also logs method B and bound C for the same calls."""
    def __init__(self, *a, surface=None, **kw):
        super().__init__(*a, **kw)
        self.obst_nocorr = np.nan_to_num(np.maximum(surface, np.nan_to_num(self.ground, nan=0)).astype(np.float32), nan=-1e4)
        self.log = []

    def visible(self, A, B):
        va = super().visible(A, B)
        vb = exact_visible(self, self.obst, A, B)
        keep = self.obst; self.obst = self.obst_nocorr
        vc = super().visible(A, B); self.obst = keep
        self.log.append((va, vb, vc))
        return va


def terrain_checked(osm, c, cache):
    def fn(e0, n0, size, route):
        C.prefetch(e0, n0, size, cache)
        ground = RG.mosaic('dgm1', e0, n0, size, cache); surface = RG.mosaic('dom1', e0, n0, size, cache)
        ids = osm.ways_near(c['x'], c['y'], 2500)
        ter = Checked(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, ground, surface,
                      RG.corridor_mask([(osm.roads[i][0], {}) for i in ids], e0, n0, size), surface=surface)
        fn.ter = ter
        return ter, dict(covered=round(float(np.isfinite(ground).mean()), 3))
    return fn


def first_sight(k, sight, half=40.0):
    vis = (sight == 1) & (np.abs(k['bearing']) <= half)
    return float(k['dist'][vis].max()) if vis.any() else -1.0


def check_site(osm, c, cache, terrain_fn=None):
    """per case at one site: first-sight distance with A, B, C and frame agreement A vs B."""
    fn = terrain_fn or terrain_checked(osm, c, cache)
    ordered = []
    cr, ct, info = C.site_cases(osm, c, cache, fn, ordered=ordered)
    if info.get('status') != 'ok': return []
    ter = fn.ter; rows = []
    assert len(ter.log) == 2 * len(ordered), (len(ter.log), len(ordered))
    for idx, (k, m) in enumerate(ordered):
        (ha, hb, hc), (pa, pb, pc) = ter.log[2 * idx], ter.log[2 * idx + 1]       # head, then hip, as pedestrian_case calls them
        A, B, Cc = (ha | pa).astype(int), (hb | pb).astype(int), (hc | pc).astype(int)
        assert (A == k['sight']).all()
        rows.append(dict(cid=c['cid'], kind=m['kind'], frames=int(len(A)), frames_agree=int((A == B).sum()),
                         first_a=first_sight(k, A), first_b=first_sight(k, B), first_c=first_sight(k, Cc)))
    return rows


def summarize(rows, speeds=(70, 100, 120)):
    sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
    import analyze_run as AR
    fa = np.array([r['first_a'] for r in rows]); fb = np.array([r['first_b'] for r in rows]); fc = np.array([r['first_c'] for r in rows])
    both = (fa > 0) & (fb > 0)
    out = dict(cases=len(rows), sites=len({r['cid'] for r in rows}),
               frames_agree_pct=round(100 * sum(r['frames_agree'] for r in rows) / max(1, sum(r['frames'] for r in rows)), 2),
               first_sight_mean_abs_diff_pct=round(float(np.mean(np.abs(fa[both] - fb[both]) / fa[both]) * 100), 2) if both.any() else None,
               first_sight_median_abs_diff_m=round(float(np.median(np.abs(fa[both] - fb[both]))), 2) if both.any() else None,
               never_seen_disagree=int(((fa > 0) != (fb > 0)).sum()))
    rng = np.random.default_rng(0); sites = sorted({r['cid'] for r in rows}); sidx = np.array([sites.index(r['cid']) for r in rows])
    for v in speeds:
        R = AR.need_m(v); res = {}
        for name, f in (('method_A', fa), ('method_B_exact', fb), ('bound_C_trees_over_road', fc)):
            ok = (f >= R).astype(float)
            bs = [ok[np.concatenate([np.nonzero(sidx == p)[0] for p in rng.integers(0, len(sites), len(sites))])].mean() for _ in range(500)]
            res[name] = dict(pct=round(100 * ok.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1))
        res['A_vs_B_cases_that_differ'] = int(((fa >= R) != (fb >= R)).sum())
        out[str(v)] = res
    return out


def process(osm, sites, run_dir, cache, chunk=20, on_chunk=None, terrain_fn_for=None):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, 'rows.json')
    data = json.load(open(path)) if os.path.exists(path) else dict(done=[], rows=[])
    todo = [c for c in sites if c['cid'] not in set(data['done'])]
    print(f"{len(sites) - len(todo)} of {len(sites)} sites done; {len(todo)} to do", flush=True)
    t0 = time.time()
    for a in range(0, len(todo), chunk):
        for c in todo[a:a + chunk]:
            try: data['rows'] += check_site(osm, c, cache, terrain_fn_for(c) if terrain_fn_for else None)
            except Exception as e: data.setdefault('errors', []).append(dict(cid=c['cid'], error=str(e)[:200]))
            data['done'].append(c['cid'])
        json.dump(data, open(path, 'w'))
        n = a + len(todo[a:a + chunk]); rate = (time.time() - t0) / n
        print(f"{time.strftime('%H:%M')}  {len(data['done'])}/{len(sites)} sites, {rate:.0f} s per site, about {rate * (len(todo) - n) / 60:.0f} min left", flush=True)
        C._prune_cache(cache)
        if on_chunk: on_chunk(f"{len(data['done'])} sites")
    if len(data.get('errors', [])) > 0.1 * max(1, len(sites)):
        raise RuntimeError(f"STOP: {len(data['errors'])} sites failed, e.g. {data['errors'][:3]}. Tell Claude.")
    return data


def report(s):
    print(f"\n{s['sites']} crash sites, {s['cases']} pedestrian cases")
    print(f"Method A vs exact method B: {s['frames_agree_pct']}% of all frames agree; first-sight distance differs by "
          f"{s['first_sight_mean_abs_diff_pct']}% on average (median {s['first_sight_median_abs_diff_m']} m)")
    for v in ('70', '100', '120'):
        r = s[v]
        print(f"  {v} km/h in time: A {r['method_A']['pct']}%  B {r['method_B_exact']['pct']}%  "
              f"(cases that flip: {r['A_vs_B_cases_that_differ']});  trees over road block (worst case): {r['bound_C_trees_over_road']['pct']}%")
