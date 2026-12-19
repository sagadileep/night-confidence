"""Trees over the road, measured: the NRW laser POINT CLOUD (3D-Messdaten, all returns) sees under the canopy.

The 1 m surface model (DOM1) only keeps the top of everything, so a driver's view under a tree crown cannot be told apart from a
wall of leaves. The point cloud has every return of each laser pulse, including those that pass the crown and hit bushes, trunks
or the ground below. Per 1 m cell we build an obstacle height for method D:

  - low structure: the highest point 0.2-3.0 m above the ground (bushes, hedges, trunks, signs, guard rails, walls) blocks;
  - canopy only (points above 3 m, but NO ground and NO low return in the cell): we cannot see below it -> treated as blocking,
    at canopy height (pessimistic, as in bound C);
  - canopy with ground returns and nothing low: open below the crown (a driver sees under it);
  - the carriageway itself (OSM road +-3.5 m) is ground, because cars and trucks present during the flight are not there at night;
  - cells with no points: the surface model (DOM1), as in method A outside the road.

Everything else (eye 1.1 m, target 1.6/1.0 m, tolerance, skipped ends, sampling) is method A, so A / C / D differ only in what
counts as an obstacle. The laser flights in NRW are mostly flown without leaves (winter / early spring), which is also when most
night crashes happen (long nights); in summer the low vegetation is denser, so D is a winter estimate.
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import los_real as L
import region as RG
import crashes as C

BASE = 'https://www.opengeodata.nrw.de/produkte/geobasis/hm'
CANDIDATES = [f'{BASE}/3dm_l_las/3dm_l_las/', f'{BASE}/3dm_l_laz/3dm_l_laz/', f'{BASE}/3dm_las/3dm_las/', f'{BASE}/3dm/3dm_l_las/',
              f'{BASE}/3dm_l_las/', f'{BASE}/3dm/']
LOW, HIGH, CARRIAGEWAY = 0.2, 3.0, 3.5


def _list(url):
    try: return RG.http(url, tries=2).decode('utf-8', 'replace')
    except Exception: return ''


def index_3dm():
    """{(east_km, north_km): url} of the point-cloud tiles; searches the height-model folder if the usual names fail."""
    tried = []
    def scan(folder):
        for page in ('index.json', ''):
            tried.append(folder + page); txt = _list(folder + page)
            names = set(re.findall(r'[\w\-]+\.la[sz]', txt)); idx = {}
            for n in names:
                m = RG.TILE_RE.search(n)
                if m: idx[(int(m.group(1)), int(m.group(2)))] = folder + n
            if idx:
                print(f'3dm: {len(idx)} point-cloud tiles at {folder} (e.g. {sorted(names)[0]})', flush=True); return idx
        return None
    for f in CANDIDATES:
        idx = scan(f)
        if idx: return idx
    for page in (f'{BASE}/index.json', f'{BASE}/'):                 # find any folder named like 3dm...
        for sub in sorted(set(re.findall(r'(3dm[\w\-]*)', _list(page)))):
            for f in (f'{BASE}/{sub}/{sub}/', f'{BASE}/{sub}/'):
                idx = scan(f)
                if idx: return idx
    raise RuntimeError('STOP: could not list the NRW point-cloud (3D-Messdaten) tiles. Tried: ' + ', '.join(tried[:12]) +
                       '. Open https://www.opengeodata.nrw.de/produkte/geobasis/hm/ in a browser and tell Claude the folder name.')


_IDX = {}
def tiles(e0, n0, size, cache, threads=4):
    if 'i' not in _IDX: _IDX['i'] = index_3dm()
    os.makedirs(cache, exist_ok=True); urls = []
    for ek in range(e0, e0 + size):
        for nk in range(n0, n0 + size):
            u = _IDX['i'].get((ek, nk))
            if u: urls.append(u)
    def get(u):
        f = os.path.join(cache, u.split('/')[-1])
        if not os.path.exists(f): C._download(u, f)
        return f
    with ThreadPoolExecutor(threads) as ex: return list(ex.map(get, urls))


def obstacle_grid(files, e0, n0, size, ground, dom, carriageway):
    """method D obstacle heights on the 1 m grid of the window (row 0 = north), plus cell statistics."""
    import laspy
    W = size * 1000; xmin, ymax = e0 * 1000.0, (n0 + size) * 1000.0
    g = np.nan_to_num(ground, nan=float(np.nanmedian(ground)))
    low = np.full(W * W, -np.inf, np.float32); high = np.full(W * W, -np.inf, np.float32)
    nground = np.zeros(W * W, np.int32); nlow = np.zeros(W * W, np.int32); nany = np.zeros(W * W, np.int32)
    for f in files:
        with laspy.open(f) as rd:
            for pts in rd.chunk_iterator(5_000_000):
                x = np.asarray(pts.x); y = np.asarray(pts.y); z = np.asarray(pts.z, np.float32)
                c = np.floor(x - xmin).astype(np.int64); r = np.floor(ymax - y).astype(np.int64)
                ok = (c >= 0) & (c < W) & (r >= 0) & (r < W)
                c, r, z = c[ok], r[ok], z[ok]
                cls = np.asarray(pts.classification)[ok] if 'classification' in pts.point_format.dimension_names else None
                if cls is not None:                                        # drop noise returns (birds, multipath)
                    keep = (cls != 7) & (cls != 18); c, r, z, cls = c[keep], r[keep], z[keep], cls[keep]
                k = r * W + c; h = z - g[r, c]
                np.add.at(nany, k, 1)
                isg = (h <= LOW) | ((cls == 2) if cls is not None else False)
                np.add.at(nground, k[isg], 1)
                lo = (~isg) & (h <= HIGH)
                np.add.at(nlow, k[lo], 1); np.maximum.at(low, k[lo], z[lo])
                hi = h > HIGH
                np.maximum.at(high, k[hi], z[hi])
    low, high = low.reshape(W, W), high.reshape(W, W)
    nground, nlow, nany = nground.reshape(W, W), nlow.reshape(W, W), nany.reshape(W, W)
    obst = g.copy()                                                        # default: open ground
    obst = np.where(nlow > 0, np.maximum(low, g), obst)                    # low structure blocks
    closed = (nlow == 0) & (nground == 0) & np.isfinite(high)              # canopy with nothing seen below: assume blocked
    obst = np.where(closed, high, obst)
    obst = np.where(nany == 0, np.nan_to_num(np.maximum(dom, g), nan=-1e4), obst)   # no points: surface model
    obst = np.where(carriageway, g, obst)                                  # vehicles on the road during the flight
    stats = dict(cells_with_points=round(float((nany > 0).mean()), 3), cells_low_structure=round(float((nlow > 0).mean()), 3),
                 cells_canopy_closed=round(float(closed.mean()), 3),
                 cells_canopy_open_below=round(float(((nlow == 0) & (nground > 0) & np.isfinite(high)).mean()), 3))
    return obst.astype(np.float32), stats


class Three(L.Terrain):
    """visible() = method A; also logs bound C (canopy blocks) and method D (point cloud) for the same sight lines."""
    def __init__(self, *a, surface=None, obst_d=None, **kw):
        super().__init__(*a, **kw)
        self.obst_c = np.nan_to_num(np.maximum(surface, self.ground).astype(np.float32), nan=-1e4)
        self.obst_d = obst_d; self.log = []

    def visible(self, A, B):
        va = super().visible(A, B); keep = self.obst
        self.obst = self.obst_c; vc = super().visible(A, B)
        self.obst = self.obst_d; vd = super().visible(A, B)
        self.obst = keep; self.log.append((va, vc, vd))
        return va


def terrain_three(osm, c, cache, pc_cache, info):
    def fn(e0, n0, size, route):
        C.prefetch(e0, n0, size, cache)
        ground = RG.mosaic('dgm1', e0, n0, size, cache); surface = RG.mosaic('dom1', e0, n0, size, cache)
        ways = [(osm.roads[i][0], {}) for i in osm.ways_near(c['x'], c['y'], 2500)]
        files = tiles(e0, n0, size, pc_cache)
        if len(files) < size * size: raise RuntimeError(f'point cloud: {len(files)} of {size * size} tiles found')
        obst_d, st = obstacle_grid(files, e0, n0, size, ground, surface, RG.corridor_mask(ways, e0, n0, size, half=CARRIAGEWAY))
        info.update(st)
        ter = Three(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, ground, surface, RG.corridor_mask(ways, e0, n0, size),
                    surface=surface, obst_d=obst_d)
        fn.ter = ter
        return ter, {}
    return fn


def first_sight(k, sight, half=40.0):
    vis = (sight == 1) & (np.abs(k['bearing']) <= half)
    return float(k['dist'][vis].max()) if vis.any() else -1.0


def check_site(osm, c, cache, pc_cache, terrain_fn=None):
    info = {}
    fn = terrain_fn or terrain_three(osm, c, cache, pc_cache, info)
    ordered = []
    _, _, st = C.site_cases(osm, c, cache, fn, ordered=ordered)
    if st.get('status') != 'ok': return [], info
    ter = fn.ter; rows = []
    assert len(ter.log) == 2 * len(ordered)
    for i, (k, m) in enumerate(ordered):
        (ha, hc, hd), (pa, pc_, pd) = ter.log[2 * i], ter.log[2 * i + 1]
        rows.append(dict(cid=c['cid'], kind=m['kind'], direction=m['direction'], side=m['side'],
                         first_a=first_sight(k, (ha | pa).astype(int)), first_c=first_sight(k, (hc | pc_).astype(int)),
                         first_d=first_sight(k, (hd | pd).astype(int))))
    return rows, info


def summarize(rows, speeds=(70, 100, 120)):
    sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
    import analyze_run as AR
    rows = [r for r in rows if r['kind'] == 'crash']
    sites = sorted({r['cid'] for r in rows}); sidx = np.array([sites.index(r['cid']) for r in rows])
    rng = np.random.default_rng(0); out = dict(sites=len(sites), cases=len(rows))
    for v in speeds:
        R = AR.need_m(v); res = {}
        for name in ('first_a', 'first_c', 'first_d'):
            ok = np.array([r[name] >= R for r in rows], float)
            bs = [ok[np.concatenate([np.nonzero(sidx == p)[0] for p in rng.integers(0, len(sites), len(sites))])].mean() for _ in range(1000)]
            res[{'first_a': 'A_canopy_open', 'first_c': 'C_canopy_blocks', 'first_d': 'D_point_cloud'}[name]] = dict(
                pct=round(100 * ok.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1))
        out[str(v)] = res
    return out


def process(osm, sites, run_dir, cache, pc_cache, on_site=None, terrain_fn_for=None):
    os.makedirs(run_dir, exist_ok=True); path = os.path.join(run_dir, 'rows.json')
    data = json.load(open(path)) if os.path.exists(path) else dict(done=[], rows=[], cells={})
    todo = [c for c in sites if c['cid'] not in set(data['done'])]
    print(f"{len(sites) - len(todo)} of {len(sites)} sites done; {len(todo)} to do", flush=True)
    t0 = time.time()
    for n, c in enumerate(todo, 1):
        try:
            rows, info = check_site(osm, c, cache, pc_cache, terrain_fn_for(c) if terrain_fn_for else None)
            data['rows'] += rows; data['cells'][c['cid']] = info
        except Exception as e:
            data.setdefault('errors', []).append(dict(cid=c['cid'], error=str(e)[:300])); print('  error:', str(e)[:300], flush=True)
        data['done'].append(c['cid']); json.dump(data, open(path, 'w'))
        rate = (time.time() - t0) / n
        print(f"{time.strftime('%H:%M')}  {len(data['done'])}/{len(sites)} sites, {rate / 60:.1f} min per site, "
              f"about {rate * (len(todo) - n) / 60:.0f} min left", flush=True)
        for f in os.listdir(pc_cache) if pc_cache and os.path.isdir(pc_cache) else []:   # point-cloud tiles are big: keep few
            p = os.path.join(pc_cache, f)
            if time.time() - os.path.getatime(p) > 1800: os.remove(p)
        C._prune_cache(cache)
        if on_site and (n % 5 == 0 or n == len(todo)): on_site(f"{len(data['done'])} sites")
    if len(data.get('errors', [])) > 0.2 * max(1, len(sites)):
        raise RuntimeError(f"STOP: {len(data['errors'])} sites failed, e.g. {data['errors'][:2]}. Tell Claude.")
    return data


def report(s):
    print(f"\n{s['sites']} crash sites, {s['cases']} cases. Share that a perfect sensor could warn in time:")
    for v in ('70', '100', '120'):
        r = s[v]
        print(f"  {v} km/h:  A (see under every canopy) {r['A_canopy_open']['pct']}%   D (point cloud) {r['D_point_cloud']['pct']}% "
              f"[{r['D_point_cloud']['lo']}-{r['D_point_cloud']['hi']}]   C (every canopy blocks) {r['C_canopy_blocks']['pct']}%")
