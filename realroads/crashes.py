"""Real night pedestrian crash sites: the same line-of-sight test as realroads4, at the spots where it actually happened.

Question: our earlier result places pedestrians evenly along rural roads. Does the flat vs hilly gap hold at the places where
pedestrians are really hit at night? And are crash spots more hidden than other spots on the same road?

Data (downloaded in Colab, not stored in the repo):
  Unfallatlas (Statistische Ämter des Bundes und der Länder, Datenlizenz Deutschland Namensnennung 2.0): injury crashes with
    coordinates (EPSG:25832), light condition and a pedestrian flag. NRW is included from 2019.
  OpenStreetMap extract for NRW (Geofabrik, ODbL): main roads and settlement land (same rules as realroads4).
  DGM1 / DOM1 1 m height models (Geobasis NRW), as before.

Selection (each step counted in funnel.json): NRW (ULAND 05), pedestrian involved (IstFuss 1), darkness (ULICHTVERH 2),
within 20 m of an OSM primary/secondary/tertiary road, outside towns (not in OSM residential/commercial/industrial/retail
land + 25 m). Per crash, the car approaches from each direction of the road; a direction counts only if its whole 450 m approach
is outside towns too (as in realroads4). The coordinate gives no side and no direction, so the person is placed at both road
edges, for both directions.

Controls: on the same road and direction, spots 150 m before and after the crash (same rules), so crash spots can be compared
with other spots on the very same road.
"""
import csv, io, json, math, os, re, subprocess, sys, time, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import los_real as L
import region as RG
import states as ST

STATE = ST.get('NW')          # which German state is analysed; change with set_state('SN') etc.


def set_state(code):
    global STATE
    STATE = ST.get(code)
    if not ST.ready(STATE):
        raise RuntimeError(f"STOP: the height-data download addresses for {STATE['name']} are not filled in yet (states.py).")
    return STATE

APPROACH = RG.APPROACH
ATLAS_PAGES = ['https://www.opengeodata.nrw.de/produkte/transport_verkehr/unfallatlas/index.json',
               'https://www.opengeodata.nrw.de/produkte/transport_verkehr/unfallatlas/',
               'https://unfallatlas.statistikportal.de/_opendata2022.html']
GEOFABRIK = 'https://download.geofabrik.de/europe/germany/nordrhein-westfalen-latest.osm.pbf'
SNAP_M, TOWN_MARGIN, CONTROL_OFFSETS = 20.0, 25.0, (-150.0, 150.0)


# ---------------------------------------------------------------- crash data
def find_atlas_zips(years):
    """{year: url} of the yearly Unfallatlas zip files, preferring the CSV / LinRef / EPSG:25832 version."""
    pat = re.compile(r'''[^"'\s<>()]*Unfallorte_?(\d{4})[^"'\s<>()]*\.zip''', re.I)
    tried, found = [], {}
    for page in ATLAS_PAGES:
        tried.append(page)
        try: txt = RG.http(page, tries=2).decode('utf-8', 'replace')
        except Exception: continue
        for m in pat.finditer(txt):
            name, y = m.group(0), int(m.group(1))
            if y not in years: continue
            url = urllib.parse.urljoin(page, name)
            score = ('csv' in name.lower()) * 4 + ('linref' in name.lower() or '25832' in name) * 2 - ('shape' in name.lower() or 'shp' in name.lower()) * 5
            if y not in found or score > found[y][0]: found[y] = (score, url)
        if found: break
    if not found:
        raise RuntimeError('STOP: could not find the Unfallatlas files. Tried: ' + ', '.join(tried) +
                           '. Download the yearly CSV zips from https://unfallatlas.statistikportal.de (Open Data) and upload them '
                           'to /content/unfallatlas/ in Colab, then run again.')
    return {y: u for y, (s, u) in sorted(found.items())}


def _rows_from_zip(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(('.csv', '.txt'))]
        names.sort(key=lambda n: ('linref' not in n.lower(), len(n)))
        if not names: raise RuntimeError(f'STOP: no CSV inside {path}: {z.namelist()[:10]}')
        raw = z.read(names[0])
    for enc in ('utf-8-sig', 'cp1252'):
        try: txt = raw.decode(enc); break
        except UnicodeDecodeError: continue
    delim = ';' if txt[:2000].count(';') > txt[:2000].count(',') else ','
    rd = csv.DictReader(io.StringIO(txt), delimiter=delim)
    for r in rd: yield {k.strip().upper(): (v or '').strip() for k, v in r.items() if k}


_TR = {}
def _to_state(x, y):
    """Unfallatlas coordinates (EPSG:25832) -> the state's own coordinate system"""
    from pyproj import Transformer
    k = STATE['epsg']
    if k not in _TR: _TR[k] = Transformer.from_crs('EPSG:25832', f'EPSG:{k}', always_xy=True)
    return _TR[k].transform(x, y)


def _num(s):
    try: return float(str(s).replace(',', '.'))
    except ValueError: return None


def load_crashes(paths, years):
    """night pedestrian crashes in NRW -> list of dicts, plus counts per step."""
    out, funnel = [], dict(all_rows=0, nrw=0, nrw_pedestrian=0, nrw_pedestrian_dark=0, bad_coordinates=0)
    for p in paths:
        for i, r in enumerate(_rows_from_zip(p)):
            funnel['all_rows'] += 1
            if r.get('ULAND', '').lstrip('0') != STATE['uland']: continue
            funnel['nrw'] += 1
            if r.get('ISTFUSS', '0') != '1': continue
            funnel['nrw_pedestrian'] += 1
            light = r.get('ULICHTVERH', r.get('LICHT', ''))
            if light != '2': continue
            x, y = _num(r.get('LINREFX')), _num(r.get('LINREFY'))
            yr = int(_num(r.get('UJAHR')) or 0)
            if yr not in years: continue
            funnel['nrw_pedestrian_dark'] += 1
            if not x or not y or not (1.5e5 < x < 9.5e5 and 5.2e6 < y < 6.2e6): funnel['bad_coordinates'] += 1; continue
            if STATE['epsg'] != 25832: x, y = _to_state(x, y)
            out.append(dict(cid=f'{yr}_{os.path.basename(p)[:20]}_{i}', year=yr, x=x, y=y, severity=r.get('UKATEGORIE'),
                            kind=r.get('UART'), type=r.get('UTYP1'), hour=r.get('USTUNDE'), month=r.get('UMONAT')))
    seen, uniq = set(), []                       # the same crash can appear twice if two files overlap
    for c in out:
        k = (c['year'], round(c['x']), round(c['y']), c['hour'], c['month'])
        if k not in seen: seen.add(k); uniq.append(c)
    funnel['duplicates_removed'] = len(out) - len(uniq)
    for k, c in enumerate(sorted(uniq, key=lambda c: (c['year'], c['x'], c['y']))): c['cid'] = f"{c['year']}_{k:05d}"
    return uniq, funnel


# ---------------------------------------------------------------- OpenStreetMap
def _download(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 1e6: return path
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'night-confidence research'})
            with urllib.request.urlopen(req, timeout=300) as r, open(path + '.part', 'wb') as f:
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b)
            os.replace(path + '.part', path); return path
        except Exception as e:
            if k == 5: raise
            print(f'  retry {k + 1} for {url}: {e}', flush=True); time.sleep(min(10 * 2 ** k, 120))


def _geojsonseq(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip().lstrip('\x1e')
            if line: yield json.loads(line)


def prepare_osm(work):
    """NRW extract -> main road lines and settlement polygons, both in EPSG:25832 (osmium-tool must be installed)."""
    os.makedirs(work, exist_ok=True)
    pbf = _download(STATE['osm_url'], os.path.join(work, f"{STATE['code'].lower()}.osm.pbf"))
    run = lambda *a: subprocess.run(['osmium', *a, '--overwrite'], check=True, capture_output=True)
    run('tags-filter', pbf, 'w/highway=primary,secondary,tertiary', '-o', f'{work}/roads.pbf')
    run('export', f'{work}/roads.pbf', '-f', 'geojsonseq', '--geometry-types=linestring', '-o', f'{work}/roads.seq')
    run('tags-filter', pbf, 'nwr/landuse=residential,commercial,industrial,retail', '-o', f'{work}/land.pbf')
    run('export', f'{work}/land.pbf', '-f', 'geojsonseq', '--geometry-types=polygon', '-o', f'{work}/land.seq')
    return load_osm(f'{work}/roads.seq', f'{work}/land.seq')


class OSM:
    def __init__(self, roads, land):
        """roads: list of (xy (N,2) metres, highway[, maxspeed tag]); land: list of shapely polygons (metres)."""
        import shapely
        from shapely.geometry import LineString
        roads = [(r[0], r[1], r[2] if len(r) > 2 else None) for r in roads if len(r[0]) >= 2]
        self.roads = [(xy, h) for xy, h, _ in roads]
        self.maxspeed = [ms for _, _, ms in roads]
        self.lines = [LineString(xy) for xy, _ in self.roads]
        self.road_tree = shapely.STRtree(self.lines)
        self.land = land; self.land_tree = shapely.STRtree(land) if land else None

    def builtup(self, P):
        import shapely
        m = np.zeros(len(P), bool)
        if self.land_tree is None or not len(P): return m
        hit = self.land_tree.query(shapely.points(P), predicate='dwithin', distance=TOWN_MARGIN)
        m[np.unique(hit[0])] = True
        return m

    def near_road(self, P, dist=SNAP_M):
        import shapely
        m = np.zeros(len(P), bool)
        hit = self.road_tree.query(shapely.points(P), predicate='dwithin', distance=dist)
        m[np.unique(hit[0])] = True
        return m

    def dist_town(self, x, y):
        """metres to the nearest settlement area (0 inside)"""
        from shapely.geometry import Point
        if self.land_tree is None: return 1e9
        _, d = self.land_tree.query_nearest(Point(x, y), return_distance=True)
        return float(d[0]) if len(d) else 1e9

    def nearest_way(self, x, y):
        from shapely.geometry import Point
        ids = self.ways_near(x, y, 50)
        return min(ids, key=lambda i: self.lines[i].distance(Point(x, y))) if ids else None

    def ways_near(self, x, y, radius):
        from shapely.geometry import box
        return [int(i) for i in self.road_tree.query(box(x - radius, y - radius, x + radius, y + radius))]


def load_osm(roads_seq, land_seq):
    from pyproj import Transformer
    from shapely.geometry import shape
    T = Transformer.from_crs('EPSG:4326', f"EPSG:{STATE['epsg']}", always_xy=True)
    roads = []
    for f in _geojsonseq(roads_seq):
        c = np.array(f['geometry']['coordinates'], float)
        x, y = T.transform(c[:, 0], c[:, 1]); pr = f.get('properties') or {}
        roads.append((np.column_stack([x, y]), pr.get('highway'), pr.get('maxspeed')))
    import shapely
    geoms = []
    for f in _geojsonseq(land_seq):
        try: geoms.append(shape(f['geometry']))
        except Exception: continue
    land = []
    if geoms:                                                     # one vectorised reprojection for all polygons
        arr = shapely.transform(np.array(geoms, dtype=object), lambda c: np.column_stack(T.transform(c[:, 0], c[:, 1])))
        land = [g if g.is_valid else g.buffer(0) for g in arr if not g.is_empty]
    print(f'  OSM: {len(roads)} main-road ways, {len(land)} settlement areas', flush=True)
    return OSM(roads, land)


# ---------------------------------------------------------------- the road through a crash
def route_through(osm, x, y, max_each=1200.0, max_turn=45.0):
    """polyline following the road through (x, y) in both directions, and the crash position along it (m). None if no road."""
    from shapely.geometry import Point
    ids = osm.ways_near(x, y, max_each + 600)
    if not ids: return None
    pt = Point(x, y)
    near = min(ids, key=lambda i: osm.lines[i].distance(pt))
    if osm.lines[near].distance(pt) > SNAP_M: return None
    key = lambda p: (round(float(p[0]), 1), round(float(p[1]), 1))
    at = {}
    for i in ids:
        xy = osm.roads[i][0]
        for end in (0, -1): at.setdefault(key(xy[end]), []).append(i)
    ang = lambda p, q: math.atan2(q[1] - p[1], q[0] - p[0])
    used = {near}

    def grow(pts, length):
        while length < max_each:
            h = ang(pts[-2], pts[-1]); best = None
            for j in at.get(key(pts[-1]), []):
                if j in used: continue
                xj = osm.roads[j][0]
                if key(xj[0]) != key(pts[-1]): xj = xj[::-1]
                if key(xj[0]) != key(pts[-1]): continue
                turn = abs((math.degrees(ang(xj[0], xj[1]) - h) + 180) % 360 - 180)
                if turn <= max_turn and (best is None or turn < best[0]): best = (turn, j, xj)
            if best is None: break
            _, j, xj = best; used.add(j); pts = np.vstack([pts, xj[1:]]); length += float(np.hypot(*np.diff(xj, axis=0).T).sum())
        return pts

    xy = np.asarray(osm.roads[near][0], float)
    s0 = osm.lines[near].project(pt)
    L0 = osm.lines[near].length
    fwd = grow(xy, L0 - s0)
    back = grow(xy[::-1], s0)
    route = np.vstack([back[::-1], fwd[len(xy):]]) if len(fwd) > len(xy) else back[::-1]
    from shapely.geometry import LineString
    line = LineString(route)
    return route, float(line.project(pt))


def _window(points, margin=15.0):
    lo = points.min(0) - margin; hi = points.max(0) + margin
    e0, n0 = int(lo[0] // 1000), int(lo[1] // 1000)
    size = max(int(hi[0] // 1000) - e0, int(hi[1] // 1000) - n0) + 1
    return e0, n0, size


_TILE_IDX = {}
def tile_index(product):
    if product not in _TILE_IDX: _TILE_IDX[product] = RG.tile_index(product)
    return _TILE_IDX[product]


def prefetch(e0, n0, size, cache, threads=8):
    """download the needed tiles in parallel (the mosaic then reads them from the cache)."""
    os.makedirs(cache, exist_ok=True); jobs = []
    for product in ('dgm1', 'dom1'):
        idx = tile_index(product)
        for ek in range(e0, e0 + size):
            for nk in range(n0, n0 + size):
                url = idx.get((ek, nk))
                if url and not os.path.exists(os.path.join(cache, url.split('/')[-1])): jobs.append(url)
    def get(url):
        f = os.path.join(cache, url.split('/')[-1]); data = RG.http(url)
        open(f + '.part', 'wb').write(data); os.replace(f + '.part', f)
    with ThreadPoolExecutor(threads) as ex: list(ex.map(get, jobs))
    return len(jobs)


def parse_maxspeed(tag):
    """OSM maxspeed -> (km/h, imputed). German rural default is 100 km/h; 'none' (no limit) counted as 130."""
    if tag is None or str(tag).strip() == '': return 100, True
    t = str(tag).strip().lower().split(';')[0]
    if t in ('de:rural', 'de:rural:100'): return 100, False
    if t in ('de:urban', 'de:zone30', 'de:zone:30'): return (50 if 'urban' in t else 30), False
    if t in ('none', 'de:motorway', 'signals', 'variable'): return 130, True
    m = re.match(r'(\d+)\s*(mph)?', t)
    if m: return (round(int(m.group(1)) * 1.609) if m.group(2) else int(m.group(1))), False
    return 100, True


def site_cases(osm, c, cache, terrain_fn=None, ordered=None, town_ok=False, controls=True):
    """cases at one crash (and its controls). Returns (crash_cases, control_cases, info).
    town_ok=True: an approach that starts inside a town is kept (flagged approach_in_town) instead of dropped."""
    rt = route_through(osm, c['x'], c['y'])
    if rt is None: return [], [], dict(status='no_main_road')
    route, s_crash = rt
    P, G, _ = L.resample(route)
    n = len(P); s_crash = min(max(s_crash, 0.0), n - 1.0)
    dirs = []                                                        # (P, G, s) for the two driving directions
    for d in (0, 1):
        Pd, Gd = (P, G) if d == 0 else (P[::-1].copy(), -G[::-1].copy())
        sd = s_crash if d == 0 else (n - 1) - s_crash
        dirs.append((Pd, Gd, sd))
    in_town = {}
    def usable(Pd, s):
        if not (APPROACH <= s < len(Pd) - 5): return False
        seg = Pd[int(s - APPROACH):int(round(s)) + 1]
        t = bool(osm.builtup(seg).any()); in_town[(id(Pd), round(s, 2))] = t
        return town_ok or not t
    plan = []                                                        # (direction, kind, s)
    for d, (Pd, Gd, sd) in enumerate(dirs):
        if usable(Pd, sd): plan.append((d, 'crash', sd))
        for off in (CONTROL_OFFSETS if controls else ()):
            if usable(Pd, sd + off) and not osm.builtup(Pd[int(round(sd + off)):int(round(sd + off)) + 1]).any(): plan.append((d, 'control', sd + off))
    if not any(k == 'crash' for _, k, _ in plan):
        return [], [], dict(status='approach_in_town_or_too_short', route_m=n)
    pts = np.vstack([dirs[d][0][int(s - APPROACH):int(round(s)) + 2] for d, _, s in plan])
    e0, n0, size = _window(pts)
    if terrain_fn is not None: ter, terr_info = terrain_fn(e0, n0, size, route)
    else:
        if STATE.get('nrw'):
            prefetch(e0, n0, size, cache)
            ground = RG.mosaic('dgm1', e0, n0, size, cache); surface = RG.mosaic('dom1', e0, n0, size, cache)
        else:
            ground = ST.mosaic(STATE, 'dgm1', e0, n0, size, cache); surface = ST.mosaic(STATE, 'dom1', e0, n0, size, cache)
        ids = osm.ways_near(c['x'], c['y'], 2500)
        edges = [(osm.roads[i][0], {}) for i in ids]
        ter = L.Terrain(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, ground, surface, RG.corridor_mask(edges, e0, n0, size))
        gy, gx = np.gradient(np.nan_to_num(ground[::10, ::10], nan=float(np.nanmedian(ground))), 10.0)
        g = ground[np.isfinite(ground)]
        terr_info = dict(local_slope_pct=round(float(np.mean(np.hypot(gx, gy))) * 100, 2),
                         local_relief_m=round(float(np.percentile(g, 95) - np.percentile(g, 5)), 1) if len(g) else None,
                         covered=round(float(np.isfinite(ground).mean()), 3))
        need = ~np.isfinite(ground[::5, ::5]) | ~np.isfinite(surface[::5, ::5])
        r = ((n0 + size) * 1000 - pts[:, 1]) / 5; cc = (pts[:, 0] - e0 * 1000) / 5   # height data must cover every sight line
        if need[np.clip(r.astype(int), 0, need.shape[0] - 1), np.clip(cc.astype(int), 0, need.shape[1] - 1)].any():
            return [], [], dict(status='outside_height_data', **terr_info)
    w = osm.nearest_way(c['x'], c['y'])
    ms, imputed = parse_maxspeed(osm.maxspeed[w] if w is not None else None)
    site_info = dict(maxspeed_kmh=ms, maxspeed_imputed=imputed, highway=osm.roads[w][1] if w is not None else None,
                     dist_town_m=round(osm.dist_town(c['x'], c['y']), 1))
    terr_info = dict(terr_info, **site_info)
    crash, ctrl = [], []
    for d, kind, s in plan:
        Pd, Gd, _ = dirs[d]
        for side in (1, -1):
            k = L.pedestrian_case(ter, Pd, Gd, s, side)
            m = dict(region=('crash_' if kind == 'crash' else 'ctrl_') + c['cid'], route=0, cid=c['cid'], kind=kind, direction=d, side=side,
                     year=c['year'], severity=c['severity'], x=float(k['ped_xy'][0]), y=float(k['ped_xy'][1]),
                     approach_in_town=in_town.get((id(Pd), round(s, 2)), False), **terr_info)
            (crash if kind == 'crash' else ctrl).append((k, m))
            if ordered is not None: ordered.append((k, m))          # in the order the sight lines were computed
    return crash, ctrl, dict(status='ok', directions=len({d for d, k, _ in plan if k == 'crash'}), window_km=size, **terr_info)


def save(path, pairs):
    RG.save_cases(path, [k for k, _ in pairs], [m for _, m in pairs])


# ---------------------------------------------------------------- analysis
def analyze(run_dir, slope_split=None, draws=200, boot=2000):
    """crash spots: in-time share vs speed; vs same-road control spots (paired over crashes); flatter vs hillier."""
    import glob
    sys.path.insert(0, os.path.join(HERE, '..', 'carla_sim'))
    import analyze_run as AR
    crash, ctrl = [], []
    for f in sorted(glob.glob(os.path.join(run_dir, 'chunks', '*.npz'))):
        for c in RG.load_cases(f): (crash if c['meta']['kind'] == 'crash' else ctrl).append(c)
    if not crash: raise RuntimeError('no crash cases found')
    for c in crash + ctrl: c['job'] = c['meta']['cid']                 # error bars over crash sites
    res = dict(crash_sites=len({c['meta']['cid'] for c in crash}))
    res['crash'] = AR.analyze(crash, draws=draws, boot=boot, measured=False)
    res['controls_same_road'] = AR.analyze(ctrl, draws=max(20, draws // 2), boot=boot, measured=False) if ctrl else None
    # paired: per crash site, crash ceiling minus control ceiling (only sites that have both), bootstrap over sites
    def ceil_d(c):
        Lo = c['los']; vis = (Lo['sight'] == 1) & (np.abs(Lo['bearing']) <= AR.WIDE_HALF)
        return Lo['dist'][vis].max() if vis.any() else -1.0
    by = {}
    for c in crash + ctrl: by.setdefault(c['meta']['cid'], {'crash': [], 'control': []})[c['meta']['kind']].append(ceil_d(c))
    sites = [k for k, v in by.items() if v['crash'] and v['control']]
    paired = {}
    rng = np.random.default_rng(1)
    for v in (70, 100, 120):
        R = AR.need_m(v)
        diff = np.array([np.mean(np.array(by[k]['crash']) >= R) - np.mean(np.array(by[k]['control']) >= R) for k in sites])
        if len(diff):
            bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(boot)]
            paired[str(v)] = dict(crash_minus_control_points=round(100 * diff.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1),
                                  hi=round(100 * np.percentile(bs, 97.5), 1), sites=len(sites))
    res['paired_crash_vs_same_road'] = paired
    # flatter vs hillier crash sites, by the slope around the site (split at the median over crash sites unless given)
    slopes = {c['meta']['cid']: c['meta'].get('local_slope_pct') for c in crash}
    vals = [s for s in slopes.values() if s is not None]
    if len(vals) >= 20:
        cut = slope_split if slope_split is not None else float(np.median(vals))
        res['by_local_slope'] = dict(split_pct=cut)
        for g, f in (('flatter', lambda s: s <= cut), ('hillier', lambda s: s > cut)):
            cs = [c for c in crash if slopes[c['meta']['cid']] is not None and f(slopes[c['meta']['cid']])]
            r = AR.analyze(cs, draws=max(20, draws // 2), boot=boot, measured=False)
            res['by_local_slope'][g] = dict(sites=len({c['meta']['cid'] for c in cs}),
                                            sources={s: {v: r['sources'][s][v] for v in ('70', '100', '120')} for s in r['sources']})
        xs = np.array([slopes[k] for k in sorted(set(slopes)) if slopes[k] is not None])
        ys = np.array([np.mean([d for d in by[k]['crash']]) for k in sorted(set(slopes)) if slopes[k] is not None])
        rank = lambda a: np.argsort(np.argsort(a))
        res['by_local_slope']['spearman_slope_vs_first_sight_m'] = round(float(np.corrcoef(rank(xs), rank(ys))[0, 1]), 2)
    json.dump(res, open(os.path.join(run_dir, 'analysis.json'), 'w'), indent=1)
    print(f"\n{res['crash_sites']} real night pedestrian crash sites on rural main roads")
    AR.report(res['crash'])
    if res['controls_same_road']:
        print('\nControl spots on the same roads (150 m before / after):'); AR.report(res['controls_same_road'])
    for v, p in paired.items():
        print(f"  {v} km/h: crash spot minus same-road spots = {p['crash_minus_control_points']:+.1f} points "
              f"[{p['lo']:+.1f} to {p['hi']:+.1f}], {p['sites']} sites")
    if 'by_local_slope' in res:
        b = res['by_local_slope']
        for g in ('flatter', 'hillier'):
            c = b[g]['sources']['ceiling']['100']
            print(f"  {g} sites ({b[g]['sites']}): limit at 100 km/h {c['pct']:.0f}% [{c['lo']:.0f}-{c['hi']:.0f}]")
        print(f"  rank correlation local slope vs first-sight distance: {b['spearman_slope_vs_first_sight_m']}")
    return res


# ---------------------------------------------------------------- the run (called from crashes_colab.ipynb)
def select_sites(osm, crashes, funnel, max_sites, seed=0):
    """keep crashes on a main road and outside towns; random order (fixed seed); at most max_sites."""
    P = np.array([[c['x'], c['y']] for c in crashes]) if crashes else np.zeros((0, 2))
    on_road = osm.near_road(P); in_town = osm.builtup(P)
    funnel['on_main_road_20m'] = int(on_road.sum())
    funnel['on_main_road_outside_towns'] = int((on_road & ~in_town).sum())
    keep = [c for c, a, b in zip(crashes, on_road, in_town) if a and not b]
    order = np.random.default_rng(seed).permutation(len(keep))
    sites = [keep[i] for i in order[:max_sites]]
    funnel['sites_planned'] = len(sites); funnel['max_sites'] = max_sites
    return sites


def _prune_cache(cache, max_gb=15.0):
    if not cache or not os.path.isdir(cache): return
    fs = sorted((os.path.getatime(os.path.join(cache, f)), os.path.join(cache, f)) for f in os.listdir(cache))
    total = sum(os.path.getsize(f) for _, f in fs)
    while fs and total > max_gb * 1e9:
        _, f = fs.pop(0); total -= os.path.getsize(f); os.remove(f)


def process(osm, sites, run_dir, cache, chunk=25, on_chunk=None, terrain_fn=None, town_ok=False, controls=True):
    """all sites not yet done, in chunks; after each chunk: chunks/chunk_NNNN.npz + progress.json, then on_chunk(label)."""
    os.makedirs(os.path.join(run_dir, 'chunks'), exist_ok=True)
    prog_path = os.path.join(run_dir, 'progress.json')
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {}
    todo = [c for c in sites if c['cid'] not in prog]
    print(f'{len(sites) - len(todo)} of {len(sites)} sites done; {len(todo)} to do', flush=True)
    k = len(os.listdir(os.path.join(run_dir, 'chunks')))
    t0 = time.time()
    for a in range(0, len(todo), chunk):
        part, pairs, status = todo[a:a + chunk], [], {}
        for c in part:
            try:
                cr, ct, info = site_cases(osm, c, cache, terrain_fn, town_ok=town_ok, controls=controls)
            except Exception as e:                                   # one bad site must not stop the run; it is counted
                cr, ct, info = [], [], dict(status='error', error=str(e)[:200])
            pairs += cr + ct; status[c['cid']] = info
        if pairs: save(os.path.join(run_dir, 'chunks', f'chunk_{k:04d}.npz'), pairs); k += 1
        prog.update(status); json.dump(prog, open(prog_path, 'w'), indent=0)
        done = len(sites) - len(todo) + a + len(part); rate = (time.time() - t0) / (a + len(part))
        ok = sum(1 for v in prog.values() if v.get('status') == 'ok')
        print(f'{time.strftime("%H:%M")}  {done}/{len(sites)} sites ({ok} usable), {rate:.0f} s per site, '
              f'about {rate * (len(todo) - a - len(part)) / 60:.0f} min left', flush=True)
        _prune_cache(cache)
        if on_chunk: on_chunk(f'{done} sites')
    errors = [v for v in prog.values() if v.get('status') == 'error']
    if len(errors) > 0.1 * max(1, len(prog)):
        raise RuntimeError(f'STOP: {len(errors)} of {len(prog)} sites failed, e.g. {errors[:3]}. Tell Claude.')
    return prog
