"""One region: NRW height tiles + OpenStreetMap rural roads -> pedestrian line-of-sight cases (cases.npz).

    python realroads/region.py --name eifel --lat 50.57 --lon 6.30 --size-km 6 --out realroads/results/<run>/eifel

Data (downloaded here, not stored in the repo):
  DGM1 (ground) and DOM1 (surface incl. trees and buildings), 1 m, Geobasis NRW, Datenlizenz Deutschland Zero 2.0
  OpenStreetMap roads and buildings (ODbL), via osmnx / Overpass
Roads used: highway = primary / secondary / tertiary. Routes follow the road through junctions (smallest turn).
Pedestrians every ~60 m (random jitter, random side) only where their spot AND the whole 450 m approach are outside
towns: not in OpenStreetMap residential / commercial / industrial / retail land (+25 m), as "innerorts" in German
traffic law. Farmsteads between towns stay rural, as they are legally. (Fallback if that land is not available:
at most 2 buildings within 100 m.)
"""
import argparse, json, math, os, re, sys, time, urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import los_real as L

BASE = 'https://www.opengeodata.nrw.de/produkte/geobasis/hm'
PRODUCTS = {'dgm1': [f'{BASE}/dgm1_tiff/dgm1_tiff/'], 'dom1': [f'{BASE}/dom1_tiff/dom1_tiff/', f'{BASE}/dom1/dom1_tiff/']}
TILE_RE = re.compile(r'_32_?(\d{3})_(\d{4})_')          # e.g. dgm1_32_294_5628_1_nw_2021.tif -> east km 294, north km 5628
APPROACH = 450.0


def http(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'night-confidence research'}), timeout=120) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1: raise
            print(f'  retry {k + 1} for {url.split("/")[-1]}: {e}', flush=True); time.sleep(min(10 * 2 ** k, 120))


def tile_index(product):
    """{(east_km, north_km): url} for a product, from the folder's index.json or its HTML listing."""
    tried = []
    for folder in PRODUCTS[product]:
        for page in ('index.json', ''):
            url = folder + page; tried.append(url)
            try: txt = http(url, tries=2).decode('utf-8', 'replace')
            except Exception: continue
            names = set(re.findall(r'[\w\-]+\.tif', txt))
            idx = {}
            for n in names:
                m = TILE_RE.search(n)
                if m: idx[(int(m.group(1)), int(m.group(2)))] = folder + n
            if idx:
                print(f'{product}: {len(idx)} tiles listed at {url} (e.g. {sorted(names)[0]})', flush=True)
                return idx
    raise RuntimeError(f'STOP: could not list {product} tiles. Tried: {tried}. Open one in a browser and tell Claude the file names.')


def mosaic(product, e0, n0, size_km, cache):
    """Height grid for [e0, e0+size) x [n0, n0+size) km (UTM 32N), 1 m cells; row 0 = north. Missing tiles -> NaN."""
    import rasterio
    idx = tile_index(product)
    W = size_km * 1000; A = np.full((W, W), np.nan, np.float32)
    os.makedirs(cache, exist_ok=True)
    for ek in range(e0, e0 + size_km):
        for nk in range(n0, n0 + size_km):
            url = idx.get((ek, nk))
            if not url: print(f'  {product} tile {ek}_{nk} missing', flush=True); continue
            f = os.path.join(cache, url.split('/')[-1])
            if not os.path.exists(f): open(f, 'wb').write(http(url))
            with rasterio.open(f) as src:
                a = src.read(1).astype(np.float32)
                if src.nodata is not None: a[a == src.nodata] = np.nan
                left, top = src.bounds.left, src.bounds.top
                r0 = int(round((n0 + size_km) * 1000 - top)); c0 = int(round(left - e0 * 1000))
                h, w = a.shape
                rs, cs = max(0, r0), max(0, c0)
                A[rs:r0 + h, cs:c0 + w] = a[rs - r0:min(h, W - r0), cs - c0:min(w, W - c0)]
    return A


def rural_roads(lat0, lon0, lat1, lon1):
    """projected (EPSG:25832) rural road edges: list of (coords Nx2, attrs)."""
    import osmnx as ox
    flt = '["highway"~"^(primary|secondary|tertiary)$"]'
    try: G = ox.graph_from_bbox(bbox=(lon0, lat0, lon1, lat1), custom_filter=flt, simplify=True, retain_all=True)
    except TypeError: G = ox.graph_from_bbox(lat1, lat0, lon1, lon0, custom_filter=flt, simplify=True, retain_all=True)
    G = ox.project_graph(G, to_crs='EPSG:25832')
    try: B = ox.features_from_bbox(bbox=(lon0, lat0, lon1, lat1), tags={'building': True})
    except TypeError: B = ox.features_from_bbox(lat1, lat0, lon1, lon0, tags={'building': True})
    except Exception: B = None
    bxy = np.zeros((0, 2))
    if B is not None and len(B):
        B = B.to_crs('EPSG:25832'); c = B.geometry.centroid; bxy = np.column_stack([c.x.values, c.y.values])
    edges, seen = [], set()
    for u, v, k, d in G.edges(keys=True, data=True):
        if (v, u, k) in seen: continue
        seen.add((u, v, k))
        geom = d.get('geometry')
        xy = np.array(geom.coords) if geom is not None else np.array([[G.nodes[u]['x'], G.nodes[u]['y']], [G.nodes[v]['x'], G.nodes[v]['y']]])
        ms = d.get('maxspeed'); ms = ms[0] if isinstance(ms, list) else ms
        try: ms = float(re.findall(r'\d+', str(ms))[0]) if ms else None
        except IndexError: ms = None
        mid = xy[len(xy) // 2]
        nb = int((np.hypot(bxy[:, 0] - mid[0], bxy[:, 1] - mid[1]) < 150).sum()) if len(bxy) else 0
        rural = (ms is None or ms >= 70) and nb <= 3
        edges.append((xy, dict(u=u, v=v, highway=str(d.get('highway')), maxspeed=ms, buildings150=nb, rural=rural,
                               length=float(np.hypot(*np.diff(xy, axis=0).T).sum()))))
    return edges, bxy


def road_diagnosis(edges):
    """why roads were kept or dropped, saved with the results so a thin result can be explained later"""
    km = lambda f: round(sum(a['length'] for _, a in edges if f(a)) / 1000, 1)
    return dict(edges=len(edges), km_all=km(lambda a: True), km_rural=km(lambda a: a['rural']),
                km_dropped_speed=km(lambda a: a['maxspeed'] is not None and a['maxspeed'] < 70),
                km_dropped_buildings=km(lambda a: a['buildings150'] > 3 and not (a['maxspeed'] is not None and a['maxspeed'] < 70)),
                maxspeed_values=sorted({str(a['maxspeed']) for _, a in edges})[:20],
                buildings150_median=float(np.median([a['buildings150'] for _, a in edges])) if edges else None)


def build_routes(edges, min_len=APPROACH + 100, max_len=3000.0, max_turn=45.0, seed=0, only_rural=True):
    """Chain rural edges into long routes that follow the road (smallest turn at each node), grown in both directions."""
    rng = np.random.default_rng(seed)
    rural = [i for i, (_, a) in enumerate(edges) if a.get('rural', True) or not only_rural]
    at = {}
    for i in rural:
        for end in ('u', 'v'): at.setdefault(edges[i][1][end], []).append(i)
    def oriented(i, start_node):
        xy, a = edges[i]; return (xy, a['v']) if a['u'] == start_node else (xy[::-1], a['u'])
    def ang(p, q): return math.atan2(q[1] - p[1], q[0] - p[0])
    used, routes = set(), []

    def grow(pts, node, length):
        """pts: route so far ending at `node`; append continuations following the road."""
        while length < max_len:
            h = ang(pts[-2], pts[-1]); best = None
            for j in at.get(node, []):
                if j in used: continue
                xj, nj = oriented(j, node); turn = abs((math.degrees(ang(xj[0], xj[1]) - h) + 180) % 360 - 180)
                if turn <= max_turn and (best is None or turn < best[0]): best = (turn, j, xj, nj)
            if best is None: break
            _, j, xj, node = best; used.add(j); pts = np.vstack([pts, xj[1:]]); length += float(np.hypot(*np.diff(xj, axis=0).T).sum())
        return pts, length

    for i in rng.permutation(rural):
        if i in used: continue
        used.add(i); xy, a = edges[i]
        L0 = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        fwd, Lf = grow(np.asarray(xy, float), a['v'], L0)                 # forward from v
        back, Lb = grow(np.asarray(fwd[::-1], float), a['u'], Lf)          # then backward from u (route reversed)
        route = back[::-1]
        if Lb >= min_len: routes.append(route)
    return routes


def open_country(P, bxy=None, builtup=None, radius=100.0, max_buildings=2):
    """per route point: True outside towns. With `builtup` (a callable on points: inside mapped settlement land, as in
    German traffic law "innerorts"), that decides; otherwise (fallback) at most 2 buildings within 100 m."""
    if builtup is not None: return ~builtup(P)
    if bxy is None or len(bxy) == 0: return np.ones(len(P), bool)
    from scipy.spatial import cKDTree
    n = np.array([len(x) for x in cKDTree(bxy).query_ball_point(P, radius)])
    return n <= max_buildings


def settlement_land(lat0, lon0, lat1, lon1, e0, n0, size_km, margin=25.0):
    """callable: True where a point lies in OSM residential/commercial/industrial/retail land (+ margin). None if unavailable."""
    import osmnx as ox
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    tags = {'landuse': ['residential', 'commercial', 'industrial', 'retail']}
    try:
        try: F = ox.features_from_bbox(bbox=(lon0, lat0, lon1, lat1), tags=tags)
        except TypeError: F = ox.features_from_bbox(lat1, lat0, lon1, lon0, tags=tags)
    except Exception as e:
        print('  settlement land not available:', e, flush=True); return None, 0.0
    F = F[F.geometry.geom_type.isin(['Polygon', 'MultiPolygon'])].to_crs('EPSG:25832')
    W = size_km * 1000
    if not len(F): return (lambda P: np.zeros(len(P), bool)), 0.0
    m = rasterize([(g.buffer(margin), 1) for g in F.geometry], out_shape=(W, W),
                  transform=from_origin(e0 * 1000, (n0 + size_km) * 1000, 1, 1), fill=0, dtype='uint8').astype(bool)
    def builtup(P):
        c = np.clip((P[:, 0] - e0 * 1000).astype(int), 0, W - 1); r = np.clip(((n0 + size_km) * 1000 - P[:, 1]).astype(int), 0, W - 1)
        return m[r, c]
    return builtup, float(m.mean())


def region_cases(ter, routes, region, spacing=60.0, seed=0, bxy=None, builtup=None):
    """pedestrians only where their spot AND the whole approach run through open country, on the height model"""
    rng = np.random.default_rng(seed); cases, meta = [], []
    for ri, poly in enumerate(routes):
        P, G, q = L.resample(poly)
        ok = open_country(P, bxy, builtup) & ter.inside(P[:, 0], P[:, 1])
        bad = np.concatenate([[0], np.cumsum(~ok)])                        # bad[k] = not-ok points before index k
        s = APPROACH
        while s < len(P) - 5:
            s_ped = s + rng.uniform(-spacing / 3, spacing / 3)
            i0, i1 = int(s_ped - APPROACH), int(round(s_ped)) + 1
            if APPROACH <= s_ped < len(P) - 5 and bad[i1] - bad[max(0, i0)] == 0:
                side = int(rng.choice([1, -1]))
                c = L.pedestrian_case(ter, P, G, s_ped, side)
                cases.append(c); meta.append(dict(region=region, route=ri, side=side, x=float(c['ped_xy'][0]), y=float(c['ped_xy'][1])))
            s += spacing
    return cases, meta


def save_cases(path, cases, meta):
    n = np.array([len(c['car']) for c in cases]); off = np.concatenate([[0], np.cumsum(n)])
    cat = lambda k, dt: np.concatenate([c[k] for c in cases]).astype(dt) if cases else np.zeros(0, dt)
    np.savez_compressed(path, offsets=off, car=cat('car', np.float32), dist=cat('dist', np.float16),
                        bearing=cat('bearing', np.float16), sight=cat('sight', np.int8), meta=json.dumps(meta))


def load_cases(path):
    z = np.load(path, allow_pickle=False); off = z['offsets']; meta = json.loads(str(z['meta']))
    out = []
    for i, m in enumerate(meta):
        sl = slice(off[i], off[i + 1])
        los = dict(car=z['car'][sl].astype(np.float64), dist=z['dist'][sl].astype(np.float64),
                   bearing=z['bearing'][sl].astype(np.float64), sight=z['sight'][sl].astype(np.int64))
        out.append(dict(job=f"{m['region']}_{m['route']}", car=los['car'], dist=los['dist'], los=los, meta=m))
    return out


def corridor_mask(edges, e0, n0, size_km, half=5.0):
    """all fetched roads (rural or not) buffered by `half` m, as a 1 m grid aligned with the mosaic."""
    from shapely.geometry import LineString
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    W = size_km * 1000
    shapes = [(LineString(xy).buffer(half), 1) for xy, _ in edges if len(xy) >= 2]
    if not shapes: return np.zeros((W, W), bool)
    return rasterize(shapes, out_shape=(W, W), transform=from_origin(e0 * 1000, (n0 + size_km) * 1000, 1, 1), fill=0, dtype='uint8').astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--lat', type=float, required=True); ap.add_argument('--lon', type=float, required=True)
    ap.add_argument('--size-km', type=int, default=6); ap.add_argument('--out', required=True); ap.add_argument('--cache', default='/content/nrw_cache')
    a = ap.parse_args()
    from pyproj import Transformer
    t0 = time.time()
    to_utm = Transformer.from_crs('EPSG:4326', 'EPSG:25832', always_xy=True); to_ll = Transformer.from_crs('EPSG:25832', 'EPSG:4326', always_xy=True)
    e, n = to_utm.transform(a.lon, a.lat)
    e0, n0 = int(e // 1000) - a.size_km // 2, int(n // 1000) - a.size_km // 2
    lon0, lat0 = to_ll.transform(e0 * 1000, n0 * 1000); lon1, lat1 = to_ll.transform((e0 + a.size_km) * 1000, (n0 + a.size_km) * 1000)
    print(f'{a.name}: UTM km {e0}..{e0 + a.size_km} E, {n0}..{n0 + a.size_km} N', flush=True)
    edges, bxy = rural_roads(lat0, lon0, lat1, lon1)
    diag = road_diagnosis(edges); print('  roads:', diag, flush=True)
    ground = mosaic('dgm1', e0, n0, a.size_km, a.cache); surface = mosaic('dom1', e0, n0, a.size_km, a.cache)
    print(f'  heights: ground {np.isfinite(ground).mean():.0%} covered, surface {np.isfinite(surface).mean():.0%}', flush=True)
    ter = L.Terrain(e0 * 1000 + 0.5, (n0 + a.size_km) * 1000 - 0.5, ground, surface, corridor_mask(edges, e0, n0, a.size_km))
    routes = build_routes(edges, only_rural=False)          # follow every main road; open country is checked per pedestrian
    builtup, share = settlement_land(lat0, lon0, lat1, lon1, e0, n0, a.size_km)
    diag['settlement_share'] = round(share, 3); diag['outside_towns_rule'] = 'OSM settlement land + 25 m' if builtup else '<= 2 buildings within 100 m'
    cases, meta = region_cases(ter, routes, a.name, bxy=bxy, builtup=builtup)
    diag['route_km'] = round(sum(float(np.hypot(*np.diff(r, axis=0).T).sum()) for r in routes) / 1000, 1)
    os.makedirs(a.out, exist_ok=True)
    save_cases(os.path.join(a.out, 'cases.npz'), cases, meta)
    sd = [L.sight_distance(c) or 0 for c in cases]
    g = ground[np.isfinite(ground)][::97]                                    # terrain, measured: no hand labels
    gy, gx = np.gradient(np.nan_to_num(ground[::10, ::10], nan=float(np.nanmedian(ground))), 10.0)
    terrain = dict(relief_m=round(float(np.percentile(g, 95) - np.percentile(g, 5)), 1),
                   mean_slope_pct=round(float(np.mean(np.hypot(gx, gy))) * 100, 2),
                   tree_or_building_share=round(float(np.nanmean((surface - ground) > 3)), 3))
    info = dict(terrain=terrain, roads=diag, region=a.name, lat=a.lat, lon=a.lon, size_km=a.size_km, utm_km=[e0, n0], routes=len(routes), pedestrians=len(cases),
                buildings=int(len(bxy)), median_sight_m=float(np.median(sd)) if sd else None,
                minutes=round((time.time() - t0) / 60, 1))
    json.dump(info, open(os.path.join(a.out, 'region.json'), 'w'), indent=1)
    print('  done:', info, flush=True)


if __name__ == '__main__':
    main()
