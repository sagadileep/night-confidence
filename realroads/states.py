"""Several German states with one method: crash filter, coordinate system, OpenStreetMap extract and 1 m height tiles per state.

Each state publishes its 1 m ground (DGM1) and surface (DOM1) models differently: tile size (1 or 2 km), file type (GeoTIFF /
COG or XYZ text in a zip), coordinate system (UTM 32 or 33) and download address. A state is ready when its `dgm1` and `dom1`
URL templates (or tile lists, `*_index`) are filled in; {e} and {n} are the lower-left corner of the tile in km, {zone} the UTM zone.
"""
import io, json, os, re, time, urllib.error, urllib.request, zipfile
import numpy as np

STATES = {
    'NW': dict(name='Nordrhein-Westfalen', uland='5', epsg=25832, geofabrik='nordrhein-westfalen', nrw=True,
               licence='Geobasis NRW, dl-de/zero-2-0'),
    # LGLN bulk-download list (GeoJSON, one feature per tile). DOM1 address follows the DGM1 one; checked at the start of a run.
    'NI': dict(name='Niedersachsen', uland='3', epsg=25832, geofabrik='niedersachsen', tile_km=1,
               dgm1_index='https://arcgis-geojson.s3.eu-de.cloud-object-storage.appdomain.cloud/dgm1/lgln-opengeodata-dgm1.geojson',
               dom1_index='https://arcgis-geojson.s3.eu-de.cloud-object-storage.appdomain.cloud/dom1/lgln-opengeodata-dom1.geojson',
               licence='LGLN, OpenGeoData.NI (CC BY 4.0)'),
    # address pattern from the batch-download page geodaten.sachsen.de (Dec 2026)
    'SN': dict(name='Sachsen', uland='14', epsg=25833, geofabrik='sachsen', tile_km=2,
               dgm1='https://geocloud.landesvermessung.sachsen.de/public.php/dav/files/JCcXyifaNdLDnxZ/dgm1_33{e}_{n}_2_sn_tiff.zip',
               dom1='https://geocloud.landesvermessung.sachsen.de/public.php/dav/files/S6wwnFwX7882sZm/dom1_33{e}_{n}_2_sn_tiff.zip',
               licence='GeoSN, dl-de/by-2-0'),
    # 2014-2019 flights: complete cover (2020-2025 was still being filled); paths from the state's download map (Dec 2026)
    'TH': dict(name='Thüringen', uland='16', epsg=25832, geofabrik='thueringen', tile_km=1,
               dgm1='https://opengeodata.thueringen.de/hoehendaten/DGM/dgm_2014-2019/dgm1_{e}_{n}_1_th_2014-2019.zip',
               dom1='https://opengeodata.thueringen.de/hoehendaten/DOM/dom_2014-2019/dom1_{e}_{n}_1_th_2014-2019.zip',
               licence='GDI-Th, dl-de/by-2-0'),
}


def get(code):
    s = dict(STATES[code]); s['code'] = code
    s['osm_url'] = f"https://download.geofabrik.de/europe/germany/{s['geofabrik']}-latest.osm.pbf"
    return s


def ready(s):
    return bool(s.get('nrw')) or all(s.get(p) or s.get(p + '_index') for p in ('dgm1', 'dom1'))


class Missing(Exception):
    """the server says this tile does not exist (outside the state)"""


def fetch(url, tries=6):
    """bytes of url. 404 -> Missing at once; anything else is retried and then raised, so a broken connection never looks
    like a missing tile."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'night-confidence research'}), timeout=180) as r:
                return r.read()
        except Exception as e:
            if getattr(e, 'code', None) in (404, 410) or isinstance(getattr(e, 'reason', None), FileNotFoundError): raise Missing(url)
            if k == tries - 1: raise
            print(f'  retry {k + 1} for {url.split("/")[-1]}: {e}', flush=True); time.sleep(min(10 * 2 ** k, 120))


_INDEX = {}
def tile_index(s, product):
    """{(e_km, n_km): url} from a state's GeoJSON tile list; the newest tile wins if a square is listed twice."""
    k = (s['code'], product)
    if k in _INDEX: return _INDEX[k]
    try: gj = json.loads(fetch(s[product + '_index']))
    except Exception as e:
        raise RuntimeError(f"STOP: cannot read the {product} tile list of {s['name']}: {s[product + '_index']} ({type(e).__name__}: {e}). Tell Claude.")
    out = {}
    for f in gj.get('features', []):
        urls = [str(v) for v in (f.get('properties') or {}).values() if re.match(r'https?://.*\.(tif|tiff|zip)$', str(v), re.I)]
        urls = [u for u in urls if product in u.lower()] or urls
        for u in urls[:1]:
            m = re.search(r'(?<!\d)(?:3[23])?_?(\d{3})_?(\d{4})(?!\d)', u.split('/')[-1])
            if not m: continue
            key = (int(m.group(1)), int(m.group(2))); years = re.findall(r'20[12]\d', u.split('/')[-1][m.end():])
            y = max(years) if years else ''
            if key not in out or y > out[key][0]: out[key] = (y, u)
    if not out:
        raise RuntimeError(f"STOP: no tiles recognised in the {product} list of {s['name']}. First entry: {json.dumps(gj.get('features', [None])[0])[:600]}. Tell Claude.")
    _INDEX[k] = {a: b[1] for a, b in out.items()}
    print(f"{product} {s['name']}: {len(out)} tiles listed (e.g. {next(iter(_INDEX[k].values()))})", flush=True)
    return _INDEX[k]


def tile_urls(s, product, e0, n0, size):
    """[(url, e_km, n_km)] of the state's tiles covering the km window."""
    t = s['tile_km']; zone = str(s['epsg'])[-2:]
    if s.get(product + '_index'):
        idx = tile_index(s, product)
        return [(idx.get((ek, nk)), ek, nk) for ek in range(e0, e0 + size) for nk in range(n0, n0 + size)]
    tpl = s[product]; out = []
    for ek in range((e0 // t) * t, e0 + size, t):
        for nk in range((n0 // t) * t, n0 + size, t):
            out.append((tpl.format(e=ek, n=nk, zone=zone), ek, nk))
    return out


def _unpack(raw):
    """(kind, bytes) of a height file that may be zipped: 'tif' or 'xyz'"""
    if raw[:2] == b'PK':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for kind, ext in (('tif', ('.tif', '.tiff')), ('xyz', ('.xyz', '.txt', '.csv', '.asc'))):
                names = [n for n in z.namelist() if n.lower().endswith(ext)]
                if names: return kind, z.read(max(names, key=lambda n: z.getinfo(n).file_size))
            raise RuntimeError(f'no height grid in zip: {z.namelist()[:8]}')
    if raw[:4] in (b'II*\0', b'MM\0*', b'II+\0', b'MM\0+'): return 'tif', raw
    if raw[:200].lstrip()[:1] == b'<': raise RuntimeError('the server sent a web page instead of height data')
    return 'xyz', raw


def _grid(kind, data):
    """height array (row 0 = north) and the coordinates of its top-left corner"""
    if kind == 'tif':
        import rasterio
        with rasterio.MemoryFile(data) as mf, mf.open() as src:
            a = src.read(1).astype(np.float32)
            if src.nodata is not None: a[a == np.float32(src.nodata)] = np.nan
            a[(a < -500) | (a > 9000)] = np.nan
            assert abs(src.res[0] - 1) < 1e-6, f'cell size {src.res}, expected 1 m'
            return a, src.bounds.left, src.bounds.top
    p = np.loadtxt(io.BytesIO(data.replace(b';', b' ')), dtype=np.float64, usecols=(0, 1, 2))
    if p[0, 0] > 1e7: p[:, 0] -= np.floor(p[0, 0] / 1e6) * 1e6                # zone number in front of the easting
    xs = np.floor(p[:, 0]).astype(np.int64); ys = np.floor(p[:, 1]).astype(np.int64)
    a = np.full((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1), np.nan, np.float32)
    a[ys.max() - ys, xs - xs.min()] = p[:, 2]
    a[(a < -500) | (a > 9000)] = np.nan
    return a, float(xs.min()), float(ys.max() + 1)


def mosaic(s, product, e0, n0, size, cache):
    """1 m height grid for [e0, e0+size) x [n0, n0+size) km in the state's own coordinates; row 0 = north; missing -> NaN."""
    W = size * 1000; A = np.full((W, W), np.nan, np.float32); top = (n0 + size) * 1000.0
    os.makedirs(cache, exist_ok=True)
    for url, ek, nk in tile_urls(s, product, e0, n0, size):
        f = os.path.join(cache, f"{s['code']}_{product}_{ek}_{nk}.npz")
        if not os.path.exists(f):
            try:
                if url is None: raise Missing('not in the tile list')
                a, left, up = _grid(*_unpack(fetch(url)))
            except Missing: a, left, up = np.zeros((0, 0), np.float32), 0.0, 0.0      # remembered, so it is asked only once
            np.savez(f + '.part.npz', a=a, left=left, up=up); os.replace(f + '.part.npz', f)
        with np.load(f) as z: a, left, up = z['a'], float(z['left']), float(z['up'])
        if not a.size: continue
        r0 = int(round(top - up)); c0 = int(round(left - e0 * 1000)); h, w = a.shape
        rs, cs = max(0, r0), max(0, c0); re_, ce = min(W, r0 + h), min(W, c0 + w)
        if re_ > rs and ce > cs:
            part = a[rs - r0:re_ - r0, cs - c0:ce - c0]
            A[rs:re_, cs:ce] = np.where(np.isfinite(part), part, A[rs:re_, cs:ce])
    return A


def selftest(s, spots, cache):
    """before a long run: real tiles at real road spots must load, line up, and make sense. Returns the checks or STOPs."""
    res = []
    for x, y in spots:
        e, n = int(x // 1000), int(y // 1000)
        g = mosaic(s, 'dgm1', e, n, 1, cache); d = mosaic(s, 'dom1', e, n, 1, cache)
        r, c = int((n + 1) * 1000 - y), int(x - e * 1000); box = (slice(max(0, r - 3), r + 4), slice(max(0, c - 3), c + 4))
        diff = d - g; near = diff[box]; near = near[np.isfinite(near)]
        res.append(dict(tile=f'{e}_{n}', covered=round(float(np.isfinite(diff).mean()), 3),
                        surface_minus_ground_low=round(float(np.nanpercentile(diff, 10)), 2) if np.isfinite(diff).any() else None,
                        at_road=round(float(np.median(near)), 2) if len(near) else None))
        print('  check', res[-1], flush=True)
    good = [r for r in res if r['covered'] > 0.95 and r['surface_minus_ground_low'] is not None and abs(r['surface_minus_ground_low']) < 0.7]
    if len(good) < 0.6 * len(res):
        raise RuntimeError(f"STOP: the height data of {s['name']} does not look right ({len(good)} of {len(res)} test tiles fine): {res}. Tell Claude.")
    print(f"height data of {s['name']} OK: {len(good)} of {len(res)} test tiles fine", flush=True)
    return res
