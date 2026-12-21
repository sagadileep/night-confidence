"""Several German states with one method: crash filter, coordinate system, OpenStreetMap extract and 1 m height tiles per state.

Each state publishes its 1 m ground (DGM1) and surface (DOM1) models differently: tile size (1 or 2 km), file type (GeoTIFF /
COG or XYZ text in a zip), coordinate system (UTM 32 or 33) and download address. A state is ready when its `dgm1` and `dom1`
URL templates are filled in; {e} and {n} are the lower-left corner of the tile in km, {zone} the UTM zone.
"""
import io, os, zipfile
import numpy as np

STATES = {
    'NW': dict(name='Nordrhein-Westfalen', uland='5', epsg=25832, geofabrik='nordrhein-westfalen', nrw=True,
               licence='Geobasis NRW, dl-de/zero-2-0'),
    'NI': dict(name='Niedersachsen', uland='3', epsg=25832, geofabrik='niedersachsen', tile_km=1, fmt='tif',
               dgm1=None, dom1=None, licence='LGLN, OpenGeoData.NI'),
    'SN': dict(name='Sachsen', uland='14', epsg=25833, geofabrik='sachsen', tile_km=2, fmt='tif',
               dgm1=None, dom1=None, licence='GeoSN, dl-de/by-2-0'),
    'TH': dict(name='Thüringen', uland='16', epsg=25832, geofabrik='thueringen', tile_km=1, fmt='tif',
               dgm1=None, dom1=None, licence='TLBG, dl-de/by-2-0'),
}


def get(code):
    s = dict(STATES[code]); s['code'] = code
    s['osm_url'] = f"https://download.geofabrik.de/europe/germany/{s['geofabrik']}-latest.osm.pbf"
    return s


def ready(s):
    return bool(s.get('nrw')) or bool(s.get('dgm1') and s.get('dom1'))


def tile_urls(s, product, e0, n0, size):
    """[(url, e_km, n_km)] of the state's tiles covering the km window."""
    t = s['tile_km']; tpl = s[product]; zone = str(s['epsg'])[-2:]
    out = []
    for ek in range((e0 // t) * t, e0 + size, t):
        for nk in range((n0 // t) * t, n0 + size, t):
            out.append((tpl.format(e=ek, n=nk, zone=zone), ek, nk))
    return out


def _read_xyz(raw):
    """XYZ text (possibly zipped): rows of x y z."""
    if raw[:2] == b'PK':
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if n.lower().endswith(('.xyz', '.txt', '.csv'))]
            raw = z.read(names[0])
    a = np.loadtxt(io.BytesIO(raw.replace(b',', b' ').replace(b';', b' ')), dtype=np.float64, usecols=(0, 1, 2))
    return a


def mosaic(s, product, e0, n0, size, cache, http=None):
    """1 m height grid for [e0, e0+size) x [n0, n0+size) km in the state's own coordinates; row 0 = north; missing -> NaN."""
    import rasterio
    if http is None:
        import region as RG; http = RG.http
    W = size * 1000; A = np.full((W, W), np.nan, np.float32); top = (n0 + size) * 1000.0
    os.makedirs(cache, exist_ok=True)
    for url, ek, nk in tile_urls(s, product, e0, n0, size):
        f = os.path.join(cache, f"{s['code']}_{product}_{ek}_{nk}" + ('.tif' if s['fmt'] == 'tif' else '.xyz'))
        if not os.path.exists(f):
            try: data = http(url)
            except Exception as e:
                print(f'  {s["code"]} {product} tile {ek}_{nk} missing ({str(e)[:80]})', flush=True); continue
            open(f + '.part', 'wb').write(data); os.replace(f + '.part', f)
        if s['fmt'] == 'tif':
            with rasterio.open(f) as src:
                a = src.read(1).astype(np.float32)
                if src.nodata is not None: a[a == src.nodata] = np.nan
                r0 = int(round(top - src.bounds.top)); c0 = int(round(src.bounds.left - e0 * 1000))
        else:
            p = _read_xyz(open(f, 'rb').read())
            if not len(p): continue
            xs = np.floor(p[:, 0]).astype(np.int64); ys = np.floor(p[:, 1]).astype(np.int64)
            c0, r0 = int(xs.min() - e0 * 1000), int(top - 1 - ys.max())
            a = np.full((int(ys.max() - ys.min()) + 1, int(xs.max() - xs.min()) + 1), np.nan, np.float32)
            a[ys.max() - ys, xs - xs.min()] = p[:, 2]
        h, w = a.shape
        rs, cs = max(0, r0), max(0, c0); re_, ce = min(W, r0 + h), min(W, c0 + w)
        if re_ > rs and ce > cs: A[rs:re_, cs:ce] = a[rs - r0:re_ - r0, cs - c0:ce - c0]
    return A
