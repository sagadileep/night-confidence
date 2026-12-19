"""Tests for crashes.py without internet: synthetic crash files, roads, towns and terrain.
    python realroads/tests/test_crashes.py
"""
import io, json, os, sys, tempfile, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import crashes as C
import los_real as L
from shapely.geometry import box

X0, Y0 = 400000.0, 5650000.0          # inside NRW's coordinate range


def atlas_zip(path, rows, header='OBJECTID;UIDENTSTLAE;ULAND;UREGBEZ;UKREIS;UGEMEINDE;UJAHR;UMONAT;USTUNDE;UWOCHENTAG;UKATEGORIE;UART;UTYP1;ULICHTVERH;IstRad;IstPKW;IstFuss;IstKrad;IstGkfz;IstSonstige;LINREFX;LINREFY;XGCSWGS84;YGCSWGS84;STRZUSTAND'):
    lines = [header]
    for i, (land, year, light, fuss, x, y) in enumerate(rows):
        lines.append(f'{i};x{i};{land};1;1;1;{year};11;18;3;2;6;4;{light};0;1;{fuss};0;0;0;{str(x).replace(".", ",")};{str(y).replace(".", ",")};6,9;51,0;0')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('csv/Unfallorte2023_LinRef.csv', ('\n'.join(lines)).encode('cp1252'))
        z.writestr('readme.txt', b'not data')


def test_load():
    d = tempfile.mkdtemp(); p = os.path.join(d, 'a.zip')
    rows = [('05', 2023, 2, 1, X0 + 10.5, Y0),        # kept
            ('5', 2023, 2, 1, X0 + 10.5, Y0),         # same crash twice -> duplicate
            ('06', 2023, 2, 1, X0, Y0),               # Hessen
            ('05', 2023, 0, 1, X0, Y0),               # daylight
            ('05', 2023, 2, 0, X0, Y0),               # no pedestrian
            ('05', 2018, 2, 1, X0, Y0),               # year not asked
            ('05', 2023, 2, 1, 0, 0)]                 # bad coordinates
    cs, f = C.load_crashes([p] if atlas_zip(p, rows) is None else [p], years=set(range(2019, 2026)))
    assert len(cs) == 1 and abs(cs[0]['x'] - (X0 + 10.5)) < 1e-6, cs
    assert f['nrw'] == 6 and f['nrw_pedestrian'] == 5 and f['bad_coordinates'] == 1 and f['duplicates_removed'] == 1, f
    print('load_crashes OK', f)


def make_osm(with_town=False):
    # main road: west-east line in three ways (joined end to end), plus a side road at the middle junction
    xs = np.arange(X0 - 1500, X0 + 1501, 10.0)
    w1 = np.column_stack([xs[xs <= X0 - 500], np.full((xs <= X0 - 500).sum(), Y0)])
    w2 = np.column_stack([xs[(xs >= X0 - 500) & (xs <= X0 + 500)], np.full(((xs >= X0 - 500) & (xs <= X0 + 500)).sum(), Y0)])
    w3 = np.column_stack([xs[xs >= X0 + 500], np.full((xs >= X0 + 500).sum(), Y0)])
    side = np.array([[X0 + 500, Y0], [X0 + 500, Y0 + 800]])   # 90 deg turn: must not be followed
    land = [box(X0 + 900, Y0 - 300, X0 + 1600, Y0 + 300)] if with_town else []
    return C.OSM([(w1, 'secondary'), (w2[::-1], 'secondary'), (w3, 'secondary'), (side, 'tertiary')], land)


def flat_terrain(e0, n0, size, route, crest_at=None):
    W = size * 1000; g = np.zeros((W, W), np.float32)
    if crest_at is not None:                                  # a crest across the road, 8 m high, 150 m long
        x = e0 * 1000 + np.arange(W) + 0.5
        g += np.clip(8 - ((x - crest_at) / 75.0) ** 2 * 8, 0, None)[None, :].astype(np.float32)
    return L.Terrain(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, g, g.copy(), np.zeros((W, W), bool)), dict(local_slope_pct=0.0)


def test_route():
    osm = make_osm()
    route, s = C.route_through(osm, X0 + 3.0, Y0 + 5.0)
    assert abs(route[:, 1] - Y0).max() < 1e-6, 'route left the main road (followed the side road?)'
    assert min(route[0, 0], route[-1, 0]) <= X0 - 1190 and max(route[0, 0], route[-1, 0]) >= X0 + 1190, (route[0], route[-1])
    assert abs(abs(route[0, 0] - (X0 + 3.0)) - s) < 1.0, (route[0, 0], s)
    assert C.route_through(osm, X0, Y0 + 60) is None          # 60 m from the road: not on it
    print('route_through OK: follows the road through junctions, both directions')


def test_sites():
    osm = make_osm()
    c = dict(cid='t1', x=X0, y=Y0, year=2023, severity='2')
    cr, ct, info = C.site_cases(osm, c, cache=None, terrain_fn=lambda e0, n0, size, r: flat_terrain(e0, n0, size, r))
    assert info['status'] == 'ok' and info['directions'] == 2, info
    assert len(cr) == 4 and len(ct) == 8, (len(cr), len(ct))        # 2 directions x 2 sides; controls -150/+150 too
    for k, m in cr:
        d = L.sight_distance(k)
        assert d is not None and d > 440, d                          # flat and open: seen over the whole approach
    # the person stands at the crash spot
    for k, m in cr: assert abs(np.hypot(k['ped_xy'][0] - X0, k['ped_xy'][1] - Y0) - L.PED_OFF) < 1.0
    # crest 120 m before the crash (seen from the west): the eastbound car loses sight, the westbound one does not
    cr2, _, _ = C.site_cases(osm, c, cache=None, terrain_fn=lambda e0, n0, size, r: flat_terrain(e0, n0, size, r, crest_at=X0 - 120))
    route, _ = C.route_through(osm, X0, Y0)
    d_east = 0 if route[-1, 0] > route[0, 0] else 1                 # which direction index drives eastbound
    east = [L.sight_distance(k) or 0 for k, m in cr2 if m['direction'] == d_east]
    west = [L.sight_distance(k) or 0 for k, m in cr2 if m['direction'] != d_east]
    assert max(east) < 250 and min(west) > 440, (east, west)
    # town 900 m east: the westbound approach (from the east) starts in town -> only one direction
    osm_t = make_osm(with_town=True)
    c3 = dict(cid='t3', x=X0 + 600, y=Y0, year=2023, severity='2')
    cr3, ct3, info3 = C.site_cases(osm_t, c3, cache=None, terrain_fn=lambda e0, n0, size, r: flat_terrain(e0, n0, size, r))
    assert info3['directions'] == 1, info3
    # crash inside town on both sides -> dropped
    c4 = dict(cid='t4', x=X0 + 1000, y=Y0, year=2023, severity='2')
    assert C.site_cases(osm_t, c4, cache=None, terrain_fn=lambda e0, n0, size, r: flat_terrain(e0, n0, size, r))[2]['status'] != 'ok'
    print('site_cases OK: both directions, both sides, controls, crest, town rule')
    return osm, cr, ct, cr2


def test_analysis(osm, cr, ct, cr2):
    d = tempfile.mkdtemp(); os.makedirs(os.path.join(d, 'chunks'))
    # 30 flat sites (same cases, new ids) and 30 crest sites: hillier should come out lower
    pairs = []
    for i in range(30):
        for k, m in cr + ct: pairs.append((k, dict(m, cid=f'f{i}', region=m['region'][:6] + f'f{i}', local_slope_pct=1.0)))
        for k, m in cr2: pairs.append((k, dict(m, cid=f'h{i}', region=m['region'][:6] + f'h{i}', local_slope_pct=9.0)))
    C.save(os.path.join(d, 'chunks', 'chunk_0000.npz'), pairs)
    res = C.analyze(d, draws=10, boot=100)
    b = res['by_local_slope']
    assert b['flatter']['sources']['ceiling']['100']['pct'] > b['hillier']['sources']['ceiling']['100']['pct'], b
    assert res['paired_crash_vs_same_road']['100']['sites'] == 30
    assert json.load(open(os.path.join(d, 'analysis.json')))['crash_sites'] == 60
    print('analyze OK')


def test_process():
    osm = make_osm(with_town=True)
    cs = [dict(cid=f'p{i}', x=X0 - 400 + 10 * i, y=Y0 + (0 if i % 3 else 80), year=2023, severity='3') for i in range(12)]
    cs.append(dict(cid='town', x=X0 + 1000, y=Y0, year=2023, severity='3'))
    funnel = {}
    sites = C.select_sites(osm, cs, funnel, max_sites=5)
    assert funnel['on_main_road_20m'] == 9 and funnel['on_main_road_outside_towns'] == 8 and len(sites) == 5, funnel
    d = tempfile.mkdtemp(); saves = []
    tf = lambda e0, n0, size, r: flat_terrain(e0, n0, size, r)
    C.process(osm, sites[:3], d, cache=None, chunk=2, on_chunk=saves.append, terrain_fn=tf)
    C.process(osm, sites, d, cache=None, chunk=2, on_chunk=saves.append, terrain_fn=tf)      # resume: only the 2 new ones
    prog = json.load(open(os.path.join(d, 'progress.json')))
    assert len(prog) == 5 and len(saves) == 3 and len(os.listdir(os.path.join(d, 'chunks'))) == 3, (len(prog), saves)
    print('select_sites + process OK (resume works)')


def test_load_osm():
    d = tempfile.mkdtemp()
    r = {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[6.9, 51.0], [6.91, 51.0]]}, "properties": {"highway": "secondary"}}
    l = {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [[[[6.9, 51.0], [6.905, 51.0], [6.905, 51.005], [6.9, 51.0]]]]}, "properties": {}}
    open(f'{d}/r.seq', 'w').write('\x1e' + json.dumps(r) + '\n'); open(f'{d}/l.seq', 'w').write('\x1e' + json.dumps(l) + '\n\n')
    o = C.load_osm(f'{d}/r.seq', f'{d}/l.seq')
    p0 = o.roads[0][0][:1]
    assert 3.5e5 < p0[0, 0] < 3.6e5 and 5.6e6 < p0[0, 1] < 5.7e6 and o.near_road(p0)[0] and o.builtup(p0)[0]
    print('load_osm OK (osmium GeoJSON sequence, reprojected to EPSG:25832)')


if __name__ == '__main__':
    test_load_osm()
    test_load(); test_route(); args = test_sites(); test_analysis(*args); test_process()
    print('ALL CRASH TESTS PASSED')
