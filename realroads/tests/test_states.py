"""Multi-state: 2 km GeoTIFF tiles, XYZ zips, UTM 33 crash coordinates, state crash filter.
    python realroads/tests/test_states.py
"""
import io, os, sys, tempfile, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import states as ST, crashes as C
import test_crashes as T


def test_mosaic():
    import rasterio
    from rasterio.transform import from_origin
    d = tempfile.mkdtemp(); src = os.path.join(d, 'src'); os.makedirs(src)
    # Sachsen-like: 2 km GeoTIFF tiles; height = x/1000 + y/10000 so every cell is checkable
    for ek in (400, 402):
        for nk in (5650, 5652):
            x = ek * 1000 + np.arange(2000) + 0.5; y = (nk + 2) * 1000 - np.arange(2000) - 0.5
            z = (x[None, :] / 1000 + y[:, None] / 10000).astype(np.float32)
            with rasterio.open(os.path.join(src, f'dgm1_33_{ek}_{nk}_2_sn.tif'), 'w', driver='GTiff', height=2000, width=2000, count=1,
                               dtype='float32', crs='EPSG:25833', transform=from_origin(ek * 1000, (nk + 2) * 1000, 1, 1)) as f:
                f.write(z, 1)
    s = dict(ST.get('SN'), dgm1='file://' + src + '/dgm1_{zone}_{e}_{n}_2_sn.tif', dom1='file://' + src + '/dgm1_{zone}_{e}_{n}_2_sn.tif')
    A = ST.mosaic(s, 'dgm1', 401, 5651, 2, os.path.join(d, 'cache'))
    xs = 401000 + np.arange(2000) + 0.5; ys = 5653000 - np.arange(2000) - 0.5
    assert np.allclose(A, xs[None, :] / 1000 + ys[:, None] / 10000, atol=1e-3), 'GeoTIFF mosaic misplaced'
    # XYZ zip, 1 km tiles, points at cell centres
    s2 = dict(ST.get('TH'))
    for ek in (400, 401):
        for nk in (5650, 5651):
            xx, yy = np.meshgrid(ek * 1000 + np.arange(1000) + 0.5, nk * 1000 + np.arange(1000) + 0.5)
            txt = '\n'.join(f'{a} {b} {a / 1000 + b / 10000:.4f}' for a, b in zip(xx.ravel()[::1], yy.ravel()[::1]))
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w') as z: z.writestr('t.xyz', txt)
            open(os.path.join(src, f'dgm1_{ek}_{nk}.zip'), 'wb').write(buf.getvalue())
    s2['dgm1'] = s2['dom1'] = 'file://' + src + '/dgm1_{e}_{n}.zip'
    B = ST.mosaic(s2, 'dgm1', 400, 5650, 2, os.path.join(d, 'c2'))
    xs = 400000 + np.arange(2000) + 0.5; ys = 5652000 - np.arange(2000) - 0.5
    assert np.allclose(B, xs[None, :] / 1000 + ys[:, None] / 10000, atol=1e-3), 'XYZ mosaic misplaced'
    print('state mosaics OK (2 km GeoTIFF in UTM 33, 1 km XYZ zip)')


def test_crash_filter():
    d = tempfile.mkdtemp(); p = os.path.join(d, 'a.zip')
    T.atlas_zip(p, [('14', 2023, 2, 1, 800000.0, 5650000.0), ('05', 2023, 2, 1, 400000.0, 5650000.0)])
    C.STATE = ST.get('SN')
    cs, f = C.load_crashes([p], {2023})
    from pyproj import Transformer
    x, y = Transformer.from_crs('EPSG:25832', 'EPSG:25833', always_xy=True).transform(800000.0, 5650000.0)
    assert len(cs) == 1 and abs(cs[0]['x'] - x) < 0.01 and abs(cs[0]['y'] - y) < 0.01, cs
    C.STATE = ST.get('NW')
    ST.STATES['XX'] = dict(name='X', uland='99', epsg=25832, geofabrik='x', tile_km=1)
    try: C.set_state('XX'); raise AssertionError('should stop: addresses missing')
    except RuntimeError as e: assert 'not filled in' in str(e)
    for k in ('NI', 'SN', 'TH'): C.set_state(k)
    assert ST.tile_urls(ST.get('SN'), 'dgm1', 401, 5651, 1)[0][0].endswith('/dgm1_33400_5650_2_sn_tiff.zip')
    assert ST.tile_urls(ST.get('TH'), 'dom1', 642, 5650, 1)[0][0].endswith('/dom1_642_5650_1_th_2014-2019.zip')
    C.STATE = ST.get('NW')
    print('state crash filter + UTM 33 transform OK; unready state stops clearly')


def test_index_and_selftest():
    import json, rasterio
    from rasterio.transform import from_origin
    d = tempfile.mkdtemp()
    for prod, add in (('dgm1', 0.0), ('dom1', 0.1)):
        feats = []
        for yr, h in ((2016, 5.0), (2022, 50.0)):                    # two flights of the same square: the newer one must win
            f = f'{d}/{prod}_32_500_5800_1_ni_{yr}.tif'
            with rasterio.open(f, 'w', driver='GTiff', height=1000, width=1000, count=1, dtype='float32', crs='EPSG:25832',
                               transform=from_origin(500000, 5801000, 1, 1), nodata=-9999) as o: o.write(np.full((1000, 1000), h + add, np.float32), 1)
            feats.append(dict(type='Feature', properties={'tile_id': '325005800', prod: 'https://x.y' + f}, geometry=None))
        json.dump(dict(type='FeatureCollection', features=feats), open(f'{d}/{prod}.geojson', 'w'))
    s = dict(ST.get('NI'), code='NItest', dgm1_index=f'file://{d}/dgm1.geojson', dom1_index=f'file://{d}/dom1.geojson')
    real = ST.fetch; ST.fetch = lambda u, tries=6: real(u.replace('https://x.y', 'file://'), tries)
    try:
        A = ST.mosaic(s, 'dgm1', 500, 5800, 2, f'{d}/c')
        assert (A[1000:, :1000] == 50).all() and np.isnan(A[:1000]).all() and np.isnan(A[1000:, 1000:]).all()
        ST.selftest(s, [(500500.0, 5800500.0)], f'{d}/c')
        try: ST.selftest(s, [(509500.0, 5800500.0)], f'{d}/c'); raise AssertionError('should stop')
        except RuntimeError as e: assert 'does not look right' in str(e)
    finally: ST.fetch = real
    zb = io.BytesIO()                                                # zipped GeoTIFF as in Sachsen
    with zipfile.ZipFile(zb, 'w') as z: z.write(f'{d}/dgm1_32_500_5800_1_ni_2022.tif', 'a.tif'); z.writestr('a.csv', 'meta')
    a, left, up = ST._grid(*ST._unpack(zb.getvalue())); assert a.shape == (1000, 1000) and left == 500000 and up == 5801000
    try: ST._unpack(b'<!DOCTYPE html>'); raise AssertionError
    except RuntimeError: pass
    print('tile list, newest flight, missing tiles, self-test, zipped GeoTIFF OK')


if __name__ == '__main__':
    test_index_and_selftest(); test_mosaic(); test_crash_filter(); print('ALL STATE TESTS PASSED')
