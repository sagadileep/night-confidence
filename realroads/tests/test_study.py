"""study1 on synthetic data: speed limits, town-edge flag, network spots, case-control, sensor requirement.
    python realroads/tests/test_study.py
"""
import os, sys, tempfile, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import study as S, crashes as C
import test_crashes as T
from shapely.geometry import box

X0, Y0 = T.X0, T.Y0


def test():
    assert C.parse_maxspeed('70') == (70, False) and C.parse_maxspeed('DE:rural') == (100, False)
    assert C.parse_maxspeed(None) == (100, True) and C.parse_maxspeed('50 mph')[0] == 80 and C.parse_maxspeed('none') == (130, True)
    assert abs(S.need_m(S.sight_safe_kmh(191.2)) - 191.2) < 0.5 and abs(S.sight_safe_kmh(S.need_m(100)) - 100) < 0.5
    base = T.make_osm()
    roads = [(xy, h, '70' if i == 1 else None) for i, (xy, h) in enumerate(base.roads)]
    osm = C.OSM(roads, [box(X0 + 900, Y0 - 300, X0 + 1600, Y0 + 300)])
    # a crest 120 m west of the middle: crashes are put just east of it (hidden from the west), network spots anywhere
    tf = lambda e0, n0, size, r: T.flat_terrain(e0, n0, size, r, crest_at=X0 - 120)
    crashes = [dict(cid=f'2023_{i:05d}', year=2023, x=X0 + i, y=Y0, severity='2') for i in range(0, 40, 2)]
    crashes.append(dict(cid='2023_edge', year=2023, x=X0 + 600, y=Y0, severity='2'))     # approach from the east starts in town
    net = S.network_spots(osm, 30, seed=1)
    assert len(net) == 30 and not osm.builtup(np.array([[c['x'], c['y']] for c in net])).any()
    d = tempfile.mkdtemp()
    C.process(osm, crashes + net, d, None, chunk=10, terrain_fn=tf, town_ok=True, controls=False)
    rows = S.per_site(d)
    edge = [r for r in rows if r['cid'] == '2023_edge'][0]
    assert any(edge['approach_in_town']) and not all(edge['approach_in_town']), edge['approach_in_town']
    mid = [r for r in rows if r['cid'] == '2023_00000'][0]
    assert mid['speed'] == 70 and not mid['imputed'], (mid['speed'], mid['imputed'])
    res = S.analyze(d); S.report(res)
    assert res['crash_sites'] == 21 and res['network_spots'] >= 20
    assert res['warnable']['all_crash_sites']['100']['pct'] < res['warnable']['network_spots']['100']['pct']
    assert res['sensor_requirement_100kmh']['cover']['90pct']['fov_deg'] is not None
    w = S.who_brakes(d)['crash']
    assert abs(w['driver_warned_design']['100']['need_m'] - 191.3) < 0.3
    assert w['driver_warned_design']['100']['pct'] == res['warnable']['all_crash_sites']['100']['pct']
    assert w['driver_warned_design']['100']['pct'] <= w['driver_warned_hard']['100']['pct'] <= w['automatic_dry']['100']['pct']
    print('ALL STUDY TESTS PASSED')


if __name__ == '__main__':
    test()
