"""Second line-of-sight method on synthetic terrain: must agree with method A, and bound C must block under canopy.
    python realroads/tests/test_los_check.py
"""
import os, sys, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import los_check as K
import test_crashes as T

X0, Y0 = T.X0, T.Y0


def terrain_fn(kind):
    def fn(e0, n0, size, route):
        W = size * 1000; x = e0 * 1000 + np.arange(W) + 0.5; y = (n0 + size) * 1000 - np.arange(W) - 0.5
        g = np.zeros((W, W), np.float32); s = g.copy(); corr = np.zeros((W, W), bool)
        if kind == 'crest':
            g += np.clip(8 - ((x - (X0 - 120)) / 75.0) ** 2 * 8, 0, None)[None, :].astype(np.float32); s = g.copy()
        if kind == 'forest':            # forest 20 m tall right of the road west of the crash, canopy closing over the road
            s = g + np.where((x[None, :] < X0 - 60) & (y[:, None] < Y0 + 30) & (y[:, None] > Y0 - 200), 20.0, 0.0).astype(np.float32)
            corr[np.abs(y - Y0) <= 5, :] = True
        ter = K.Checked(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, g, s, corr, surface=s)
        fn.ter = ter
        return ter, dict(local_slope_pct=0.0)
    return fn


def test():
    osm = T.make_osm()
    c = dict(cid='k1', x=X0, y=Y0, year=2023, severity='2')
    for kind in ('flat', 'crest', 'forest'):
        rows = K.check_site(osm, c, None, terrain_fn(kind))
        assert len(rows) == 12, len(rows)
        s = K.summarize(rows)
        assert s['frames_agree_pct'] > 97, (kind, s)
        assert s['first_sight_mean_abs_diff_pct'] is None or s['first_sight_mean_abs_diff_pct'] < 3, (kind, s)
        if kind == 'forest':            # canopy over the road: method A sees under it, bound C does not
            fa = [r['first_a'] for r in rows]; fc = [r['first_c'] for r in rows]
            assert min(fc) <= min(fa) and sum(fc) < sum(fa), (fa, fc)
        print(f"{kind}: frames agree {s['frames_agree_pct']}%, first-sight diff {s['first_sight_mean_abs_diff_pct']}%, "
              f"100 km/h A {s['100']['method_A']['pct']} B {s['100']['method_B_exact']['pct']} C {s['100']['bound_C_trees_over_road']['pct']}")
    # a 1 m wide, 3 m tall wall exactly between samples cannot hide from method B
    ter, _ = terrain_fn('flat')(int(X0 // 1000) - 1, int(Y0 // 1000) - 1, 3, None)
    ter.obst[:, int(round(X0 - 50 - ter.x0))] = 3.0
    A = np.array([[X0 - 200, Y0, 1.1]]); B = np.array([X0, Y0, 1.6])
    assert not K.exact_visible(ter, ter.obst, A, B)[0]
    d = tempfile.mkdtemp(); sites = [dict(c, cid=f'k{i}') for i in range(3)]
    data = K.process(osm, sites, d, None, chunk=2, terrain_fn_for=lambda c: terrain_fn('crest'))
    assert len(data['done']) == 3 and len(data['rows']) == 36
    K.report(K.summarize(data['rows']))
    print('ALL LOS-CHECK TESTS PASSED')


if __name__ == '__main__':
    test()
