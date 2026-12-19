"""Point-cloud obstacles on synthetic data: sees under an open canopy, a roadside hedge blocks, a car on the road does not.
    python realroads/tests/test_pointcloud.py
"""
import os, sys, tempfile
import numpy as np, laspy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import pointcloud as PC
import test_crashes as T
import region as RG

X0, Y0 = T.X0, T.Y0


def write_laz(path, x, y, z, cls):
    h = laspy.LasHeader(point_format=1, version='1.2'); h.scales = [0.01] * 3; h.offsets = [x.min(), y.min(), 0]
    las = laspy.LasData(h); las.x, las.y, las.z = x, y, z; las.classification = cls.astype(np.uint8); las.write(path)


def scene(e0, n0, size, d, hedge):
    """flat ground; tree crowns 8-14 m over the whole road west of the crash, ground visible below; optional hedge at the verge"""
    rng = np.random.default_rng(0); files = []
    for ek in range(e0, e0 + size):
        for nk in range(n0, n0 + size):
            n = 200_000
            x = ek * 1000 + rng.random(n) * 1000; y = nk * 1000 + rng.random(n) * 1000
            bx0, bx1 = max(ek * 1000, X0 - 420), min((ek + 1) * 1000, X0); by0, by1 = max(nk * 1000, Y0 - 15), min((nk + 1) * 1000, Y0 + 15)
            if bx1 > bx0 and by1 > by0:                       # 10 points per m2 around the road (real data: 4-10, more in forest)
                m = int((bx1 - bx0) * (by1 - by0) * 10)
                x = np.concatenate([x, bx0 + rng.random(m) * (bx1 - bx0)]); y = np.concatenate([y, by0 + rng.random(m) * (by1 - by0)])
            n = len(x); z = np.zeros(n); cls = np.full(n, 2)
            crown = (np.abs(y - Y0) < 12) & (x < X0 - 40) & (x > X0 - 400)
            cz = crown & (rng.random(n) < 0.5); z[cz] = 8 + 6 * rng.random(cz.sum()); cls[cz] = 5
            car = (np.abs(y - (Y0 + 1.75)) < 1) & (np.abs(x - (X0 - 150)) < 2); z[car] = 1.5; cls[car] = 1     # a car in the lane
            if hedge:
                hd = (y < Y0 - 4.5) & (y > Y0 - 6.5) & (x < X0 - 20) & (x > X0 - 300); z[hd] = 2.0; cls[hd] = 4
            f = os.path.join(d, f'3dm_32_{ek}_{nk}_1_nw.laz'); write_laz(f, x, y, z, cls); files.append(f)
    return files


def terrain_fn(osm, hedge, d):
    def fn(e0, n0, size, route):
        W = size * 1000; g = np.zeros((W, W), np.float32)
        x = e0 * 1000 + np.arange(W) + 0.5; y = (n0 + size) * 1000 - np.arange(W) - 0.5
        crown = (np.abs(y[:, None] - Y0) < 12) & (x[None, :] < X0 - 40) & (x[None, :] > X0 - 400)
        dom = np.where(crown, 14.0, 0.0).astype(np.float32)
        if hedge: dom = np.where((y[:, None] < Y0 - 4.5) & (y[:, None] > Y0 - 6.5) & (x[None, :] < X0 - 20) & (x[None, :] > X0 - 300) & ~crown, 2.0, dom).astype(np.float32)
        files = scene(e0, n0, size, d, hedge)
        ways = [(r[0], {}) for r in osm.roads]
        obst_d, st = PC.obstacle_grid(files, e0, n0, size, g, dom, RG.corridor_mask(ways, e0, n0, size, half=PC.CARRIAGEWAY))
        fn.stats = st
        ter = PC.Three(e0 * 1000 + 0.5, (n0 + size) * 1000 - 0.5, g, dom, RG.corridor_mask(ways, e0, n0, size), surface=dom, obst_d=obst_d)
        fn.ter = ter
        return ter, {}
    return fn


def test():
    osm = T.make_osm(); c = dict(cid='pc1', x=X0, y=Y0, year=2023, severity='2')
    for hedge in (False, True):
        d = tempfile.mkdtemp(); fn = terrain_fn(osm, hedge, d)
        rows, _ = PC.check_site(osm, c, None, None, terrain_fn=fn)
        crash = [r for r in rows if r['kind'] == 'crash']
        # eastbound cars come from the west, through the tree tunnel; person on the right (south) side = behind the hedge
        route, _ = PC.C.route_through(osm, X0, Y0); d_east = 0 if route[-1, 0] > route[0, 0] else 1
        eb = [r for r in crash if r['direction'] == d_east]
        south = [r for r in eb if r['side'] == 1]          # right of an eastbound car = south
        print(f"hedge={hedge}: eastbound first sight A/C/D:", [(round(r['first_a']), round(r['first_c']), round(r['first_d'])) for r in eb], fn.stats)
        assert all(r['first_a'] > 440 for r in eb)                       # A: sees under every canopy, ignores the verge
        assert all(r['first_c'] < 400 for r in eb)                       # C: the tunnel blocks
        if not hedge: assert all(r['first_d'] > 440 for r in eb)         # D: ground seen below the crowns, car ignored -> open
        else:                                                            # the grid itself: hedge 2 m, crowns open below, car removed
            ter = fn.ter; col = lambda x: int(round(x - ter.x0)); row = lambda y: int(round(ter.y0 - y))
            hedge_cells = ter.obst_d[row(Y0 - 5.5), col(X0 - 250):col(X0 - 30)]
            assert (hedge_cells > 1.5).mean() > 0.9, hedge_cells[:20]
            under = ter.obst_d[row(Y0 + 8), col(X0 - 380):col(X0 - 60)]
            assert (under < 0.5).mean() > 0.9, under[:20]                    # crowns 8-14 m with ground below: open
            assert ter.obst_d[row(Y0 + 1.75), col(X0 - 150)] < 0.5            # the parked car is not an obstacle
            assert ter.obst_c[row(Y0 + 8), col(X0 - 200)] > 10                # bound C: the crown blocks
    print('ALL POINT-CLOUD TESTS PASSED')


if __name__ == '__main__':
    test()
