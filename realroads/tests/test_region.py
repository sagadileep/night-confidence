"""Offline test of region.py: tile names, tile mosaic, route building, corridor, cases round trip, analysis.  python realroads/tests/test_region.py"""
import os, sys, tempfile, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', '..', 'carla_sim'))
import region as RG, los_real as L
ok = True
def check(name, cond, detail=''):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + (': ' + detail if detail else ''))

# 1. tile names
m = RG.TILE_RE.search('dgm1_32_294_5628_1_nw_2021.tif'); check('tile name parse', m and m.groups() == ('294', '5628'))
m = RG.TILE_RE.search('dom1_32294_5628_1_nw_2022.tif'); check('tile name parse (no underscore)', m and m.groups() == ('294', '5628'))

# 2. mosaic from two synthetic 1 km GeoTIFF tiles (east 300 and 301, north 5600), value = east km
import rasterio
from rasterio.transform import from_origin
tmp = tempfile.mkdtemp(); idx = {}
for ek in (300, 301):
    f = os.path.join(tmp, f'dgm1_32_{ek}_5600_1_nw_2021.tif')
    with rasterio.open(f, 'w', driver='GTiff', height=1000, width=1000, count=1, dtype='float32', crs='EPSG:25832',
                       transform=from_origin(ek * 1000, 5601000, 1, 1)) as dst:
        a = np.full((1000, 1000), float(ek), np.float32); a[0, 0] = -1; dst.write(a, 1)   # marker in the north-west corner
    idx[(ek, 5600)] = 'https://x/' + os.path.basename(f)
RG.tile_index = lambda product: idx
A = RG.mosaic('dgm1', 300, 5600, 2, tmp)
check('mosaic placement', A[1000, 0] == -1 and A[1000, 1000] == -1 and A[1500, 500] == 300 and A[1500, 1500] == 301 and np.isnan(A[:1000]).all(),
      'tiles fill the southern 1 km (rows 1000-1999), NW corner markers in place, the missing northern row stays NaN')

# 3. routes: a long road with a junction where a side road branches at 90 deg, and a sharp 120 deg corner further on
edges = [(np.array([[0, 0], [400, 0]]), dict(u=1, v=2, rural=True)),
         (np.array([[400, 0], [800, 30]]), dict(u=2, v=3, rural=True)),          # gentle continuation
         (np.array([[400, 0], [400, 500]]), dict(u=2, v=4, rural=True)),         # side road, 90 deg
         (np.array([[800, 30], [1100, 60]]), dict(u=3, v=5, rural=True)),
         (np.array([[1100, 60], [950, 320]]), dict(u=5, v=6, rural=True)),       # 120 deg corner: route must stop
         (np.array([[0, 0], [-300, 0]]), dict(u=1, v=7, rural=False))]           # built-up: not used
routes = RG.build_routes(edges, min_len=500)
lens = sorted(round(float(np.hypot(*np.diff(r, axis=0).T).sum())) for r in routes)
main_ok = any(abs(l - (400 + math.hypot(400, 30) + math.hypot(300, 30))) < 2 for l in lens)
check('route follows the road through the junction, stops at sharp corner', main_ok, f'route lengths {lens}')

# 4. corridor raster: a road along y = 5600.5 km should be marked within 5 m
cm = RG.corridor_mask([(np.array([[300000, 5600500], [302000, 5600500]]), {})], 300, 5600, 2, half=5.0)
check('corridor raster', cm[1499, 1000] and cm[1495, 1000] and not cm[1490, 1000], 'row 1499 = 500.5 m from south edge')

# 5. cases on flat terrain with a 20 m forest off-corridor, save/load, analysis
N = 3000
ground = np.zeros((N, N), np.float32); road = np.array([[200, 1500], [2800, 1500]], float)
corr = RG.corridor_mask([(road + [300000, 5600000], {})], 300, 5600, 3, half=5.0)
ter = L.Terrain(300000.5, 5603000 - 0.5, ground, np.where(corr, 0, 20).astype(np.float32), corr)
cases, meta = RG.region_cases(ter, [road + [300000, 5600000]], 'test', spacing=60)
# a village of 10 buildings at x = 1500-1590 m (3+ buildings within 100 m from about x = 1450 to 1640): pedestrians
# standing there, or whose 450 m approach passes there, must be left out
village = np.array([[301500 + k * 10, 5601510] for k in range(10)], float)
cv, mv = RG.region_cases(ter, [road + [300000, 5600000]], 'test', spacing=60, bxy=village)
xs = np.array([m['x'] for m in mv])
check('villages left out (spot and approach)', len(cv) < len(cases) and not ((xs > 1460 + 300000) & (xs < 1630 + 300000 + 450)).any(),
      f'{len(cases)} pedestrians without village, {len(cv)} with it')
# settlement-land rule: a town from x = 1450 to 1650 m; a lone farm (3 buildings) elsewhere must NOT cut the road
town = lambda P: (P[:, 0] > 301450) & (P[:, 0] < 301650)
farm = np.array([[300900 + k * 8, 5601512] for k in range(3)], float)
ct, mt = RG.region_cases(ter, [road + [300000, 5600000]], 'test', spacing=60, bxy=farm, builtup=town)
xt = np.array([m['x'] for m in mt]) - 300000
check('town rule: town and its approach out, lone farm kept', not ((xt > 1450) & (xt < 2100)).any() and ((xt > 850) & (xt < 1000)).any(),
      f'{len(ct)} pedestrians; around the farm at x~900: {sorted(int(x) for x in xt if 800 < x < 1100)}')
p = os.path.join(tmp, 'cases.npz'); RG.save_cases(p, cases, meta); back = RG.load_cases(p)
check('cases round trip', len(back) == len(cases) > 20 and np.allclose(back[3]['los']['dist'], cases[3]['dist'], atol=0.3),
      f'{len(cases)} pedestrians, {os.path.getsize(p) / 1e3:.0f} kB')
import analyze_run as AR
res = AR.analyze(back, draws=20, boot=50, measured=False)
c100 = res['sources']['ceiling']['100']['pct']
check('analysis on a straight forest road', c100 > 95, f'line-of-sight limit at 100 km/h: {c100}% (straight road: everyone in sight far enough)')
print('ALL PASS' if ok else 'SOME TESTS FAILED'); sys.exit(0 if ok else 1)
