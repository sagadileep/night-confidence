"""Hand-checkable tests of the real-road line-of-sight method on artificial terrain.  python realroads/tests/test_los_real.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import los_real as L

N = 2000
xs = np.arange(N) + 0.5; X, Y = np.meshgrid(xs, N - 0.5 - np.arange(N))     # cell centres, row 0 = north
def corridor_of(P, half=6.0):
    m = np.zeros((N, N), bool)
    for x, y in P[::2]:
        c, r = int(x), int(N - 1 - y); m[max(0, r - 7):r + 8, max(0, c - 7):c + 8] |= (np.hypot(X[max(0, r - 7):r + 8, max(0, c - 7):c + 8] - x, Y[max(0, r - 7):r + 8, max(0, c - 7):c + 8] - y) <= half)
    return m
ok = True
def check(name, cond, detail):
    global ok; ok &= bool(cond); print(('PASS ' if cond else 'FAIL ') + name + ': ' + detail)

# 1. flat, straight: always in sight
P, G, q = L.resample(np.array([[100, 1000], [1900, 1000.]]))
ter = L.Terrain(0.5, N - 0.5, np.zeros((N, N)), np.zeros((N, N)), corridor_of(P))
c = L.pedestrian_case(ter, P, G, 800, +1)
check('flat straight road', c['sight'].all() and abs(L.sight_distance(c) - 450) < 2, f"sight distance {L.sight_distance(c):.0f} m (expect ~450, the full approach)")

# 2. hill crest: ground bump 6 m high, 80 m wide, between car and pedestrian; ped at x=900, crest at x=700
ground = 6.0 * np.exp(-((X - 700) / 80.0) ** 2)
ter = L.Terrain(0.5, N - 0.5, ground, ground, corridor_of(P))
c = L.pedestrian_case(ter, P, G, 800, +1)          # P starts at x=100, so s=800 -> x=900
sd = L.sight_distance(c)
# brute-force expectation: eye at 1.1 m over the bump, target 1.0-1.6 m; first visible car position along the road
def vis_brute(xc):
    for zt in (1.6, 1.0):
        za = 6 * math.exp(-((xc - 700) / 80) ** 2) + 1.1; zb = 6 * math.exp(-((900 - 700) / 80) ** 2) + zt
        xx = np.linspace(xc + 3, 900 - 3, 2000); line = za + (zb - za) * (xx - xc) / (900 - xc)
        if (6 * np.exp(-((xx - 700) / 80) ** 2) <= line + 0.3).all(): return True
    return False
xb = next(x for x in np.arange(450, 900, 0.65) if vis_brute(x)); expect = math.hypot(900 - xb, 2.0)
check('hill crest', abs(sd - expect) < 3, f"sight distance {sd:.0f} m, brute force {expect:.0f} m")

# 3. right-hand curve (R = 300 m) through forest (surface +20 m off the road corridor)
R, cx, cy = 300.0, 1000.0, 700.0
ang = np.linspace(math.pi / 2 + 0.2, -math.pi / 2, 3000)            # clockwise = turning right
P, G, q = L.resample(np.column_stack([cx + R * np.cos(ang), cy + R * np.sin(ang)]))
corr = corridor_of(P, 6.0)
ter = L.Terrain(0.5, N - 0.5, np.zeros((N, N)), np.where(corr, 0.0, 20.0), corr)
c = L.pedestrian_case(ter, P, G, 700, +1)                            # pedestrian on the inside of the bend
sd = L.sight_distance(c)
# exact geometry: car at radius R-1.75, pedestrian at R-3.75; chord must stay within radius >= R-6 (inner corridor edge)
rc, rp, rmin = R - 1.75, R - 3.75, R - 5.5   # the 1 m grid puts the forest edge at ~R-5.5 (whole cells)
best = 0
for th in np.linspace(0.001, 1.5, 15000):                            # angle between car and pedestrian, seen from the centre
    A = np.array([rc, 0.0]); B = np.array([rp * math.cos(th), rp * math.sin(th)])
    t = np.clip(-A @ (B - A) / ((B - A) @ (B - A)), 0, 1); dmin = np.linalg.norm(A + t * (B - A))
    if dmin >= rmin: best = np.linalg.norm(B - A)
check('curve through forest', abs(sd - best) < 0.08 * best, f"sight distance {sd:.0f} m, exact geometry {best:.0f} m")
check('bearing on the bend', np.abs(c['bearing'][c['sight'] == 1]).max() > 3, f"max bearing while in sight {np.abs(c['bearing'][c['sight'] == 1]).max():.1f} deg")

# 4. tree canopy over a straight road (laser surface +15 m everywhere, also above the road)
P, G, q = L.resample(np.array([[100, 1000], [1900, 1000.]]))
corr = corridor_of(P)
c_fix = L.pedestrian_case(L.Terrain(0.5, N - 0.5, np.zeros((N, N)), np.full((N, N), 15.0), corr), P, G, 800, +1)
c_raw = L.pedestrian_case(L.Terrain(0.5, N - 0.5, np.zeros((N, N)), np.full((N, N), 15.0), np.zeros((N, N), bool)), P, G, 800, +1)
check('canopy over the road ignored inside the corridor', c_fix['sight'].all() and c_raw['sight'].mean() < 0.05,
      f"with corridor: {c_fix['sight'].mean():.0%} in sight; without corridor handling: {c_raw['sight'].mean():.0%}")
print('ALL PASS' if ok else 'SOME TESTS FAILED')
sys.exit(0 if ok else 1)
