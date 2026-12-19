"""Line of sight on real roads: how far ahead can a driver see a pedestrian at the road edge?

Inputs (all metric, UTM 32N like the NRW height models):
  ground   DGM1: bare-earth height, 1 m grid
  surface  DOM1: first-return surface incl. trees and buildings, 1 m grid
  corridor True where a road is (OSM roads buffered): there the surface is taken as ground, because the
           laser surface over a road is often the tree canopy ABOVE it, which does not block a driver underneath.
A pedestrian stands at the road edge; the car approaches along its lane. For every car position (every 0.65 m,
one frame at 70 km/h) we test the sight line from the driver's eye (1.1 m above ground) to the pedestrian's head
(1.6 m) and hip (1.0 m). Blocked if the obstacle surface rises above the line anywhere along it (tolerance 0.3 m;
3 m at each end are skipped: the car's own bonnet, the pedestrian's own spot).
Output per pedestrian: car position along the approach, straight-line distance, bearing from the car's heading,
and sight (0/1), in the same form as the simulator's line-of-sight log, so the same analysis applies.
"""
import math
import numpy as np

EYE, HEAD, HIP = 1.1, 1.6, 1.0
LANE, PED_OFF = 1.75, 3.75          # car: centre of the right lane; pedestrian: just outside the lane edge
CAR_STEP, LOS_STEP, END_SKIP, TOL = 0.65, 0.5, 3.0, 0.3


class Terrain:
    def __init__(self, x0, y0, ground, surface, corridor, res=1.0):
        """x0, y0: coordinates of the CENTRE of cell [row 0, col 0]; rows go south (y decreases), cols go east."""
        self.x0, self.y0, self.res = x0, y0, res
        self.ground = ground.astype(np.float32)
        obst = np.where(corridor, ground, np.maximum(surface, ground))
        self.obst = np.nan_to_num(obst.astype(np.float32), nan=-1e4)
        self.ground = np.nan_to_num(self.ground, nan=0.0)

    def _sample(self, arr, x, y):
        c = (x - self.x0) / self.res; r = (self.y0 - y) / self.res
        c0 = np.clip(np.floor(c).astype(np.int64), 0, arr.shape[1] - 2); r0 = np.clip(np.floor(r).astype(np.int64), 0, arr.shape[0] - 2)
        fc = np.clip(c - c0, 0, 1); fr = np.clip(r - r0, 0, 1)
        return ((arr[r0, c0] * (1 - fc) + arr[r0, c0 + 1] * fc) * (1 - fr) +
                (arr[r0 + 1, c0] * (1 - fc) + arr[r0 + 1, c0 + 1] * fc) * fr)

    def ground_at(self, x, y): return self._sample(self.ground, x, y)

    def _nearest(self, arr, x, y):      # obstacles: nearest cell, so a forest edge does not leak into the road
        c = np.clip(np.round((x - self.x0) / self.res).astype(np.int64), 0, arr.shape[1] - 1)
        r = np.clip(np.round((self.y0 - y) / self.res).astype(np.int64), 0, arr.shape[0] - 1)
        return arr[r, c]

    def inside(self, x, y, margin=5):
        c = (x - self.x0) / self.res; r = (self.y0 - y) / self.res
        return (c > margin) & (r > margin) & (c < self.ground.shape[1] - margin) & (r < self.ground.shape[0] - margin)

    def visible(self, A, B):
        """A: (K,3) eye points, B: (3,) target. Returns (K,) bool."""
        d = np.linalg.norm(B[None, :] - A, axis=1)
        n = int(max(2, math.ceil(d.max() / LOS_STEP)))
        t = np.linspace(0, 1, n)[None, :]
        X = A[:, 0:1] + (B[0] - A[:, 0:1]) * t; Y = A[:, 1:2] + (B[1] - A[:, 1:2]) * t; Z = A[:, 2:3] + (B[2] - A[:, 2:3]) * t
        along = t * d[:, None]
        use = (along > END_SKIP) & (along < d[:, None] - END_SKIP)
        blocked = (self._nearest(self.obst, X, Y) > Z + TOL) & use
        return ~blocked.any(axis=1)


def resample(poly, step=1.0):
    """polyline (N,2) -> points every `step` m, plus unit headings."""
    seg = np.diff(poly, axis=0); L = np.hypot(seg[:, 0], seg[:, 1]); keep = L > 1e-6
    poly = np.vstack([poly[:1], poly[1:][keep]]); seg = np.diff(poly, axis=0); L = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0], np.cumsum(L)])
    q = np.arange(0, s[-1], step)
    P = np.stack([np.interp(q, s, poly[:, 0]), np.interp(q, s, poly[:, 1])], 1)
    G = np.gradient(P, axis=0); G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-12
    return P, G, q


def pedestrian_case(ter, P, G, s_ped, side, approach=450.0):
    """Car approaches a pedestrian standing at route distance s_ped (m), side +1 right / -1 left of the driving direction."""
    i_p = int(round(s_ped))
    right = lambda g: np.stack([g[..., 1], -g[..., 0]], -1)            # x east, y north: right of heading (gx, gy) is (gy, -gx)
    ped_xy = P[i_p] + side * PED_OFF * right(G[i_p])
    gp = ter.ground_at(ped_xy[0:1], ped_xy[1:2])[0]
    s_car = np.arange(max(0.0, s_ped - approach), s_ped - 1.0, CAR_STEP)
    idx = np.clip(np.round(s_car).astype(int), 0, len(P) - 1)
    car_xy = P[idx] + LANE * right(G[idx])
    gc = ter.ground_at(car_xy[:, 0], car_xy[:, 1])
    eye = np.column_stack([car_xy, gc + EYE])
    v_head = ter.visible(eye, np.array([ped_xy[0], ped_xy[1], gp + HEAD]))
    v_hip = ter.visible(eye, np.array([ped_xy[0], ped_xy[1], gp + HIP]))
    vec = ped_xy[None, :] - car_xy
    dist = np.sqrt((vec ** 2).sum(1) + (gp + 1.3 - gc - EYE) ** 2)
    hd = G[idx]
    bearing = np.degrees(np.arctan2(vec[:, 0] * hd[:, 1] - vec[:, 1] * hd[:, 0], vec[:, 0] * hd[:, 0] + vec[:, 1] * hd[:, 1]))
    return dict(car=(s_car - s_car[0]).astype(np.float32), dist=dist.astype(np.float32), bearing=bearing.astype(np.float32),
                sight=(v_head | v_hip).astype(np.int8), ped_xy=ped_xy)


def sight_distance(case, half_fov=40.0):
    """longest distance at which the pedestrian is in sight and within the forward view (None if never)."""
    vis = (case['sight'] == 1) & (np.abs(case['bearing']) <= half_fov)
    return float(case['dist'][vis].max()) if vis.any() else None
