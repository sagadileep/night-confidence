"""lens values of the thermal camera, measured on the learning part only: the same person in the label and in the thermal picture.
usage: python geometry.py <fog_night> <found> <lists> <out.json>"""
import sys, json, numpy as np; from fog import *
A = Data(*sys.argv[1:4]); K = [k for k in A.keys if A.when[k] == 'learn' and k in A.D['old'] and k in A.D['rain']]; P = []
for i, k in enumerate(K):
    L = [(np.array([*(RT.T @ (RC @ np.array([((b[0] + b[2]) / 2 - CX) / FC * z, ((b[1] + b[3]) / 2 - CY) / FC * z, z]) + TC - TT))]), (b[3] - b[1]) / FC * z) for b, z, r, o in A.labels(k)[0] if o == 0 and r < 60 and z > 6 and b[0] > 5 and b[2] < W - 5 and b[3] < H - 5]
    F = [x for n in ('old', 'rain') for x in A.D[n][k] if x[0] > .5]
    for j, (q, h) in enumerate(L):
        for x in F:
            b = x[2:]
            if b[0] < 2 or b[2] > TW - 2 or b[3] > TH - 2: continue
            P.append((q[0] / q[2], q[1] / q[2], h / q[2], (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1], i))
P = np.array(P); print(len(K), 'pictures,', len(P), 'possible pairs'); best = None
for f in np.arange(400, 2600, 10.):                      # rough: which lens lets most pairs agree
    ok = abs(np.log(P[:, 5] / (P[:, 2] * f))) < .2; q = P[ok]
    if len(q) < 30: continue
    e = np.round((q[:, 3] - f * q[:, 0]) / 12).astype(int); g = np.round((q[:, 4] - f * q[:, 1]) / 12).astype(int); (c, n), = collections.Counter(zip(e.tolist(), g.tolist())).most_common(1)
    if best is None or n > best[0]: best = (n, f, c[0] * 12., c[1] * 12.); print('  f', f, 'agree', n, 'of', len(q), 'middle', c[0] * 12, c[1] * 12)
n, f, u0, v0 = best; p = np.array([f, u0, v0, 0., 0.])
def ends(p, Q): x, y = Q[:, 0], Q[:, 1]; r = 1 + p[4] * (x * x + y * y); x, y = x * r, y * r; c, s = np.cos(p[3]), np.sin(p[3]); return np.stack([p[0] * (c * x - s * y) + p[1] - Q[:, 3], p[0] * (s * x + c * y) + p[2] - Q[:, 4]], 1)
for t in (30, 20, 14, 10, 8, 8, 8):                      # fine: all pairs that agree
    m = (np.abs(ends(p, P)).max(1) < t) & (abs(np.log(P[:, 5] / (P[:, 2] * p[0]))) < .25); Q = P[m]
    for _ in range(5):
        e = ends(p, Q); J = np.stack([(ends(p + d, Q) - e).ravel() / h for d, h in ((np.eye(5)[i] * h, h) for i, h in enumerate((1., 1., 1., 1e-3, 1e-3)))], 1); w = np.repeat(1 / np.maximum(np.hypot(*e.T), 1.), 2); R = np.diag([0, 0, 0, 1e2, 1e2]); p = p - np.linalg.solve(J.T @ (J * w[:, None]) + R, J.T @ (e.ravel() * w) + R @ p)
e = np.hypot(*ends(p, Q).T); print('pairs used', len(Q), 'from', len(set(Q[:, 6])), 'pictures. f, middle, roll, bend:', np.round(p, 4), 'error in pixels: half below', round(float(np.median(e)), 2), '90 % below', round(float(np.percentile(e, 90)), 2)); print('view', round(2 * np.degrees(np.arctan(320 / p[0])), 1), 'degrees; size found / label', round(float(np.median(Q[:, 5] / (Q[:, 2] * p[0]))), 3))
json.dump([float(v) for v in p], open(sys.argv[4], 'w'))
