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
n, f, u0, v0 = best; p = np.array([f, u0, v0, 0., 0., 0.]); VS = np.array([A.vs(k) for k in K])[P[:, 6].astype(int)]
def ends(p, Q, V): x, y = Q[:, 0], Q[:, 1]; r = 1 + p[4] * (x * x + y * y); x, y = x * r, y * r; c, s = np.cos(p[3]), np.sin(p[3]); return np.stack([p[0] * (c * x - s * y) + p[1] + np.clip(p[5] * V, -70, 70) - Q[:, 3], p[0] * (s * x + c * y) + p[2] - Q[:, 4]], 1)
p[5] = max(np.arange(-.1, .3, .01), key=lambda a: (np.abs(ends(np.r_[p[:5], a], P, VS)).max(1) < 12).sum())
for t in (30, 25, 25, 25, 25, 25, 25, 25):               # fine: height must fit closely, sideways gets less weight the further off
    e = ends(p, P, VS); m = (abs(e[:, 0]) < 1.6 * t) & (abs(e[:, 1]) < .4 * t) & (abs(np.log(P[:, 5] / (P[:, 2] * p[0]))) < .2); Q, V = P[m], VS[m]
    for _ in range(5):
        e = ends(p, Q, V); D = (1., 1., 1., 1e-3, 1e-3, 1e-3); J = np.stack([(ends(p + np.eye(6)[i] * h, Q, V) - e).ravel() / h for i, h in enumerate(D)], 1); w = np.stack([1 / (1 + (e[:, 0] / 10) ** 2) / 12 ** 2, 1 / (1 + (e[:, 1] / 3) ** 2) / 3 ** 2], 1).ravel()
        R = np.diag([0, 0, 0, 1e4, 1e4, 0]); p = p - np.linalg.solve(J.T @ (J * w[:, None]) + R, J.T @ (e.ravel() * w) + R @ p)
e = ends(p, Q, V); print('pairs used', len(Q), 'from', len(set(Q[:, 6])), 'pictures. f, middle, roll, bend, turning:', np.round(p, 4)); print('left over in pixels, half below: sideways', round(float(np.median(abs(e[:, 0]))), 1), 'up/down', round(float(np.median(abs(e[:, 1]))), 1)); print('view', round(2 * np.degrees(np.arctan(320 / p[0])), 1), 'degrees; size found / label', round(float(np.median(Q[:, 5] / (Q[:, 2] * p[0]))), 3))
json.dump([float(v) for v in p], open(sys.argv[4], 'w'))
