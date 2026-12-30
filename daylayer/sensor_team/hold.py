"""A find keeps the best strength of the last second, carried along with the car's movement. Rules: RULES_HOLD.md"""
import numpy as np
def hold(R, D, DR, T=1., blind=True):
    O = {}
    for s in DR:
        d = D[s]; mem = []                                                    # [place in the world, height in m, list of (time, own strength)]
        for k in range(0, d.n, 3):
            X = [list(x) for x in R[f'{s}/{k}']]; now = d.t[k]; inv = np.linalg.inv(d.pose[k]); C = []
            for m in mem:
                m[1] = [q for q in m[1] if now - q[0] <= T + .05]
                if not m[1]: continue
                p = (inv @ m[0])[:3]
                if p[0] < 2: continue
                u, v, z = d.proj(p); h = d.Kt[1, 1] * 1.72 / max(z, 1.); C.append((max(q[1] for q in m[1]), u, v, h, m))
            C.sort(key=lambda c: -c[0]); new, own = {}, {i: x[0] for i, x in enumerate(X)}; keep = []
            for st, u, v, h, m in C:
                e = [(abs((x[2] + x[4]) / 2 - u) / h, i) for i, x in enumerate(X) if i not in new and .6 < (x[5] - x[3]) / h < 1.6 and abs((x[2] + x[4]) / 2 - u) < .5 * h and abs(x[5] - v) < .4 * h]
                if e: i = min(e)[1]; new[i] = m; X[i][0] = max(X[i][0], st)
                elif blind and 0 < u < 480: X.append([st, 0, u - .2 * h, v - h, u + .2 * h, v]); keep.append(m)
                elif blind: keep.append(m)
            mem = keep
            for i, o in own.items():
                b = X[i]; h = max(b[5] - b[3], 2); w = d.pose[k] @ np.r_[np.asarray(d.lift((b[2] + b[4]) / 2, b[5], d.Kt[1, 1] * 1.72 / h))[:3], 1.]; mem.append([w, (new[i][1] if i in new else []) + [(now, o)]])
            O[f'{s}/{k}'] = sorted(X, reverse=True)
    return O
