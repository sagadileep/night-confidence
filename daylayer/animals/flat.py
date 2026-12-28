"""paint lies flat, an animal stands up. When we come closer, both change their shape in the picture in different ways.
The present picture is compared with an earlier one twice: once as if the find lay on the road, once as if it stood there. numpy and OpenCV only"""
import numpy as np, cv2
UP, SEEK, EDGE = 4, 3, 2      # finer than the pixels; how far the place may be off (pixels); edge around the find (pixels)
def rays(d, u, v):
    K, L = d.Kt, d.Lt; q = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1); return q @ L[:3, :3], -L[:3, :3].T @ L[:3, 3]
def compare(d, k, b, k0, th, th0, ground=-1.75):
    """how well the find b in picture k agrees with picture k0, (as flat, as standing), or None. 1 = the same"""
    x0, y0, x1, y1 = b[0] - EDGE, b[1] - EDGE, b[2] + EDGE, b[3] + EDGE; n, m = int((x1 - x0) * UP), int((y1 - y0) * UP); s = SEEK * UP
    if n < 12 or m < 12 or n > 600 or m > 600: return None
    u, v = np.meshgrid(x0 + (np.arange(-s, n + s) + .5) / UP, y0 + (np.arange(-s, m + s) + .5) / UP); r, c = rays(d, u, v); rb, _ = rays(d, np.array([(b[0] + b[2]) / 2]), np.array([b[3]])); rb = rb[0]
    if rb[2] > -.015: return None
    X = c + rb * (ground - c[2]) / rb[2]; T = np.linalg.inv(d.pose[k0]) @ d.pose[k]; now = cv2.remap(th, (u - .0).astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)[s:s + m, s:s + n]
    if now.std() < 2: return None
    out = []
    for flat in (True, False):
        with np.errstate(divide='ignore', invalid='ignore'): t = (ground - c[2]) / np.minimum(r[..., 2], -1e-3) if flat else np.where(r[..., 2] * (X[0] - c[0]) / r[..., 0] + c[2] < ground, (ground - c[2]) / np.minimum(r[..., 2], -1e-3), (X[0] - c[0]) / r[..., 0])      # what is in front of its feet is road in both cases
        P = (c + r * np.clip(t, 0, 500)[..., None]) @ T[:3, :3].T + T[:3, 3]; q = P @ d.Lt[:3, :3].T + d.Lt[:3, 3]; z = np.maximum(q[..., 2], .1); a = cv2.remap(th0, (q[..., 0] / z * d.Kt[0, 0] + d.Kt[0, 2]).astype(np.float32), (q[..., 1] / z * d.Kt[1, 1] + d.Kt[1, 2]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(float(cv2.matchTemplate(a.astype(np.float32), now.astype(np.float32), cv2.TM_CCOEFF_NORMED).max()))
    return out


AT, FAR_BACK = (1.25, 1.5, 1.9), 60      # compared with pictures from this many times farther away; pictures kept
def foot(d, b, ground=-1.75):
    r, c = rays(d, np.array([(b[0] + b[2]) / 2]), np.array([float(b[3])])); r = r[0]; return None if r[2] > -.015 else c + r * (ground - c[2]) / r[2]
def looks(d, k, b, pics, ground=-1.75):
    """the find against earlier pictures. -> list of (height in pixels, how much nearer now, flat minus standing)"""
    X = foot(d, b, ground)
    if X is None: return []
    W = d.pose[k] @ np.append(X, 1); K = [j for j in pics if j < k]; Z = {j: float((np.linalg.inv(d.pose[j]) @ W)[0]) / X[0] for j in K}; O, used = [], set()
    for r in AT:
        J = [j for j in K if abs(np.log(Z[j] / r)) < .12] if K and X[0] > 0 and all(Z[j] > 0 for j in K) else [j for j in K if Z[j] > 0 and abs(np.log(Z[j] / r)) < .12]
        if not J: continue
        j = min(J, key=lambda j: abs(np.log(Z[j] / r)))
        if j in used: continue
        used.add(j); c = compare(d, k, b, j, pics[k], pics[j], ground)
        if c: O.append((b[3] - b[1], Z[j], c[0] - c[1]))
    return O


# set by flat_try.py on 315 real road patches and 417 animals set in upright, 30 drives, never the ones of an exam
W, SMALL, PROOF, KEEP, SOON = (9.063, 2.389, -5.713, .404, .137), 5., 2., .975, 5.      # weights; smaller finds (pixels) say nothing; this much is a proof; how fast it fades; closer than this (seconds) nobody waits for a proof
def step(e, d, k, b, pics):
    """e: what has been collected so far, below zero = stands. -> the new value"""
    if b[3] - b[1] < SMALL: return e
    L = looks(d, k, b, pics)
    if not L: return e
    q = []
    for h, r, x in L: h = min(max(h, 6.), 30.); q.append(np.clip(x * (W[0] + W[1] * np.log(h / 10) + W[2] * (r - 1)) + W[3] * (r - 1) + W[4], -2, 2))
    return float(np.clip(KEEP * e + .5 * np.mean(q), -8, 2))
