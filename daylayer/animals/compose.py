"""warm animals set into night heat pictures. compose() is also used by the exam, with real heat pictures of animals instead of outlines"""
import numpy as np, cv2
F, CX, CY, CAM = 439., 215.6, 197.9, 1.6            # the heat camera of the drives; how high it sits

def heat(M, G, g):
    """outline (0-255) and light on it -> how warm each place looks, 0-1"""
    h, w = M.shape; d = cv2.distanceTransform((M > 127).astype(np.uint8), cv2.DIST_L2, 5); d = np.clip(d / max(d.max(), 1), 0, 1); n = cv2.resize(g.normal(0, 1, (7, 9)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC); y = np.linspace(0, 1, h)[:, None]
    t = .74 + g.uniform(-.5, .25) * d + g.uniform(0, .22) * n + g.uniform(-.3, .3) * (y - .5) + g.uniform(0, .9) * (cv2.GaussianBlur(G, (0, 0), 2.5) / 255. - .5); return np.clip(t, .15, 1.2)

def paste(im, H, A, u, foot, px, con, g, cut=0., flip=False, blur=.6, move=0.):
    """im: float picture. H heat 0-1, A outline 0-1. px: height in pixels. con: how many grey steps warmer than behind it"""
    h, w = H.shape; W = max(int(round(w * px / h)), 2); P = max(int(round(px)), 2)
    if flip: H, A = H[:, ::-1], A[:, ::-1]
    a = cv2.resize(A.astype(np.float32), (W, P), interpolation=cv2.INTER_AREA); t = cv2.resize((H * A).astype(np.float32), (W, P), interpolation=cv2.INTER_AREA); m = 4; a, t = [cv2.copyMakeBorder(q, m, m, m, m, cv2.BORDER_CONSTANT) for q in (a, t)]
    if cut > 0: k = int(P * cut); e = np.clip((np.arange(P + 2 * m)[:, None] - (P + m - k)) / max(k * .3, 1) + g.normal(0, .35, (1, W + 2 * m)), 0, 1); a, t = a * (1 - e), t * (1 - e)
    a, t = [cv2.GaussianBlur(q.astype(np.float32), (0, 0), blur) for q in (a, t)]
    if move >= 2: k = np.ones((1, int(move)), np.float32) / int(move); a, t = [cv2.filter2D(q, -1, k) for q in (a, t)]
    x0, y0 = int(round(u - W / 2)) - m, int(round(foot - P)) - m; X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + a.shape[1], im.shape[1]), min(y0 + a.shape[0], im.shape[0])
    if X1 - X0 < 3 or Y1 - Y0 < 3: return None
    s = np.s_[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]; a, t = a[s], t[s]; r = im[Y0:Y1, X0:X1]; b = float(np.median(r)); near = im[max(Y0 - 6, 0):Y1 + 6, max(X0 - 6, 0):X1 + 6]; b = .5 * b + .5 * float(np.median(near)); r[:] = r * (1 - a) + a * b + con * t
    v = np.where(a > .35); return None if len(v[0]) < 6 else [X0 + v[1].min(), Y0 + v[0].min(), X0 + v[1].max() + 1, Y0 + v[0].max() + 1]

def ground(z, tilt=0.): return CY + tilt + F * CAM / z     # picture line of the road at z metres
