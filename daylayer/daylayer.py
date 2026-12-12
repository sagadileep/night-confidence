"""Day layer: line up the daytime image of the same spot with the night camera view, using real geometry.

For a night frame and the daytime frame taken nearest to it (Oxford RobotCar, from TCLoc mini):
  1. SuperPoint + LightGlue match points between day and night images.
  2. The day depth map lifts the day points to 3D; PnP + RANSAC gives the exact night camera pose
     relative to the day camera.
  3. Every day pixel is re-projected with its depth into the night camera (forward warp, z-buffer).
"""
import csv, numpy as np, cv2, torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

ROOT = '/home/claude/dayl/rc/mini'
NIGHT, DAY = '2015-09-01-21-44-08', '2015-09-02-10-37-32'
K = np.array([[491.522003, 0, 322.0734865], [0, 491.522003, 246.939499], [0, 0, 1]])
torch.set_grad_enabled(False)
_ext = SuperPoint(max_num_keypoints=2048).eval()
_mat = LightGlue(features='superpoint').eval()


def load(t):
    r = list(csv.DictReader(open(f'{ROOT}/{t}/keyframes.csv')))
    out = []
    for x in r:
        if not x['northing']: continue
        q = [float(x[k]) for k in ('qx', 'qy', 'qz', 'qw')]
        out.append(dict(ts=int(x['timestamp']), n=float(x['northing']), e=float(x['easting']),
                        p=np.array([float(x['x']), float(x['y']), float(x['z'])]), q=q))
    return out


def img(t, ts): return cv2.imread(f'{ROOT}/{t}/images/{ts}.jpg')
def depth(t, ts): return cv2.imread(f'{ROOT}/{t}/depth/{ts}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) / 256


def feats(im):
    g = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)).float()[None, None] / 255
    return _ext.extract(g)


def match(fa, fb):
    m = rbd(_mat({'image0': fa, 'image1': fb}))
    k0, k1 = rbd(fa)['keypoints'].numpy(), rbd(fb)['keypoints'].numpy()
    idx = m['matches'].numpy()
    return k0[idx[:, 0]], k1[idx[:, 1]]


def pose_day_to_night(day_img, day_depth, night_img, fd=None, fn=None):
    """returns R, t (day camera coords -> night camera coords), number of inliers"""
    fd = fd or feats(day_img); fn = fn or feats(night_img)
    pd, pn = match(fd, fn)
    z = day_depth[np.clip(pd[:, 1].astype(int), 0, 383), np.clip(pd[:, 0].astype(int), 0, 639)]
    ok = (z > 1) & (z < 60)
    if ok.sum() < 12: return None
    X = np.c_[(pd[ok, 0] - K[0, 2]) * z[ok] / K[0, 0], (pd[ok, 1] - K[1, 2]) * z[ok] / K[1, 1], z[ok]]
    s, rv, tv, inl = cv2.solvePnPRansac(X, pn[ok].astype(np.float64), K, None, reprojectionError=3.0,
                                        iterationsCount=2000, flags=cv2.SOLVEPNP_SQPNP)
    if not s or inl is None or len(inl) < 12: return None
    rv, tv = cv2.solvePnPRefineLM(X[inl[:, 0]], pn[ok][inl[:, 0]].astype(np.float64), K, None, rv, tv)
    return cv2.Rodrigues(rv)[0], tv.ravel(), len(inl)


def warp(src, src_depth, R, t, H=384, W=640):
    """forward-warp src (with depth) into a camera at R,t (src coords -> target coords). returns image, valid mask"""
    v, u = np.mgrid[0:H, 0:W]
    z = src_depth
    ok = (z > 0.5) & (z < 120)
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)[ok]
    col = src[ok]
    Y = X @ R.T + t
    front = Y[:, 2] > 0.5
    Y, col = Y[front], col[front]
    uu = (K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]); vv = (K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2])
    out = np.zeros((H, W, 3), np.uint8); zb = np.full((H, W), np.inf, np.float32)
    # splat 2x2 to avoid pinholes; far-to-near order so near points win
    order = np.argsort(-Y[:, 2])
    uu, vv, zz, col = uu[order], vv[order], Y[order, 2], col[order]
    for du in (0, 1):
        for dv in (0, 1):
            iu = (uu + du - 0.5).astype(int); iv = (vv + dv - 0.5).astype(int)
            k = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            out[iv[k], iu[k]] = col[k]; zb[iv[k], iu[k]] = zz[k]
    valid = np.isfinite(zb)
    return out, valid
