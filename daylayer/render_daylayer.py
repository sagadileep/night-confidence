"""Night drive with a 45% day layer of the same road, rendered smooth at 30 fps (Oxford RobotCar, TCLoc mini).

Night base: the real night keyframes, with in-between frames made by re-projecting the two neighbouring
keyframes with their (filled-in) depth to the interpolated camera pose, as a game engine would.
Day layer: the daytime keyframe(s) from the same spot, re-projected with depth to the same pose
(pose found by SuperPoint+LightGlue matching and PnP), blended in at ALPHA, only on static scene.
Cars, people and bikes: from the night only (day ones masked out, night ones kept sharp).

usage: python render_daylayer.py START END out.mp4 [--alpha 0.45] [--stills]
"""
import sys, os, subprocess, json
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
from ultralytics import YOLO
sys.path.insert(0, '/home/claude/dayl')
from daylayer import *

S, E, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ALPHA = float(sys.argv[sys.argv.index('--alpha') + 1]) if '--alpha' in sys.argv else 0.45
STILLS = '--stills' in sys.argv
FPS = 30
N = load(NIGHT); D = load(DAY)
Dn = np.array([[d['n'], d['e']] for d in D])
seg = YOLO('yolov8s-seg.pt')
DYN = [0, 1, 2, 3, 5, 7]          # person, bicycle, car, motorcycle, bus, truck
H, W = 384, 640


def T(k):
    M = np.eye(4); M[:3, :3] = Rot.from_quat(k['q']).as_matrix(); M[:3, 3] = k['p']; return M


def densify(dep):
    """fill depth holes: nearest valid depth (coarse inpaint), sky/top with far depth"""
    v = dep > 0
    small = cv2.resize(dep, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
    m = (small <= 0).astype(np.uint8)
    # far default for columns' upper parts with nothing valid above (sky)
    top_valid = np.argmax(small > 0, axis=0)
    has = (small > 0).any(0)
    for x in range(small.shape[1]):
        lim = top_valid[x] if has[x] else small.shape[0]
        small[:lim, x] = 300.0
    m = (small <= 0).astype(np.uint8)
    filled = cv2.inpaint(small.astype(np.float32), m, 3, cv2.INPAINT_TELEA) if m.any() else small
    big = cv2.resize(filled, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.where(v, dep, big)
    return out.astype(np.float32)


def dyn_mask(im):
    r = seg.predict(im, imgsz=640, conf=0.25, classes=DYN, verbose=False)[0]
    m = np.zeros((H, W), np.uint8)
    if r.masks is not None:
        for mm in r.masks.data.cpu().numpy():
            m |= (cv2.resize(mm, (W, H)) > 0.5).astype(np.uint8)
    return cv2.dilate(m, np.ones((9, 9), np.uint8)) * 255


def warp4(src, dep, mask, R, t):
    """warp image + mask together; returns img, valid, mask"""
    stacked = np.dstack([src, mask[:, :, None]]) if mask is not None else src
    v, u = np.mgrid[0:H, 0:W]
    z = dep
    ok = z > 0.3
    X = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1)[ok]
    col = stacked[ok]
    Y = X @ R.T + t
    f = Y[:, 2] > 0.3
    Y, col = Y[f], col[f]
    uu = K[0, 0] * Y[:, 0] / Y[:, 2] + K[0, 2]; vv = K[1, 1] * Y[:, 1] / Y[:, 2] + K[1, 2]
    order = np.argsort(-Y[:, 2]); uu, vv, col = uu[order], vv[order], col[order]
    out = np.zeros((H, W, col.shape[1]), np.uint8); valid = np.zeros((H, W), bool)
    for du in (0, 1):
        for dv in (0, 1):
            iu = (uu + du - 0.5).astype(int); iv = (vv + dv - 0.5).astype(int)
            k = (iu >= 0) & (iu < W) & (iv >= 0) & (iv < H)
            out[iv[k], iu[k]] = col[k]; valid[iv[k], iu[k]] = True
    return out[:, :, :3], valid, (out[:, :, 3] if mask is not None else None)


# ---------- prepare keyframes ----------
cache = {}
def night_kf(i):
    if ('n', i) not in cache:
        k = N[i]; im = img(NIGHT, k['ts'])
        cache[('n', i)] = (im, densify(depth(NIGHT, k['ts'])), dyn_mask(im), T(k))
    return cache[('n', i)]


def day_kf(j):
    if ('d', j) not in cache:
        k = D[j]; im = img(DAY, k['ts'])
        dd = densify(depth(DAY, k['ts']))
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); upper = np.arange(H)[:, None] < H * 0.6
        raw = depth(DAY, k['ts'])
        skyish = ((hsv[:, :, 2] > 200) | ((hsv[:, :, 0] > 90) & (hsv[:, :, 0] < 135) & (hsv[:, :, 1] > 25))) & upper
        sky = ((dd >= 299) | (skyish & (raw <= 0)) | ((raw <= 0) & upper & (hsv[:, :, 2] > 150))).astype(np.uint8) * 255
        sky = cv2.dilate(sky, np.ones((7, 7), np.uint8))
        cache[('d', j)] = (im, dd, np.maximum(dyn_mask(im), sky))
    return cache[('d', j)]


# day keyframe poses expressed in the night odometry frame, from PnP against every night keyframe nearby
est = {}
for i in range(max(0, S - 3), min(len(N), E + 4)):
    n = N[i]
    order = np.argsort(np.hypot(Dn[:, 0] - n['n'], Dn[:, 1] - n['e']))[:2]
    for j in order:
        dim, ddep, _ = day_kf(j)
        r = pose_day_to_night(dim, depth(DAY, D[j]['ts']), night_kf(i)[0])
        if r is None: continue
        R, t, ninl = r
        Tnd = np.eye(4); Tnd[:3, :3] = R; Tnd[:3, 3] = t          # day cam -> night cam i
        Twd = night_kf(i)[3] @ np.linalg.inv(Tnd)                  # pose of day cam in night world (cam->world)
        est.setdefault(int(j), []).append((ninl, Twd))
day_pose = {}
for j, lst in est.items():
    w = np.array([n for n, _ in lst], float)
    p = np.average([M[:3, 3] for _, M in lst], axis=0, weights=w)
    q = Rot.from_matrix([M[:3, :3] for _, M in lst]).mean(weights=w).as_matrix()
    M = np.eye(4); M[:3, :3] = q; M[:3, 3] = p
    day_pose[j] = M
print('day keyframes placed:', len(day_pose), flush=True)
dj = sorted(day_pose); dpos = np.array([day_pose[j][:3, 3] for j in dj])

LIFT = np.array([min(255, int(255 * (v / 255) ** 0.8)) for v in range(256)], np.uint8)


def render(Tt):
    """frame at camera pose Tt (cam->world in night frame), between night keyframes a, b with weight s"""
    return None


def frame_at(a, s):
    b = a + 1
    ia, da, ma, Ta = night_kf(a); ib, db, mb, Tb = night_kf(b)
    # interpolated pose
    sl = Slerp([0, 1], Rot.from_matrix([Ta[:3, :3], Tb[:3, :3]]))
    Tt = np.eye(4); Tt[:3, :3] = sl([s]).as_matrix()[0]; Tt[:3, 3] = (1 - s) * Ta[:3, 3] + s * Tb[:3, 3]
    inv = np.linalg.inv(Tt)
    Ma, Mb = inv @ Ta, inv @ Tb
    wa, va, mwa = warp4(ia, da, ma, Ma[:3, :3], Ma[:3, 3]); wb, vb, mwb = warp4(ib, db, mb, Mb[:3, :3], Mb[:3, 3])
    wa_f, wb_f = (1 - s), s
    acc = np.zeros((H, W, 3), np.float32); wsum = np.zeros((H, W), np.float32)
    for w_, v_, f in ((wa, va, wa_f), (wb, vb, wb_f)):
        acc[v_] += w_[v_].astype(np.float32) * f; wsum[v_] += f
    night = np.zeros((H, W, 3), np.uint8)
    good = wsum > 0
    night[good] = (acc[good] / wsum[good, None]).astype(np.uint8)
    hole = (~good).astype(np.uint8)
    if hole.any(): night = cv2.inpaint(night, hole, 3, cv2.INPAINT_TELEA)
    ndyn = np.maximum(np.where(va, mwa, 0), np.where(vb, mwb, 0))
    # day layer: two nearest placed day keyframes, weighted by distance
    dd = np.linalg.norm(dpos - Tt[:3, 3], axis=1); near = np.argsort(dd)[:2]
    wts = 1 / (dd[near] + 0.3); wts /= wts.sum()
    dacc = np.zeros((H, W, 3), np.float32); dw = np.zeros((H, W), np.float32); dmask = np.zeros((H, W), np.float32)
    for k, wt in zip(near, wts):
        j = dj[k]; dim, ddep, dm = day_kf(j)
        M = inv @ day_pose[j]
        w_, v_, m_ = warp4(dim, ddep, dm, M[:3, :3], M[:3, 3])
        dacc[v_] += w_[v_].astype(np.float32) * wt; dw[v_] += wt; dmask[v_] += (m_[v_] / 255.0) * wt
    dgood = dw > 0.3
    day = np.zeros((H, W, 3), np.float32); day[dgood] = dacc[dgood] / dw[dgood, None]
    dmask[dgood] /= dw[dgood]
    # where the day layer may show: valid, static in the day, not a night object
    edge = cv2.GaussianBlur(cv2.erode(dgood.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 10)
    a = (1 - np.clip(dmask, 0, 1)) * (1 - ndyn / 255.0)
    a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 3) * edge * ALPHA
    base = cv2.LUT(night, LIFT).astype(np.float32)
    out = base * (1 - a[:, :, None]) + day * a[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8), night


if STILLS:
    rows = []
    for a, s in ((S, 0.0), (S + 5, 0.5), (S + 10, 0.25)):
        out, night = frame_at(a, s)
        rows.append(np.hstack([night, out]))
    cv2.imwrite(OUT.replace('.mp4', '_stills.jpg'), np.vstack(rows)); sys.exit()

OW, OH = 1280, 768
p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{OW}x{OH}', '-r', str(FPS),
                      '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', OUT + '.tmp.mp4'], stdin=subprocess.PIPE)
for a in range(S, E):
    dt = (N[a + 1]['ts'] - N[a]['ts']) / 1e6
    n = max(1, round(dt * FPS))
    for k in range(n):
        out, _ = frame_at(a, k / n)
        p.stdin.write(cv2.resize(out, (OW, OH), interpolation=cv2.INTER_CUBIC).tobytes())
    for key in [k for k in cache if k[0] == 'n' and k[1] < a - 1]: del cache[key]
    print('keyframe', a, flush=True)
p.stdin.close(); p.wait(); os.replace(OUT + '.tmp.mp4', OUT)
print('done')
