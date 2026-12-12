"""Simulated approach at 120 km/h: when does a steady warning come?

No public thermal driving video shows people 250 m ahead, so the approach is built from real frames.
For each of 48 FLIR night thermal frames with a clearly visible standing person (>= 80 px tall,
not cut by the image edge), a 6-second drive towards that person is imitated:

  * Target camera: 640x512 thermal with a 12 deg tele lens (focal length 3044 px). A person d metres away
    is 3044 * 1.7 / d pixels tall (20 px at 250 m). A 1280x1024 sensor with a 24 deg lens is almost the same.
  * The car drives at 120 km/h (33.3 m/s); frames are processed 15 times a second (2.2 m apart).
  * Each frame is the real frame shrunk so the person has the right height, placed in the middle of a
    640x512 frame padded with the image's median grey (as in eval/range_test.py).
  * Shrinking averages away sensor noise, which would make far people look too clean. The noise level of
    the original frame is measured and the missing noise is added back, so every frame is as noisy as a
    real one.
  * The drive runs from 250 m to the distance where the person has their real size in the source frame.

Limits: the far scene is the same frame shrunk, not a real 250 m view (no air or rain absorbing heat,
no lights or warm objects in the padding); the person does not move; the road is straight.

usage: python eval/approach_sim.py MODEL.pt out.json [--imgsz 1280]
writes {"meta": {...}, "seqs": [{"file", "h0", "frames": [{"d", "gt": [x1,y1,x2,y2], "det": [[score,x1,y1,x2,y2],...]}]}]}
"""
import json, math, os, sys
import cv2, numpy as np
from ultralytics import YOLO

SUB = '/home/claude/flir/sub_validation_thermal.json'
IMG = '/home/claude/flir/align/JPEGImages'
FOCAL, PERSON, SPEED, FPS, START, NSEQ = 3044.0, 1.7, 120 / 3.6, 15, 250.0, 48
LAP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(gray):  # Immerkaer's fast noise estimate
    H, W = gray.shape
    s = np.abs(cv2.filter2D(gray.astype(np.float32), -1, LAP)[1:-1, 1:-1]).sum()
    return s * math.sqrt(math.pi / 2) / (6 * (W - 2) * (H - 2))


def pick():
    items = json.load(open(SUB))['night']
    out = []
    for e in items:
        W, H = e['w'], e['h']
        best = None
        for lab, x, y, w, h in e['gt']:
            if lab != 'pedestrian': continue
            b = [x*W, y*H, (x+w)*W, (y+h)*H]
            if b[3]-b[1] >= 80 and b[3]-b[1] >= 1.8*(b[2]-b[0]) and b[0] > 2 and b[2] < W-2 and b[1] > 2 and b[3] < H-2:
                if best is None or b[3]-b[1] > best[3]-best[1]: best = b
        if best: out.append((e['file'], best))
    out.sort(key=lambda t: t[0])
    step = len(out) / NSEQ
    return [out[int(i * step)] for i in range(NSEQ)]   # spread over the whole night set


def frame(img, s, rng, sigma0):
    H, W = img.shape[:2]
    w, h = max(1, round(W * s)), max(1, round(H * s))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    out = np.empty_like(img); out[:] = np.median(img.reshape(-1, 3), axis=0).astype(np.uint8)
    x0, y0 = (W - w) // 2, (H - h) // 2
    out[y0:y0+h, x0:x0+w] = small
    miss = sigma0**2 - noise_sigma(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))**2   # add back the noise that shrinking removed
    if miss > 0:
        n = rng.normal(0, math.sqrt(miss), (H, W, 1)).astype(np.float32)
        out = np.clip(out.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return out, (x0, y0, w / W, h / H)


if __name__ == '__main__':
    model, out_path = YOLO(sys.argv[1]), sys.argv[2]
    imgsz = int(sys.argv[sys.argv.index('--imgsz') + 1]) if '--imgsz' in sys.argv else 640
    rng = np.random.default_rng(0)
    seqs = []
    for f, b in pick():
        img = cv2.imread(os.path.join(IMG, f))
        sigma0 = noise_sigma(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        h0 = b[3] - b[1]
        d_end = FOCAL * PERSON / h0
        frames, d = [], START
        while d >= d_end:
            s = FOCAL * PERSON / d / h0
            im, (x0, y0, sx, sy) = frame(img, s, rng, sigma0)
            gt = [x0 + b[0]*sx, y0 + b[1]*sy, x0 + b[2]*sx, y0 + b[3]*sy]
            r = model.predict(im, imgsz=imgsz, conf=0.05, classes=[0], verbose=False)[0]
            det = [[round(float(p), 4), *[round(float(v), 1) for v in xy]] for p, xy in zip(r.boxes.conf, r.boxes.xyxy)]
            frames.append(dict(d=round(d, 1), gt=[round(v, 1) for v in gt], det=det))
            d -= SPEED / FPS
        seqs.append(dict(file=f, h0=round(h0), sigma=round(float(sigma0), 2), frames=frames))
        print(len(seqs), f, f'{h0:.0f}px', f'{len(frames)} frames to {d_end:.0f} m', flush=True)
        json.dump(dict(meta=dict(focal=FOCAL, speed_kmh=120, fps=FPS, start_m=START, imgsz=imgsz), seqs=seqs), open(out_path, 'w'))
