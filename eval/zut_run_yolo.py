"""Same as zut_run.py, but with an Ultralytics model on the extracted ZUT test frames (from zut_cut.py).
Writes the same JSON format, so eval/zut_score.py scores it unchanged.

usage: python eval/zut_run_yolo.py zut/test MODEL.pt out.json
"""
import glob, json, os, re, sys
import cv2
from ultralytics import YOLO

src, mpath, opath = sys.argv[1:4]
model = YOLO(mpath)
manifest = json.load(open(os.path.join(src, 'manifest.json')))
idx = lambda n: int(re.search(r'frameIndex_(\d+)_', n).group(1))
res = {}
for tag, drive in manifest.items():
    speed = {}
    for line in open(os.path.join(src, tag, 'carParams.csv')).read().splitlines()[1:]:
        f = line.split(',')
        if len(f) >= 7 and f[0].strip().isdigit() and f[6].strip().isdigit():
            speed[int(f[0])] = int(f[6])
    imgs = sorted(glob.glob(os.path.join(src, tag, '*.jpg')), key=idx)
    rows = []
    for k in range(0, len(imgs), 64):
        batch = imgs[k:k+64]
        for p, r in zip(batch, model.predict(batch, imgsz=640, conf=0.05, classes=[0], verbose=False)):
            H, W = r.orig_shape
            gt = []
            t = p[:-4] + '.txt'
            if os.path.exists(t):
                for l in open(t).read().splitlines():
                    v = l.split()
                    if len(v) == 5:
                        c, x, y, w, h = int(v[0]), *map(float, v[1:])
                        gt.append([c, round((x-w/2)*W, 1), round((y-h/2)*H, 1), round((x+w/2)*W, 1), round((y+h/2)*H, 1)])
            det = [[round(float(s), 4), *[round(float(v), 1) for v in xy]] for s, xy in zip(r.boxes.conf, r.boxes.xyxy)]
            rows.append(dict(frame=idx(p), speed=speed.get(idx(p)), gt=gt, det=det))
    res[drive] = rows
    print(drive, len(rows), flush=True)
json.dump(res, open(opath, 'w'))
