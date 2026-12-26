"""the magnifying glass: the same detectors look at the far part of the road a second time, enlarged. Boxes in full picture coordinates.
usage: python zoom.py <data> <drives json list> <out folder> thermal|cam <part i/n>"""
import sys, os, json, numpy as np, cv2, pickle, time
from ultralytics import YOLO
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'thermal_rain')); import rain
ROOT, DR, OUT, what, part = sys.argv[1:6]; i, m = map(int, part.split('/')); TR = os.path.join(HERE, '..', 'thermal_rain')
CROPS = dict(thermal=[(0, 90, 270, 306), (210, 90, 480, 306)], cam=[(320, 330, 1600, 1130)])[what]
MOD = dict(thermal=dict(old=os.path.join(TR, 'start_openvino_model'), rain=os.path.join(TR, 'results', 'rain1', 'B_openvino_model')), cam=dict(cam=os.environ.get('CAMMODEL', '/home/claude/jn/yolo11l_openvino_model')))[what]
M = {k: YOLO(v, task='detect') for k, v in MOD.items()}; R = {k: {} for k in M}; t0 = time.time()
for s in json.load(open(DR))[i::m]:
    F = rain.frames(s, ROOT)
    for k, f in enumerate(F):
        im = cv2.imread(os.path.join(ROOT, f['sensor']['thermal_left_path' if what == 'thermal' else 'rgb_left_path']), 0 if what == 'thermal' else 1); im = cv2.cvtColor(im, 8) if im.ndim == 2 else im
        for n, mo in M.items():
            O = []
            for x0, y0, x1, y1 in CROPS:
                r = mo.predict(im[y0:y1, x0:x1], imgsz=(768, 960) if what == 'thermal' else (800, 1280), conf=.02, iou=.7, classes=[0, 1], verbose=False)[0].boxes
                for q, c, b in zip(r.conf.tolist(), r.cls.tolist(), r.xyxy.tolist()):
                    if (b[0] < 2 and x0 > 0) or (b[2] > x1 - x0 - 2 and x1 < im.shape[1]) or b[1] < 2 or (b[3] > y1 - y0 - 2): continue      # cut off by the glass: the normal look has them
                    B = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                    if not any(np.maximum(0, min(B[2], a[4]) - max(B[0], a[2])) * np.maximum(0, min(B[3], a[5]) - max(B[1], a[3])) > .6 * min((B[2] - B[0]) * (B[3] - B[1]), (a[4] - a[2]) * (a[5] - a[3])) for a in O if a[6] != x0): O.append([round(q, 3), int(c), *[round(v, 1) for v in B], x0])
            R[n][f'{s}/{k}'] = [o[:6] for o in O]
    print(s, len(F), round(time.time() - t0), flush=True)
for n in R: json.dump(R[n], open(os.path.join(OUT, f'z{n}_{i}.json'), 'w'))
