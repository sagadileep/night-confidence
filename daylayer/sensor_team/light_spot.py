"""Zoomed look of the normal camera at every person and every doubtful false find. Rules: RULES_LIGHT_SPOT.md
usage: python light_spot.py <data> <lit_places.json> <yolo11l.pt> <out.json>"""
import sys, json, os, cv2, numpy as np
from ultralytics import YOLO
def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return 0. if w <= 0 or h <= 0 else w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
def crop(I, b, S=640):
    r = max(1.5 * (b[3] - b[1]), 24); u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; z = S / (2 * r); M = np.array([[z, 0, S / 2 - u * z], [0, z, S / 2 - v * z]])
    return cv2.warpAffine(I, M, (S, S), flags=cv2.INTER_CUBIC if z > 1 else cv2.INTER_AREA), [(b[0] - u) * z + S / 2, (b[1] - v) * z + S / 2, (b[2] - u) * z + S / 2, (b[3] - v) * z + S / 2]
if __name__ == '__main__':
    DS, IN, WT, OUT = sys.argv[1:5]; W = json.load(open(IN)); m = YOLO(WT)
    P = json.load(open(IN.replace('lit_places', 'paths'))); last = None; B = []
    def go():
        for (w, b), r in zip([(q[0], q[2]) for q in B], m.predict([q[1] for q in B], imgsz=640, conf=.01, classes=[0], verbose=False)): w['zoom'] = max([float(c) for c, x in zip(r.boxes.conf, r.boxes.xyxy.tolist()) if iou(x, b) > .3], default=0.)
        B.clear()
    for i, w in enumerate(W):
        if not w['l']: continue
        if w['key'] != last: I = cv2.imread(os.path.join(DS, P[w['key']])); last = w['key']
        B.append((w, *crop(I, w['box'])))
        if len(B) == 8: go(); print(i, len(W), flush=True)
    if B: go()
    json.dump(W, open(OUT, 'w'))
