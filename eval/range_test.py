"""How small can a person be and still be found? Thermal night frames shrunk to imitate larger distances.

Each FLIR night thermal frame is shrunk by a factor s (INTER_AREA) and placed in the middle of a
frame of the original size, padded with the image's median grey. Every object then looks s times
further away, as it would to the same camera. Pixels, not metres, are the result: how many pixels
tall a person must be for the detector to find them. Converting pixels to metres is then a question
of the camera's lens and resolution (see eval/RANGE.md).

What shrinking does NOT imitate: air and rain absorbing heat over long distances, and a warmer
background on summer nights. Real long-range frames would do somewhat worse.

usage: python eval/range_test.py MODEL.pt out_dets.json [--imgsz 640] [--scales 1,1.5,2,3,4,6]
writes {scale: {file: [[cls, score, x1, y1, x2, y2], ...]}} in the shrunk frame's pixels
"""
import json, os, sys
import cv2, numpy as np
from ultralytics import YOLO

SUB = '/home/claude/flir/sub_validation_thermal.json'
IMG = '/home/claude/flir/align/JPEGImages'


def shrink(img, s):
    H, W = img.shape[:2]
    w, h = round(W / s), round(H / s)
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    out = np.empty_like(img); out[:] = np.median(img.reshape(-1, img.shape[2]), axis=0).astype(np.uint8)
    x0, y0 = (W - w) // 2, (H - h) // 2
    out[y0:y0 + h, x0:x0 + w] = small
    return out, (x0, y0, w / W, h / H)


if __name__ == '__main__':
    model_path, out_path = sys.argv[1], sys.argv[2]
    imgsz = int(sys.argv[sys.argv.index('--imgsz') + 1]) if '--imgsz' in sys.argv else 640
    scales = [float(x) for x in sys.argv[sys.argv.index('--scales') + 1].split(',')] if '--scales' in sys.argv else [1, 1.5, 2, 3, 4, 6]
    model = YOLO(model_path)
    items = json.load(open(SUB))['night']
    res = {}
    for s in scales:
        res[str(s)] = {}
        for e in items:
            img = cv2.imread(os.path.join(IMG, e['file']))
            im, _ = shrink(img, s)
            r = model.predict(im, imgsz=imgsz, conf=0.05, classes=[0], verbose=False)[0]
            b = r.boxes
            res[str(s)][e['file']] = [[int(c), round(float(p), 4), *[round(float(v), 1) for v in xy]]
                                      for c, p, xy in zip(b.cls, b.conf, b.xyxy)]
        print('scale', s, 'done', flush=True)
        json.dump(res, open(out_path, 'w'))
