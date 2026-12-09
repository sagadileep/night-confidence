"""Run the Night Confidence detector on a set of images, with and without the lift.

Saves raw detections (class, score, box in pixels) to a JSON file so scoring can be
redone without re-running the model.

usage: python eval/run_detections.py subset.json img_dir out.json --split night --lift
"""
import argparse, json, os, sys, time
import cv2
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from night_confidence_demo import lift  # the exact lift used in the demo

# COCO ids we score: person, bicycle, car, motorcycle, bus, truck
KEEP = [0, 1, 2, 3, 5, 7]

ap = argparse.ArgumentParser()
ap.add_argument('subset'); ap.add_argument('img_dir'); ap.add_argument('out')
ap.add_argument('--split', required=True)
ap.add_argument('--lift', action='store_true')
ap.add_argument('--model', default='yolov8s.pt')
ap.add_argument('--imgsz', type=int, default=960)
ap.add_argument('--limit', type=int, default=0, help='only the first N images (quick test)')
a = ap.parse_args()

items = json.load(open(a.subset))[a.split]
if a.limit: items = items[:a.limit]
model = YOLO(a.model)
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
t0 = time.time()
for i, e in enumerate(items):
    name = os.path.basename(e['file'])
    if name in res:
        continue
    img = cv2.imread(os.path.join(a.img_dir, name))
    if a.lift:
        img = lift(img)
    r = model.predict(img, conf=0.01, imgsz=a.imgsz, classes=KEEP, verbose=False)[0]
    b = r.boxes
    res[name] = [[int(c), round(float(s), 4)] + [round(float(v), 1) for v in xyxy]
                 for c, s, xyxy in zip(b.cls, b.conf, b.xyxy)]
    if i % 25 == 0:
        json.dump(res, open(a.out, 'w'))
        print(f'{i+1}/{len(items)}  {(time.time()-t0)/(i+1):.2f}s/img', flush=True)
json.dump(res, open(a.out, 'w'))
print('done', len(res))
