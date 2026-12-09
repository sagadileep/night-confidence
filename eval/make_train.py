"""Build a YOLO training set from the BDD100K night images that are NOT in the test set.

Labels are written with COCO class ids, so the fine-tuned model keeps the same class
numbers as the original (person 0, bicycle 1, car 2, motorcycle 3, bus 5, truck 7) and
the scoring scripts work unchanged. Riders are labelled as person.

usage: python eval/make_train.py samples.json subset.json train_dir [--val-frac 0.1]
"""
import argparse, json, os, random, subprocess
from concurrent.futures import ThreadPoolExecutor

MAP = {'pedestrian': 0, 'rider': 0, 'other person': 0, 'bicycle': 1, 'car': 2,
       'motorcycle': 3, 'bus': 5, 'truck': 7}
URL = 'https://huggingface.co/datasets/dgural/bdd100k/resolve/main/'
COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
        'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
        'scissors', 'teddy bear', 'hair drier', 'toothbrush']

ap = argparse.ArgumentParser()
ap.add_argument('samples'); ap.add_argument('subset'); ap.add_argument('out')
ap.add_argument('--val-frac', type=float, default=0.1)
ap.add_argument('--limit', type=int, default=0, help='use only N images (quick test)')
a = ap.parse_args()

s = json.load(open(a.samples))['samples']
test = {os.path.basename(e['file']) for v in json.load(open(a.subset)).values() for e in v}
pool = [x for x in s if x.get('timeofday') and x['timeofday']['label'] == 'night'
        and os.path.basename(x['filepath']) not in test]
random.seed(11); random.shuffle(pool)
if a.limit: pool = pool[:a.limit]
n_val = max(1, int(len(pool) * a.val_frac))

def write(x, split):
    name = os.path.basename(x['filepath'])
    img = os.path.join(a.out, split, 'images', name)
    if not os.path.exists(img):
        subprocess.run(['curl', '-sfL', '-o', img, URL + x['filepath']])
    lines = [f"{MAP[d['label']]} {d['bounding_box'][0] + d['bounding_box'][2]/2:.6f} "
             f"{d['bounding_box'][1] + d['bounding_box'][3]/2:.6f} {d['bounding_box'][2]:.6f} {d['bounding_box'][3]:.6f}"
             for d in (x.get('detections') or {}).get('detections', []) if d['label'] in MAP]
    open(os.path.join(a.out, split, 'labels', name[:-4] + '.txt'), 'w').write('\n'.join(lines))

jobs = [(x, 'val' if i < n_val else 'train') for i, x in enumerate(pool)]
for sp in ('train', 'val'):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(a.out, sp, d), exist_ok=True)
with ThreadPoolExecutor(16) as ex:
    list(ex.map(lambda j: write(*j), jobs))

with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
    f.write(f"path: {os.path.abspath(a.out)}\ntrain: train/images\nval: val/images\nnames:\n")
    f.writelines(f"  {i}: {n}\n" for i, n in enumerate(COCO))
print(f'train {len(pool) - n_val}  val {n_val}  (test images excluded: {len(test)})')
