"""Build a YOLO training set from the FLIR aligned *thermal* training images (day and night).

Uses sub_train_thermal.json from flir_prep.py. Labels keep COCO class ids so the scoring
scripts work unchanged: person 0, bicycle 1, car 2, dog 16. The 1,013 validation pairs
(the test set) are never used here; 10% of the training images are held out for validation.

usage: python eval/flir_make_train.py flir/sub_train_thermal.json align/JPEGImages out_dir [--limit N]
"""
import argparse, json, os, random, shutil
from coco_names import COCO

MAP = {'pedestrian': 0, 'bicycle': 1, 'car': 2, 'dog': 16}
ap = argparse.ArgumentParser()
ap.add_argument('subset'); ap.add_argument('img_dir'); ap.add_argument('out')
ap.add_argument('--val-frac', type=float, default=0.1); ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()

items = [e for v in json.load(open(a.subset)).values() for e in v]
random.seed(13); random.shuffle(items)
if a.limit: items = items[:a.limit]
n_val = max(1, int(len(items) * a.val_frac))
for sp in ('train', 'val'):
    for d in ('images', 'labels'):
        os.makedirs(os.path.join(a.out, sp, d), exist_ok=True)
for k, e in enumerate(items):
    sp = 'val' if k < n_val else 'train'
    shutil.copy(os.path.join(a.img_dir, e['file']), os.path.join(a.out, sp, 'images', e['file']))
    lines = [f"{MAP[l]} {x + w/2:.6f} {y + h/2:.6f} {w:.6f} {h:.6f}" for l, x, y, w, h in e['gt'] if l in MAP]
    open(os.path.join(a.out, sp, 'labels', os.path.splitext(e['file'])[0] + '.txt'), 'w').write('\n'.join(lines))
with open(os.path.join(a.out, 'data.yaml'), 'w') as f:
    f.write(f"path: {os.path.abspath(a.out)}\ntrain: train/images\nval: val/images\nnames:\n")
    f.writelines(f"  {i}: {n}\n" for i, n in enumerate(COCO))
print(f'thermal train {len(items) - n_val}  val {n_val}')
