"""Add the ZUT training frames (Hamburg drives, from zut_cut.py) to a YOLO training set.

ZUT labels only people. Mapping to COCO ids: Pedestrian, Occluded, Cyclist, Motorcyclist, Scooterist -> person (0);
Pets & animals -> dog (16); body parts, unknown, baby carriage are dropped.
Cars, bicycles, motorbikes, buses and trucks are not labelled in ZUT. So that training does not teach the model
"a car is background", they are added as pseudo-labels from the current thermal model (score >= 0.5).

usage: python eval/zut_make_train.py zut/train MODEL.pt out_dir   (out_dir: an existing YOLO set, e.g. thermal_train)
"""
import glob, os, shutil, sys
import cv2
from ultralytics import YOLO

MAP = {0: 0, 1: 0, 3: 0, 4: 0, 5: 0, 8: 16}
PSEUDO = [1, 2, 3, 5, 7]   # bicycle, car, motorcycle, bus, truck
src, model_path, out = sys.argv[1:4]
model = YOLO(model_path)
imgs = sorted(glob.glob(os.path.join(src, '*', '*.jpg')))
os.makedirs(os.path.join(out, 'train', 'images'), exist_ok=True)
os.makedirs(os.path.join(out, 'train', 'labels'), exist_ok=True)
n_people = n_pseudo = 0
for k in range(0, len(imgs), 64):
    batch = imgs[k:k+64]
    res = model.predict(batch, imgsz=640, conf=0.5, classes=PSEUDO, verbose=False)
    for p, r in zip(batch, res):
        H, W = cv2.imread(p).shape[:2]
        name = 'zut_' + os.path.basename(os.path.dirname(p)) + '_' + os.path.basename(p)
        lines = []
        txt = p[:-4] + '.txt'
        if os.path.exists(txt):
            for l in open(txt).read().split('\n'):
                v = l.split()
                if len(v) == 5 and int(v[0]) in MAP:
                    lines.append(f"{MAP[int(v[0])]} {' '.join(v[1:])}"); n_people += 1
        for c, xywhn in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
            lines.append(f"{int(c)} " + ' '.join(f'{v:.6f}' for v in xywhn)); n_pseudo += 1
        shutil.copy(p, os.path.join(out, 'train', 'images', name))
        open(os.path.join(out, 'train', 'labels', name[:-4] + '.txt'), 'w').write('\n'.join(lines))
print(f'ZUT training frames added: {len(imgs)}  people labels: {n_people}  vehicle pseudo-labels: {n_pseudo}')
