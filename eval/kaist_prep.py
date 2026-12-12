"""KAIST multispectral night test (thermal + normal camera on a car, Korea), as a dark-road
and new-camera test for the thermal model trained on FLIR.

Images: the KAIST test set (every 20th frame) mirrored on Hugging Face
  (koifisharriet/KAIST-Multispectral-Pedestrian-Benchmark, kaist_test_lwir / kaist_test_visible).
Labels: the improved KAIST test annotations by Liu et al. (test-night, 797 frames), as shipped in
  the KAISTdevkit-matlab-wrapper folder of github.com/CalayZhou/MBNet.
  person -> pedestrian, cyclist -> rider; "people" (crowds) and "person?" are ignore regions:
  detections that fall on them are removed before scoring, as in the official KAIST protocol.
Darkness per frame: share of pixels brighter than 80 in the road area (rows 25-85%) of the
  normal-camera image, as in DARKNESS.md.

usage: python eval/kaist_prep.py annotations_dir night_ids.txt img_dir out_dir
"""
import json, os, sys
import cv2

ann, ids_file, img_dir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
W, H = 640, 512
sub_t, sub_v, ignore, dark = {'night': []}, {'night': []}, {}, {}
for i in [l.strip() for l in open(ids_file) if l.strip()]:
    if not (os.path.exists(os.path.join(img_dir, f'{i}_lwir.png')) and os.path.exists(os.path.join(img_dir, f'{i}_visible.png'))):
        print('skip (image missing):', i); continue
    gt, ig = [], []
    for line in open(os.path.join(ann, i + '.txt')):
        if line.startswith('%') or not line.strip(): continue
        p = line.split(); x, y, w, h = map(float, p[1:5])
        if p[0] == 'person': gt.append(['pedestrian', x / W, y / H, w / W, h / H])
        elif p[0] == 'cyclist': gt.append(['rider', x / W, y / H, w / W, h / H])
        else: ig.append([x, y, x + w, y + h])
    sub_t['night'].append({'file': f'{i}_lwir.png', 'gt': gt, 'w': W, 'h': H})
    sub_v['night'].append({'file': f'{i}_visible.png', 'gt': gt, 'w': W, 'h': H})
    ignore[i] = ig
    g = cv2.imread(os.path.join(img_dir, f'{i}_visible.png'), 0)
    dark[i] = float((g[int(H * 0.25):int(H * 0.85)] > 80).mean())
for name, obj in [('sub_lwir.json', sub_t), ('sub_visible.json', sub_v), ('ignore.json', ignore), ('darkness.json', dark)]:
    json.dump(obj, open(os.path.join(out, name), 'w'))
print(len(sub_t['night']), 'frames')
