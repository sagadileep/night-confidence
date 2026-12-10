"""Build night/day test sets from the aligned FLIR ADAS thermal + RGB pairs.

Data: FLIR ADAS dataset (Teledyne FLIR), aligned thermal/RGB version by Zhang et al. 2020
(arXiv 2009.12664), mirrored on Hugging Face (jsonhash/FLIR_aligned, aligned.zip).
Use is subject to the FLIR ADAS dataset terms. No dataset images are stored in this repo.

The pairs have no day/night tag. Night = median brightness of the top quarter of the RGB
image (mostly sky) below 130, smoothed over the 7 neighbouring frames (frames come from
continuous drives). The split was checked by eye on contact sheets.

Writes sub_<split>_thermal.json and sub_<split>_rgb.json: same labels, different image file.
Labels were drawn on the thermal images; boxes are in the same pixel frame for both.

usage: python eval/flir_prep.py align_dir out_dir
"""
import json, os, sys
import xml.etree.ElementTree as ET
import cv2, numpy as np

align, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
J = os.path.join(align, 'JPEGImages')


def load(i):
    r = ET.parse(os.path.join(align, 'Annotations', i + '.xml')).getroot()
    W, H = int(r.find('size/width').text), int(r.find('size/height').text)
    gt = []
    for o in r.findall('object'):
        n = o.find('name').text; b = o.find('bndbox')
        x1, y1, x2, y2 = [float(b.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
        gt.append([{'person': 'pedestrian'}.get(n, n), x1/W, y1/H, (x2-x1)/W, (y2-y1)/H])
    return W, H, gt


for split in ('validation', 'train'):
    ids = [l.strip() for l in open(os.path.join(align, f'align_{split}.txt'))]
    sky = {}
    for i in ids:
        rgb = cv2.imread(os.path.join(J, i.replace('_PreviewData', '_RGB') + '.jpg'), 0)
        sky[i] = float(np.percentile(rgb[:rgb.shape[0] // 4], 50))
    order = sorted(ids); raw = np.array([sky[i] < 130 for i in order])
    night = {i: raw[max(0, k-3):k+4].mean() > 0.5 for k, i in enumerate(order)}
    for mod in ('thermal', 'rgb'):
        sub = {'night': [], 'daytime': []}
        for i in ids:
            W, H, gt = load(i)
            f = i + '.jpeg' if mod == 'thermal' else i.replace('_PreviewData', '_RGB') + '.jpg'
            sub['night' if night[i] else 'daytime'].append({'file': f, 'gt': gt, 'w': W, 'h': H})
        json.dump(sub, open(os.path.join(out, f'sub_{split}_{mod}.json'), 'w'))
    print(split, {k: len(v) for k, v in sub.items()})
