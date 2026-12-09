"""Build the test set: 2,000 night and 500 daytime images from the BDD100K validation split.

Source: a FiftyOne export of BDD100K val on Hugging Face (dgural/bdd100k): samples.json
holds the labels and time of day; images are under data/. By downloading you agree to the
BDD100K license (research and education use). No dataset images are stored in this repo.

usage: python eval/make_subset.py samples.json subset.json img_dir
"""
import json, os, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

samples, out, img_dir = sys.argv[1:4]
s = json.load(open(samples))['samples']
gt = lambda x: [[d['label']] + d['bounding_box'] for d in (x.get('detections') or {}).get('detections', [])]
random.seed(7)
sel = {}
for tod, n in [('night', 2000), ('daytime', 500)]:
    pool = [x for x in s if x.get('timeofday') and x['timeofday']['label'] == tod]
    random.shuffle(pool)
    sel[tod] = [{'file': x['filepath'], 'gt': gt(x), 'w': x['metadata']['width'], 'h': x['metadata']['height']}
                for x in pool[:n]]
json.dump(sel, open(out, 'w'))

os.makedirs(img_dir, exist_ok=True)
URL = 'https://huggingface.co/datasets/dgural/bdd100k/resolve/main/'
def get(f):
    p = os.path.join(img_dir, os.path.basename(f))
    if not os.path.exists(p):
        subprocess.run(['curl', '-sfL', '-o', p, URL + f])
with ThreadPoolExecutor(16) as ex:
    list(ex.map(get, [e['file'] for v in sel.values() for e in v]))
print({k: len(v) for k, v in sel.items()})
