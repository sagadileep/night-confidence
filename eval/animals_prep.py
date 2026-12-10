"""Build a road-animal dataset (YOLO format) from two camera-trap datasets.

Sources (Hugging Face mirrors of LILA BC datasets, CDLA-Permissive-1.0):
  lila-bc-community/missouri-camera-traps   (947 images with boxes; red deer, roe deer, wild boar,
                                             red fox, hare, mouflon ... mostly infrared at night)
  lila-bc-community/ena24-detection         (8,789 images; white-tailed deer, foxes, dog, cat ...)

Classes, chosen for German roads:
  0 deer        red deer, roe deer, white-tailed deer, red brocket deer
  1 wild_boar   wild boar
  2 fox         red fox, grey fox
  3 hare        European hare, eastern cottontail
  4 dog
  5 cat         domestic cat
  6 other       every other animal (so it is still learned as "an animal", not background)
Humans and vehicles are dropped (the main model handles them).

Split: camera traps take bursts of near-identical photos at the same spot. A random split
would put copies of the same scene in training and test. So images are grouped by camera
view (tiny grey thumbnails that look alike = same spot) and whole groups go to train/val/test
(70/10/20). Night = infrared images (no colour).

usage: python eval/animals_prep.py parquet_dir out_dir
"""
import io, json, os, sys, random, glob
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

NAMES = ['deer', 'wild_boar', 'fox', 'hare', 'dog', 'cat', 'other']
MAP = {'red_deer': 0, 'roe_deer': 0, 'white_tailed_deer': 0, 'red_brocket_deer': 0, 'White_Tailed_Deer': 0,
       'wild_boar': 1, 'red_fox': 2, 'Red Fox': 2, 'Grey Fox': 2, 'european_hare': 3, 'Eastern Cottontail': 3,
       'Dog': 4, 'Domestic Cat': 5}
DROP = {'Human', 'Vehicle'}


def thumb(img):
    a = np.asarray(img.convert('L').resize((24, 14)), np.float32)
    a = (a - a.mean()) / (a.std() + 1e-6)
    return a.ravel() / np.sqrt(a.size)


def groups(thumbs, thr=0.92):
    """Union-find: images whose thumbnails correlate above thr share a camera view."""
    n = len(thumbs); parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    T = np.stack(thumbs)
    for i in range(n):
        sim = T[i + 1:] @ T[i]
        for j in np.flatnonzero(sim > thr) + i + 1:
            a, b = find(i), find(j)
            if a != b: parent[a] = b
    return [find(i) for i in range(n)]


def main(pdir, out):
    recs = []
    for f in sorted(glob.glob(os.path.join(pdir, '*.parquet'))):
        pf = pq.ParquetFile(f)
        names = json.loads(pf.metadata.metadata[b'huggingface'])['info']['features']['objects']['category']['feature']['names']
        src = 'mct' if 'mct' in os.path.basename(f) else 'ena'
        for batch in pf.iter_batches(batch_size=64):
            for r in batch.to_pylist():
                try:
                    img = Image.open(io.BytesIO(r['image']['bytes'])); img.load()
                except Exception:
                    continue
                labs = [names[c] for c in r['objects']['category']]
                if any(l in DROP for l in labs):
                    continue
                W, H = img.size
                boxes = [(MAP.get(l, 6), x / W, y / H, w / W, h / H) for l, (x, y, w, h) in zip(labs, r['objects']['bbox'])]
                rgb = np.asarray(img.convert('RGB').resize((64, 36))).astype(int)
                night = bool(np.abs(rgb[..., 0] - rgb[..., 1]).mean() < 4 and np.abs(rgb[..., 1] - rgb[..., 2]).mean() < 4)
                recs.append(dict(id=f'{src}_{r["image_id"]}', src=src, night=night, boxes=boxes,
                                 thumb=thumb(img), bytes=r['image']['bytes']))
        print(f, len(recs), flush=True)
    g = groups([r['thumb'] for r in recs])
    keys = sorted(set(g)); random.seed(5); random.shuffle(keys)
    split_of = {}
    for k, key in enumerate(keys):
        u = k / len(keys)
        split_of[key] = 'test' if u < 0.2 else 'val' if u < 0.3 else 'train'
    # rare species: if a class has 3+ camera views but none in the test split, move one view there
    from collections import defaultdict
    views = defaultdict(set)
    for r, gid in zip(recs, g):
        for b in r['boxes']:
            views[b[0]].add(gid)
    for c in sorted(views, key=lambda c: len(views[c])):
        vs = sorted(views[c])
        tr = [v for v in vs if split_of[v] == 'train']
        if len(vs) >= 3 and tr and not any(split_of[v] == 'test' for v in vs):
            split_of[tr[0]] = 'test'
    meta = {'names': NAMES, 'test': []}
    for sp in ('train', 'val', 'test'):
        for d in ('images', 'labels'):
            os.makedirs(os.path.join(out, sp, d), exist_ok=True)
    for r, gid in zip(recs, g):
        sp = split_of[gid]
        open(os.path.join(out, sp, 'images', r['id'] + '.jpg'), 'wb').write(r['bytes'])
        open(os.path.join(out, sp, 'labels', r['id'] + '.txt'), 'w').write(
            '\n'.join(f'{c} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}' for c, x, y, w, h in r['boxes']))
        if sp == 'test':
            meta['test'].append(dict(file=r['id'] + '.jpg', night=r['night'], src=r['src'], group=int(gid), boxes=r['boxes']))
    with open(os.path.join(out, 'data.yaml'), 'w') as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: train/images\nval: val/images\nnames:\n")
        f.writelines(f'  {i}: {n}\n' for i, n in enumerate(NAMES))
    json.dump(meta, open(os.path.join(out, 'test_meta.json'), 'w'))
    from collections import Counter
    for sp in ('train', 'val', 'test'):
        c = Counter(); n = 0; nn = 0
        for r, gid in zip(recs, g):
            if split_of[gid] == sp:
                n += 1; nn += r['night']; c.update(NAMES[b[0]] for b in r['boxes'])
        print(sp, n, 'images', nn, 'night', dict(c))
    print('camera views (groups):', len(keys))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
