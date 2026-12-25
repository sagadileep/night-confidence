"""Data, training and test detections for the thermal rain run. Used by rain_colab.ipynb."""
import collections, concurrent.futures as cf, datetime as dt, glob, json, os, pickle, random, shutil, time, urllib.error, urllib.request as u
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
B = 'https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/resolve/main/'
CFG = json.load(open(os.path.join(HERE, 'drives.json')))        # {'test': [...], 'all': [...]}
NAMES = ['person', 'bike', 'vehicle']; MAP = {'Pedestrian': 0, 'Bike': 1, 'Vehicle': 2}
SIZE = 960; ROUNDS = 14; STEP = 4


class Safe(pickle.Unpickler):
    """only plain numbers and arrays may come out of a downloaded label file"""
    def find_class(s, m, n):
        if m.split('.')[0] == 'numpy' and n in ('_reconstruct', 'ndarray', 'dtype', 'scalar', '_frombuffer', 'str_'): return super().find_class(m, n)
        if m == '_codecs' and n == 'encode': return super().find_class(m, n)
        raise pickle.UnpicklingError(f'{m}.{n}')


def get(p, root):
    q = os.path.join(root, p)
    if os.path.exists(q) and os.path.getsize(q): return q
    os.makedirs(os.path.dirname(q), exist_ok=True)
    for k in range(9):
        try:
            b = u.urlopen(B + p, timeout=60).read(); open(q + '.p', 'wb').write(b); os.replace(q + '.p', q); return q
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            time.sleep(min(15 * (k + 1), 90) if e.code == 429 else 2 ** min(k, 5))
        except Exception: time.sleep(2 ** min(k, 5))
    raise RuntimeError(f'cannot download {p}: wait a few minutes and Run all again')


def many(L, root, n=6):
    with cf.ThreadPoolExecutor(n) as x: return list(x.map(lambda p: get(p, root), L))


def when(s): return dt.datetime.strptime(s.split('/')[1], '%Y_%m_%d_%H_%M_%S')
def wet(s): return not s.startswith('Clear')
def train_drives():
    t = [when(s) for s in CFG['test']]
    return [s for s in CFG['all'] if s not in CFG['test'] and all(abs((when(s) - x).total_seconds()) > 600 for x in t)]


def frames(s, root): return Safe(open(get(f'{s}/label.pkl', root), 'rb')).load()['info']


def fade(t, r):
    """what rain does to a heat picture: little contrast, soft, noisy"""
    t = t.astype(np.float32); m = float(np.median(t)); t = cv2.GaussianBlur(t, (0, 0), r.uniform(.4, 1.5)); t = m + (t - m) * r.uniform(.12, .5) + r.uniform(-25, 25)
    return np.clip(t + np.random.default_rng(r.randrange(10 ** 9)).normal(0, r.uniform(.5, 2.), t.shape), 0, 255).astype(np.uint8)


def flir(folder, every=2):
    """FLIR heat pictures of the training part, every second one"""
    import xml.etree.ElementTree as ET
    ids = sorted(l.strip() for l in open(os.path.join(folder, 'align_train.txt')) if l.strip())[::every]; o = []
    for i in ids:
        r = ET.parse(os.path.join(folder, 'Annotations', i + '.xml')).getroot(); W, H = int(r.find('size/width').text), int(r.find('size/height').text); gt = []
        for b in r.findall('object'):
            n = b.find('name').text; x0, y0, x1, y1 = [float(b.find('bndbox').find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')]; gt.append([{'person': 'pedestrian'}.get(n, n), x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
        o.append(dict(file=i + '.jpeg', gt=gt))
    return o


def build(root, out, flir_items=(), flir_dir='', step=STEP, drives=None):
    """pictures and labels once; the two lists (A.txt, B.txt) decide who sees what"""
    im, lb = os.path.join(out, 'images'), os.path.join(out, 'labels'); os.makedirs(im, exist_ok=True); os.makedirs(lb, exist_ok=True)
    r = random.Random(7); A, Bx = [], []; c = collections.Counter()
    def put(name, img, lines):
        p = os.path.join(im, name + '.jpg'); cv2.imwrite(p, img, [1, 95]); open(os.path.join(lb, name + '.txt'), 'w').write('\n'.join(lines)); return p
    def add(name, img, lines, dry):
        p = put(name, img, lines); Bx.append(p); c['wet' if not dry else 'dry'] += 1
        if dry:
            A.append(p)
            if r.random() < .35: Bx.append(put(name + '_f', fade(img, r), lines)); c['faded'] += 1
    for e in flir_items:
        img = cv2.imread(os.path.join(flir_dir, e['file']), 0)
        L = [f"{ {'pedestrian': 0, 'bicycle': 1, 'car': 2}[l]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}" for l, x, y, w, h in e['gt'] if l in ('pedestrian', 'bicycle', 'car')]
        if img is not None: add('flir_' + os.path.splitext(e['file'])[0], img, L, True)
    for s in (drives or train_drives()):
        F = frames(s, root); K = list(range(0, len(F), step)); P = many([F[k]['sensor']['thermal_left_path'] for k in K], root)
        for k, p in zip(K, P):
            if p is None: continue
            img = cv2.imread(p, 0); H, W = img.shape; a = F[k]['annos']; L = []
            for n, b in zip(a['name'], a['gt_boxes_thermal']):
                x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[0] + b[2]), min(H, b[1] + b[3])
                if str(n) not in MAP or x1 - x0 < 2 or y1 - y0 < 3 or (x1 - x0) * (y1 - y0) < .4 * b[2] * b[3]: continue
                L.append(f'{MAP[str(n)]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}'); c[('wet ' if wet(s) else 'dry ') + str(n)] += 1
            add(s.replace('/', '_') + f'_{k:04d}', img, L, not wet(s))
        shutil.rmtree(os.path.join(root, s, 'rectified_THERMAL_L'), ignore_errors=True)
    # same number of pictures per round for both, so B does not simply train longer
    n = max(len(A), len(Bx)); A2 = (A * (n // len(A) + 1))[:n]
    for k, L in (('A', A2), ('B', Bx)):
        open(os.path.join(out, k + '.txt'), 'w').write('\n'.join(L)); v = (A if k == 'A' else Bx)[::40]
        open(os.path.join(out, k + '_v.txt'), 'w').write('\n'.join(v))
        open(os.path.join(out, k + '.yaml'), 'w').write(f'path: {os.path.abspath(out)}\ntrain: {k}.txt\nval: {k}_v.txt\nnames: {NAMES}\n')
    print('pictures', len(A), 'dry,', len(Bx), 'with rain and faded;', dict(c), flush=True); return dict(c)


PART = 45_000_000            # GitHub refuses files over 100 MB; the training state is about 112 MB


def cut(src, keep, arm):
    """the training state in pieces, so that GitHub takes it"""
    d = open(src, 'rb').read(); n = -(-len(d) // PART)
    for k in range(n): open(os.path.join(keep, f'{arm}_last.part{k}of{n}'), 'wb').write(d[k * PART:(k + 1) * PART])
    for f in glob.glob(os.path.join(keep, f'{arm}_last*')):
        if not f.endswith(f'of{n}'): os.remove(f)


def join(keep, arm, dst):
    P = sorted(glob.glob(os.path.join(keep, f'{arm}_last.part*')))
    if not P: return False
    n = int(P[0].rsplit('of', 1)[1])
    if len(P) != n: raise RuntimeError(f'STOP: save point of {arm} is incomplete ({len(P)} of {n} pieces). Not starting over.')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, 'wb') as o:
        for p in P: o.write(open(p, 'rb').read())
    return True


def train(arm, data, keep, save, rounds=ROUNDS, size=SIZE, batch=16, device=0, every=2, start='yolov8s.pt', more=None):
    """keep: folder that is saved to GitHub. Continues from this Colab session if it is still there, else from GitHub."""
    from ultralytics import YOLO
    done, last = os.path.join(keep, f'{arm}.pt'), os.path.join(os.path.abspath('runs_rain'), arm, 'weights', 'last.pt')
    if os.path.exists(done): print(arm, 'already trained'); return done
    def cb(t):
        e = t.epoch + 1
        if e % every == 0 and e < t.epochs:
            cut(str(t.last), keep, arm)
            try: save(f'{arm} round {e}')
            except Exception as x: print(f'NOT SAVED to GitHub after round {e}: {x}. Training goes on and tries again after {every} rounds. Keep this tab open.', flush=True)
    if os.path.exists(last) or join(keep, arm, last):
        print(f'{arm}: continuing the training that was started'); m = YOLO(last); m.add_callback('on_model_save', cb); m.train(resume=True)
    else:
        m = YOLO(start); m.add_callback('on_model_save', cb)
        m.train(data=os.path.join(data, arm + '.yaml'), epochs=rounds, imgsz=size, batch=batch, device=device, cos_lr=True, close_mosaic=4, patience=0, seed=1,
                hsv_h=0, hsv_s=0, hsv_v=.3, project=os.path.abspath('runs_rain'), name=arm, exist_ok=True, workers=2, plots=False, **(more or {}))
    f = str(m.trainer.last)
    from ultralytics.utils.torch_utils import strip_optimizer
    shutil.copy(f, done); strip_optimizer(done)
    for p in glob.glob(os.path.join(keep, f'{arm}_last*')): os.remove(p)
    shutil.copy(os.path.join(os.path.dirname(os.path.dirname(f)), 'results.csv'), os.path.join(keep, f'{arm}_rounds.csv')); save(f'{arm} finished'); return done


def one(data):
    """arm C: same pictures as B, but it keeps the 80 names of the old detector (0 person, 1 bicycle, 2 car), so nothing it knows is thrown away"""
    from ultralytics import YOLO
    n = YOLO(os.path.join(HERE, 'start.pt')).names; y = open(os.path.join(data, 'B.yaml')).read(); y = y[:y.index('names:')] + f'names: {[n[k] for k in range(len(n))]}\n'
    open(os.path.join(data, 'C.yaml'), 'w').write(y)


def detect(weights, root, step=3, device=0):
    """every detection on the test drives, same pictures as the night count"""
    from ultralytics import YOLO
    m = YOLO(weights); R = {}
    for s in CFG['test']:
        F = frames(s, root); K = list(range(0, len(F), step)); P = many([F[k]['sensor']['thermal_left_path'] for k in K], root)
        for k, p in zip(K, P):
            if p is None: continue
            r = m.predict(cv2.cvtColor(cv2.imread(p, 0), cv2.COLOR_GRAY2BGR), imgsz=SIZE, conf=.03, classes=[0, 1], device=device, verbose=False)[0]
            R[f'{s}/{k}'] = [[round(float(q), 3), int(c), *[round(float(v), 1) for v in b]] for q, c, b in zip(r.boxes.conf, r.boxes.cls, r.boxes.xyxy)]
        print(s, len(R), flush=True)
    return R


def score(R, root):
    """the rules of the night count; R: detections of one detector"""
    def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
    G, FA, L = [], [], {}
    for key, D in R.items():
        s, k = key.rsplit('/', 1)
        if s not in L: L[s] = frames(s, root)
        a = L[s][int(k)]['annos']; gt = []
        for n, g, br, bt in zip(a['name'], a['gt_boxes_livox'], a['gt_boxes_rgb'], a['gt_boxes_thermal']):
            if str(n) not in ('Pedestrian', 'Bike'): continue
            c, t = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in (br, bt)]; d = float(np.hypot(g[0], g[1]))
            gt.append([t, d, d <= 60 and c[0] >= -2 and c[2] <= 1922 and c[1] >= -2 and c[3] <= 1202 and t[0] >= -1 and t[2] <= 481 and t[1] >= -1 and t[3] <= 385, 0.])
        D = sorted(D, key=lambda x: -x[0]); used = set(); ug = set()
        for o, c, i, j in sorted(((iou(x[2:], g[0]), x[0], i, j) for i, g in enumerate(gt) for j, x in enumerate(D)), key=lambda t: -t[1]):
            if o >= .3 and i not in ug and j not in used: ug.add(i); used.add(j); gt[i][3] = c
        for j, x in enumerate(D):
            if j in used or any(iou(x[2:], g[0]) > .1 for g in gt) or any(iou(x[2:], D[m][2:]) > .3 for m in range(j)): continue
            FA.append(x[0])
        G += [(s, g[1], g[3]) for g in gt if g[2]]
    N = len(R); FA.sort(reverse=True); th = max(.03, FA[int(.1 * N)] if len(FA) > .1 * N else .03); o = dict(pictures=N, threshold=th)
    for nm, f in (('all', lambda g: True), ('rain', lambda g: wet(g[0])), ('dry', lambda g: not wet(g[0])), ('0-15 m', lambda g: g[1] < 15), ('15-30 m', lambda g: 15 <= g[1] < 30), ('30-60 m', lambda g: g[1] >= 30)):
        q = [g[2] > th for g in G if f(g)]; o[nm] = [round(float(np.mean(q)), 3) if q else None, len(q)]
    o['drives'] = {s: round(float(np.mean([g[2] > th for g in G if g[0] == s])), 2) for s in sorted({g[0] for g in G})}; return o
