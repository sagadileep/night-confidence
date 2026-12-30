"""The pictures of the all-in-one lesson. Rules: RULES.md. Used by all_in_one_colab.ipynb and rehearsal.py"""
import os, sys, json, glob, random, collections, datetime as dt, hashlib, subprocess, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'thermal_rain')); import rain
KINDS = ['person', 'bike', 'vehicle', 'animal', 'look-alike']; EX = json.load(open(os.path.join(H, '..', 'joined', 'night_exam_drives.json'))); EXAM = rain.CFG['test'] + sum(EX.values(), [])
SNOW = ['Heavy_Snow/2025_02_12_07_26_35', 'Heavy_Snow/2025_02_12_07_31_46', 'Heavy_Snow/2025_02_12_07_32_26', 'Heavy_Snow/2025_02_12_07_34_05', 'Heavy_Snow/2025_02_12_07_54_14', 'Light_Snow/2025_02_12_08_15_05']
far = lambda s: all(abs((rain.when(s) - rain.when(x)).total_seconds()) > 600 for x in EXAM)
DRIVES = [s for s in rain.CFG['all'] if s not in EXAM and far(s)] + SNOW; assert not set(DRIVES) & set(EXAM) and all(far(s) for s in DRIVES)
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def inside(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


# ---------- numbers of a find, the same ruler as in sensor_team/fingerprints.py
def numbers(I, b):
    """warmer than beside it (grey steps), warm from top to bottom (share)"""
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0; mx = np.linspace(x0 - w, x1 + w, 49)[:-1] + w / 32 - .5; my = np.linspace(y0, y1, 41)[:-1] + h / 80 - .5
    G = cv2.remap(I.astype(np.float32), np.tile(mx.astype(np.float32), (40, 1)), np.tile(my.astype(np.float32)[:, None], (1, 48)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    B = G[:, 16:32]; bg = float(np.median(np.concatenate([G[4:36, 3:14].ravel(), G[4:36, 34:45].ravel()]))); hot = max(float(np.percentile(B, 97)) - bg, 1.); T = B > bg + .5 * hot
    return float(np.median(B[4:36, 5:11])) - bg, float((T[4:36, 3:13].any(1)).mean()), hot


# ---------- changes
def around(I, b):
    """middle value of the ring beside the box"""
    w = b[2] - b[0]; y0, y1 = max(int(b[1]), 0), int(b[3]) + 1; L = I[y0:y1, max(int(b[0] - w), 0):max(int(b[0]) - 1, 0)]; R = I[y0:y1, int(b[2]) + 2:int(b[2] + w) + 2]; v = np.concatenate([L.ravel(), R.ravel()]); return float(np.median(v)) if v.size else float(np.median(I))


def jacket(I, b, r, s=1.):
    """a warm person gets a cold jacket: head and legs keep more of their warmth than the torso"""
    h, w = b[3] - b[1], b[2] - b[0]; p = int(.15 * w) + 1; x0, y0, x1, y1 = max(int(b[0]) - p, 0), max(int(b[1]) - 1, 0), min(int(b[2]) + p + 1, I.shape[1]), min(int(b[3]) + 2, I.shape[0])
    if x1 - x0 < 3 or y1 - y0 < 6: return
    g = around(I, b); C = I[y0:y1, x0:x1]; t = (np.arange(y0, y1) - b[1]) / max(h, 1); a = 1 - s * r.uniform(0, .6); keep = 1 - s * (1 - np.interp(t, [0, .13, .24, .5, .62, 1], [r.uniform(.6, 1), r.uniform(.6, 1), r.uniform(.05, .6), r.uniform(.05, .6), r.uniform(.3, 1), r.uniform(.4, 1)])); keep = keep * a
    warm = np.maximum(C - g, 0); I[y0:y1, x0:x1] = C - warm * (1 - keep[:, None])


def weather(I, r, k=1.):
    """less contrast, soft, noisy, sometimes streaks. k: how strong"""
    m = float(np.median(I)); I = cv2.GaussianBlur(I, (0, 0), r.uniform(.3, 1.3)); I = m + (I - m) * (1 - k * r.uniform(.1, .75)); n = np.random.default_rng(r.randrange(10 ** 9)); I = I + n.normal(0, r.uniform(.5, 1 + 3.5 * k), I.shape)
    if r.random() < .4: I = I + cv2.GaussianBlur(n.normal(0, 1, I.shape).astype(np.float32), (0, 0), sigmaX=.6, sigmaY=r.uniform(2, 5)) * r.uniform(1, 10) * k
    return I + r.uniform(-20, 20)


def pair(I, L, r, bank):
    """a second real person close beside a person"""
    P = [b for k, b in L if k == 0 and b[3] - b[1] >= 12 and b[0] > 1 and b[2] < I.shape[1] - 1 and b[3] < I.shape[0] - 1]
    if not P or not bank: return
    b = r.choice(P); h = b[3] - b[1]; Q = [q for q in bank if .6 < q[0].shape[0] / h < 3.]
    if not Q: return
    C, W = r.choice(Q); hh = max(int(h * r.uniform(.88, 1.08)), 8); ww = max(int(C.shape[1] * hh / C.shape[0]), 3); C, W = cv2.resize(C, (ww, hh), interpolation=cv2.INTER_AREA), cv2.resize(W, (ww, hh), interpolation=cv2.INTER_AREA)
    if r.random() < .5: C, W = C[:, ::-1], W[:, ::-1]
    u = (b[0] + b[2]) / 2 + r.choice((-1, 1)) * h * r.uniform(.2, .5); y1 = int(b[3] + h * r.uniform(-.03, .03)); x0, y0 = int(u - ww / 2), y1 - hh; n = [float(x0), float(y0), float(x0 + ww), float(y1)]
    if x0 < 1 or y0 < 1 or x0 + ww >= I.shape[1] - 1 or y1 >= I.shape[0] - 1 or any(k != 0 and inside(n, q) > .3 or iou(n, q) > .6 for k, q in L): return
    g = around(I, b); own = I[max(int(b[1]), 0):int(b[3]) + 1, max(int(b[0]), 0):int(b[2]) + 1]; top = max(float(np.percentile(own, 95)) - g, 8.) * r.uniform(.8, 1.15); S = I[y0:y1, x0:x0 + ww]; I[y0:y1, x0:x0 + ww] = S * (1 - W) + np.maximum(S * .3 + .7 * g, g + C * top) * W; L.append((0, n))


def cut(I, b):
    """a person cut out: warmth from 0 to 1 and how much of each point is person"""
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    if x0 < 1 or y0 < 1 or x1 >= I.shape[1] - 1 or y1 >= I.shape[0] - 1: return None
    C = I[y0:y1, x0:x1].astype(np.float32); g = around(I, b); top = float(np.percentile(C, 95)) - g
    if top < 25: return None
    C = (C - g) / top; W = cv2.GaussianBlur((C > .3).astype(np.float32), (0, 0), max(C.shape[0] / 60, .5)); n, l, s, _ = cv2.connectedComponentsWithStats((C > .3).astype(np.uint8))
    if n < 2 or s[1:, 3].max() < .75 * C.shape[0]: return None                          # one body from head to foot
    return np.clip(C, 0, 1.3), np.clip(W, 0, 1)


def warm(I, b): w, _, hot = numbers(I, b); return w >= 20 and hot >= 45
def cold(I, b): w, _, hot = numbers(I, b); return w < 3
def seen(I, b):
    """is a changed person still there: the warmest parts stand out from what is beside him"""
    w = b[2] - b[0]; y0, y1 = max(int(b[1]), 0), int(b[3]) + 1; J = cv2.GaussianBlur(I.astype(np.float32), (0, 0), max((b[3] - b[1]) / 40, .6)); C = J[y0:y1, max(int(b[0]), 0):int(b[2]) + 1]; S = np.concatenate([J[y0:y1, max(int(b[0] - w), 0):max(int(b[0]) - 1, 0)].ravel(), J[y0:y1, int(b[2]) + 2:int(b[2] + w) + 2].ravel()])
    if S.size < 6: return True
    m = float(np.median(S)); return float(np.percentile(C, 90)) - m > max(7., 1.6 * 1.48 * float(np.median(abs(S - m))))


# ---------- look-alikes: what the old detectors take for a person on the teaching drives
def mine(weights, items, batch=16, device=0):
    """items: {name: picture path}. Finds of both old detectors with strength 0.1 or more"""
    from ultralytics import YOLO
    R = {n: [] for n in items}; N = list(items)
    for w in weights:
        m = YOLO(w)
        for i in range(0, len(N), batch):
            q = [cv2.imread(items[n]) for n in N[i:i + batch]]
            for n, r in zip(N[i:i + batch], m.predict(q, imgsz=rain.SIZE, conf=.1, classes=[0], device=device, verbose=False)): R[n] += [[float(c), *[float(v) for v in b]] for c, b in zip(r.boxes.conf, r.boxes.xyxy)]
            if (i // batch) % 50 == 0: print(f'  look-alikes {i}/{len(N)}', flush=True)
    return R


def sort_out(I, L, F):
    """finds that are no label: look-alike by its numbers, or painted over if it could be a person"""
    out, hide, T = [], [], []
    for q, *b in sorted(F, reverse=True):
        if any(iou(b, t) > .4 for t in T): continue
        T.append(b)
        if any(iou(b, g) > .1 or inside(b, g) > .5 for k, g in L if k in (0, 1)) or b[3] - b[1] < 8: continue
        warm, whole, hot = numbers(I, b); on = any(k == 2 and inside(b, g) > .5 for k, g in L)
        if q < .5 and (warm < 3 or whole < .5 or (on and warm < 20 and whole < .8)): out.append((4, b))      # snow people are faint too, and people stand at cars: only what is clearly none
        else: hide.append(b)
    return out, hide


def paint_over(a, B, L):
    m = np.zeros_like(a)
    for b in B: m[max(int(b[1]) - 2, 0):int(b[3]) + 3, max(int(b[0]) - 2, 0):int(b[2]) + 3] = 1
    for k, b in L: m[max(int(b[1]), 0):int(b[3]) + 1, max(int(b[0]), 0):int(b[2]) + 1] = 0
    return cv2.inpaint(a, m, 3, cv2.INPAINT_TELEA) if m.any() else a


# ---------- animals
def animals(npz, share=dict(car=3, forest=6, bridge=4)):
    z = np.load(npz, allow_pickle=False); J = json.loads(str(z['J'])); e = np.cumsum(z['n']); b = z['b']; c = collections.Counter()
    for i, (s, L) in enumerate(J):
        c[s] += 1
        if c[s] % share[s] == 0: yield f'{s}_{i:05d}', cv2.imdecode(b[e[i] - z['n'][i]:e[i]], 0), [(3, [float(v) for v in q[1:]]) for q in L]


def roads(npz):
    """RWTH roadside set (Aachen, rain, fog, snow) and R-LiViT, cut to our picture size in an earlier run. Films have no names and are left out"""
    M = dict(Fussgaenger=0, person=0, Fahrradfahrer=1, Rollerfahrer=1, Fahrrad=1, bicycle=1, bicylce=1, Motorrad=1, motorcycle=1, motorcylce=1, PKW=2, car=2, Bus=2, bus=2, LKW=2, lkw=2, truck=2); M['E-Scooter'] = M['e-scooter'] = 1; z = np.load(npz, allow_pickle=False); J = json.loads(str(z['J'])); e = np.cumsum(z['n']); b = z['b']
    for i, (q, p, _) in enumerate(J):
        if 'film' in p or any(k[0] not in M for k in q): continue
        if 'xTB1' in p and any(k[0].lower().startswith(('bic', 'motor')) for k in q): continue      # there a rider is only named as his bike
        if not q and i % 3: continue
        yield f'road_{i:05d}', cv2.imdecode(b[e[i] - z['n'][i]:e[i]], 0), [(M[k[0]], [float(v) for v in k[1:]]) for k in q]


# ---------- all pictures once
def build(root, out, flir_items, flir_dir, npz, road, weights, step=6, drives=None, device=0, every=1):
    im, lb = os.path.join(out, 'images'), os.path.join(out, 'labels'); os.makedirs(im, exist_ok=True); os.makedirs(lb, exist_ok=True); r = random.Random(11); np.random.seed(11); c = collections.Counter(); IT = {}; LA = {}
    for s in drives or DRIVES:
        F = rain.frames(s, root); K = [k for k in range(0, len(F)) if k % step == 0 or (k % 2 == 0 and 'Pedestrian' in [str(x) for x in F[k]['annos']['name']])]; P = rain.many([F[k]['sensor']['thermal_left_path'] for k in K], root)      # pictures with people twice as dense
        for k, p in zip(K, P):
            if p is None: continue
            a = F[k]['annos']; L = []
            for n, b in zip(a['name'], a['gt_boxes_thermal']):
                x = [max(0., b[0]), max(0., b[1]), min(480., b[0] + b[2]), min(384., b[1] + b[3])]
                if str(n) in rain.MAP and x[2] - x[0] >= 2 and x[3] - x[1] >= 3 and (x[2] - x[0]) * (x[3] - x[1]) >= .4 * b[2] * b[3]: L.append((rain.MAP[str(n)], [float(v) for v in x]))
            n = s.replace('/', '_') + f'_{k:04d}'; IT[n] = p; LA[n] = L
        if len(IT) % 7 == 0: print('drives:', len(IT), 'pictures', flush=True)
    print('Korean drives', len(IT), flush=True)
    for e in flir_items:
        p = os.path.join(flir_dir, e['file']); a = cv2.imread(p, 0)
        if a is None: continue
        h, w = a.shape; IT['flir_' + os.path.splitext(e['file'])[0]] = p; LA['flir_' + os.path.splitext(e['file'])[0]] = [({'pedestrian': 0, 'bicycle': 1, 'car': 2}[l], [x * w, y * h, (x + u) * w, (y + v) * h]) for l, x, y, u, v in e['gt'] if l in ('pedestrian', 'bicycle', 'car')]
    os.makedirs(out + '/road', exist_ok=True)
    for i, (n, a, L) in enumerate(roads(road)):
        if i % every: continue
        IT[n] = f'{out}/road/{n}.png'; cv2.imwrite(IT[n], a); LA[n] = L
    for n in list(IT):                                     # by day people can be colder than the street: such pictures teach the wrong thing
        P = [b for k, b in LA[n] if k == 0 and b[3] - b[1] >= 12]
        if P and np.mean([cold(cv2.imread(IT[n], 0), b) for b in P]) > .5: del IT[n], LA[n]; c['left out, people cold'] += 1
    print('all roads', len(IT), 'left out', c['left out, people cold'], flush=True); FD = mine(weights, IT, device=device); bank = []
    for n, p in IT.items():                                # clean people for the pairs
        a = cv2.imread(p, 0)
        for k, b in LA[n]:
            if k == 0 and b[3] - b[1] >= 30 and warm(a, b) and .25 < (b[2] - b[0]) / (b[3] - b[1]) < .7 and len(bank) < 1500:
                q = cut(a, b)
                if q: bank.append(q)
    print('people to set beside others', len(bank), flush=True); LIST = []
    def put(n, a, L):
        h, w = a.shape; T = []
        for k, b in L:
            x0, y0, x1, y1 = max(b[0], 0), max(b[1], 0), min(b[2], w), min(b[3], h)
            if x1 - x0 >= 2 and y1 - y0 >= 3: T.append(f'{k} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}'); c[KINDS[k]] += 1
        f = os.path.join(im, n + '.jpg'); cv2.imwrite(f, a, [1, 95]); open(os.path.join(lb, n + '.txt'), 'w').write('\n'.join(T)); LIST.append(f); c['pictures'] += 1
    for n, p in IT.items():
        a = cv2.imread(p, 0); L = LA[n]; X, hide = sort_out(a, L, FD[n]); c['painted over'] += len(hide); a = paint_over(a, hide, L); L = L + X; put(n, a, L); ppl = any(k == 0 for k, _ in L); wet = n.startswith(('Light', 'Heavy', 'Fog'))
        W = [b for k, b in L if k == 0 and b[3] - b[1] >= 10 and warm(a, b)]; allwarm = ppl and len(W) == sum(k == 0 for k, _ in L)
        for v in range(2 if allwarm and not n.startswith('flir') else 1 if allwarm or (not ppl and r.random() < .15) else 0):      # changed copies: pair, cold jackets, weather
            for t in range(5):                             # a changed person must still be there, else once more and milder
                I, M, k_ = a.astype(np.float32), list(L), 1 - .18 * t
                if ppl and r.random() < .6: pair(I, M, r, bank)
                n_j = 0
                if ppl and r.random() < .85:
                    for k, b in M:
                        if k == 0 and r.random() < .8: jacket(I, b, r, k_); n_j += 1
                if r.random() < (.35 if wet else .75) or not ppl: I = weather(I, r, k_)
                if all(seen(np.clip(I, 0, 255), b) for k, b in M if k == 0): break
            else: c['copies dropped'] += 1; continue
            c['pairs'] += len(M) > len(L); c['jackets'] += n_j; put(f'{n}_w{v}', np.clip(I, 0, 255).astype(np.uint8), M)
    for n, a, L in animals(npz): put(n, a, L)
    open(os.path.join(out, 'all.txt'), 'w').write('\n'.join(LIST)); open(os.path.join(out, 'all_v.txt'), 'w').write('\n'.join(LIST[::60])); open(os.path.join(out, 'all.yaml'), 'w').write(f'path: {os.path.abspath(out)}\ntrain: all.txt\nval: all_v.txt\nnames: {KINDS}\n')
    print('lesson:', dict(c), flush=True); return dict(c)


def widen(src, dst):
    """the rain detector knows three kinds; two more places are added, what it knows stays exactly the same"""
    import torch; from ultralytics import YOLO; from ultralytics.nn.tasks import DetectionModel
    m = YOLO(src); y = dict(m.model.yaml); y['nc'] = 5; n = DetectionModel(y, ch=3, nc=5, verbose=False); a, b = m.model.float().state_dict(), n.state_dict()
    for k in b:
        if k in a and a[k].shape == b[k].shape: b[k] = a[k].clone()
        else:
            assert k in a and a[k].shape[0] == 3 and b[k].shape[0] == 5 and a[k].shape[1:] == b[k].shape[1:], k; t = b[k].clone(); t[:3] = a[k]; t[3] = a[k][0]; t[4] = a[k][0]
            if t.ndim == 1: t[3:] -= 4.                    # the two new kinds start silent
            b[k] = t
    n.load_state_dict(b); n.names = dict(enumerate(KINDS)); n.nc = 5; n.args = m.model.args; torch.save(dict(model=n.half(), epoch=-1, optimizer=None, ema=None, train_args={}, date='', version=''), dst); return dst


def exam_finds(weights, root, device=0, every=1):
    """all kinds, all pictures of the 42 exam drives"""
    from ultralytics import YOLO
    m = YOLO(weights); R = {}
    for i, s in enumerate(EXAM):
        F = rain.frames(s, root); K = list(range(0, len(F), every)); P = rain.many([F[k]['sensor']['thermal_left_path'] for k in K], root)
        for k, p in zip(K, P):
            if p is None: R[f'{s}/{k}'] = []; continue
            r = m.predict(cv2.cvtColor(cv2.imread(p, 0), cv2.COLOR_GRAY2BGR), imgsz=(768, 960), conf=.02, device=device, verbose=False)[0]; R[f'{s}/{k}'] = [[round(float(q), 3), int(c), *[round(float(v), 1) for v in b]] for q, c, b in zip(r.boxes.conf, r.boxes.cls, r.boxes.xyxy)]
        print('exam', i + 1, 'of', len(EXAM), s, flush=True)
    return R


def fetch(repo, name, dst, branch='ckpt/far1-in'):
    """animals (car.npz) and roads (roads4.npz) lie in pieces on a GitHub branch of an earlier run"""
    if os.path.exists(dst): return dst
    g = lambda *a, **k: subprocess.run(['git', '-C', repo, *a], check=True, capture_output=True, **k).stdout
    g('fetch', '-q', '--depth', '1', 'origin', branch); N = sorted(l.split('\t')[1] for l in g('ls-tree', '-r', 'FETCH_HEAD').decode().splitlines() if os.path.basename(l.split('\t')[1]).startswith(name + '.')); assert len(N) == PIECES[name][0], f'STOP: {name} incomplete on {branch}: {N}'
    with open(dst + '.p', 'wb') as o:
        for n in N: o.write(g('cat-file', 'blob', f'FETCH_HEAD:{n}'))
    os.replace(dst + '.p', dst); h = hashlib.sha256(open(dst, 'rb').read()).hexdigest(); assert h == PIECES[name][1], f'STOP: {name} is damaged'; return dst
PIECES = {'car.npz': (6, 'c15b8f77efa2e077f059b409c24dcd247096d8a28ab6770629744b1e42ed3d94'), 'roads4.npz': (7, 'd9e7677ad4879e37cb08ffb7bb001ca592bd8b45d5a9991cab75d9a54a2cc7af')}
