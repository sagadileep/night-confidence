"""Teaching people that are far away, small and pale in the heat picture. Two versions from one run:
  open.pt    only pictures whose licence allows sharing the detector (FLIR, DSERT-RoLL, ZUT)
  french.pt  goes on from open.pt with the LYNRED pictures. Private: research only, never published, never in a vehicle.
The exam part of LYNRED is never used for teaching: its own test part, the summer country road (up to 250 m) and the winter town.
usage: python people.py data|open|french|exam"""
import sys, os, json, glob, random, shutil, zipfile, time, collections, subprocess, urllib.request as U, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import rain
B = os.environ.get('NC_HOME', H); P = B + '/people'; RES = os.environ.get('RES', B + '/results'); LY = os.environ.get('LYNRED', H + '/../lynred'); TINY = int(os.environ.get('TINY', '0'))
IM, LB = P + '/set/images', P + '/set/labels'; SIZE = 960
DET, RNG = LY + '/LYNRED_multimodal_detection_V2.zip', LY + '/LYNRED_range_estimation_V2.zip'
CLS = {'person': 0, 'bicycle': 1, 'car': 2, 'motorcycle': 3, 'truck': 2, 'bus': 2, 'construction machine': 2}
EXAM = ('summer/rural/', 'winter/urban/'); say = lambda *a: print(*a, flush=True)
night = json.load(open(H + '/night_exam_drives.json')); NIGHT = [n for v in night.values() for n in v]


def drives():
    t = [rain.when(s) for s in NIGHT + rain.CFG['test']]; return [s for s in rain.CFG['all'] if s not in NIGHT + rain.CFG['test'] and all(abs((rain.when(s) - x).total_seconds()) > 600 for x in t)]
def put_labels(name, shape, L):
    """L: class, x0, y0, x1, y1 in picture points"""
    h, w = shape[:2]; o = []
    for c, x0, y0, x1, y1 in L:
        x0, x1, y0, y1 = max(x0, 0), min(x1, w), max(y0, 0), min(y1, h)
        if x1 - x0 > 1 and y1 - y0 > 2.9: o.append(f'{c} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}')
    open(f'{LB}/{name}.txt', 'w').write('\n'.join(o))
def put(name, im, L): cv2.imwrite(f'{IM}/{name}.jpg', im, [1, 95]); put_labels(name, im.shape, L)
def read(name):
    im = cv2.imread(f'{IM}/{name}.jpg', 0); h, w = im.shape; L = []
    for l in open(f'{LB}/{name}.txt'):
        c, x, y, a, b = map(float, l.split()); L.append([int(c), (x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h])
    return im, L
def pales(im, L, r):
    """a pale copy in which every person can still just be seen, or None"""
    for _ in range(5):
        q = rain.fade(im, r).astype(np.float32); ok = True
        for c, x0, y0, x1, y1 in L:
            if c > 1: continue
            x0, y0, x1, y1 = int(max(x0, 0)), int(max(y0, 0)), int(x1) + 1, int(y1) + 1; w, h = x1 - x0, y1 - y0; o = q[max(y0 - h // 3, 0):y1 + h // 3, max(x0 - w, 0):x1 + w]; i = q[y0:y1, x0:x1]
            if i.size and max(np.percentile(i, 92) - np.median(o), np.median(o) - np.percentile(i, 8)) < 5.5: ok = False; break
        if ok: return np.clip(q, 0, 255).astype(np.uint8)
def more(names, tag, r, pale=.32, far=.28):
    """pale copies (what rain, snow and dirt do to a heat picture), and four pictures on one sheet: everybody half as big, as if twice as far away"""
    O = []
    for n in names:
        if r.random() < pale:
            im, L = read(n); f = pales(im, L, r)
            if f is not None: put(f'{n}_p', f, L); O.append(f'{n}_p')
    for k in range(int(len(names) * far)):
        S = np.full((512, 640), 110, np.uint8); L = []
        for j, n in enumerate(r.sample(names, 4)):
            im, l = read(n); z = min(320 / im.shape[1], 256 / im.shape[0]); a, b = int(im.shape[1] * z), int(im.shape[0] * z); x, y = (j % 2) * 320 + (320 - a) // 2, (j // 2) * 256 + (256 - b) // 2; S[y:y + b, x:x + a] = cv2.resize(im, (a, b), interpolation=cv2.INTER_AREA); L += [[c, x0 * z + x, y0 * z + y, x1 * z + x, y1 * z + y] for c, x0, y0, x1, y1 in l]
        f = pales(S, L, r) if r.random() < .4 else None; S = S if f is None else f
        q = f'{tag}_far{k}'; put(q, S, L); O.append(q)
    return O
def vehicles(names):
    """sets that name only people: the old detector adds the vehicles it is sure about, so that nobody learns 'a car is nothing'"""
    import torch; from ultralytics import YOLO; m = YOLO(H + '/start.pt'); k = 0; t = time.time()
    for a in range(0, len(names), 32):
        N = names[a:a + 32]
        for n, r in zip(N, m.predict([f'{IM}/{n}.jpg' for n in N], imgsz=640, conf=.5, classes=[1, 2, 3, 5, 7], device=0 if torch.cuda.is_available() else 'cpu', verbose=False)):
            L = [f"{ {1: 1, 2: 2, 3: 3, 5: 2, 7: 2}[int(c)]} " + ' '.join(f'{v:.6f}' for v in b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist())]; k += len(L)
            if L: q = open(f'{LB}/{n}.txt').read().strip(); open(f'{LB}/{n}.txt', 'w').write('\n'.join(([q] if q else []) + L))
        if a % 1600 == 0 and a: say(f'  vehicles named in {a} of {len(names)}')
    say('vehicles named:', k)
def load(url, f, size):
    for k in range(40):
        have = os.path.getsize(f + '.part') if os.path.exists(f + '.part') else 0
        if have >= size: break
        try:
            with U.urlopen(U.Request(url, headers={'Range': f'bytes={have}-'}), timeout=60) as x, open(f + '.part', 'ab' if x.status == 206 else 'wb') as o:
                t = time.time()
                while b := x.read(1 << 20):
                    o.write(b)
                    if time.time() - t > 20: t = time.time(); say(f'  FLIR {o.tell() / 1e9:.2f} of {size / 1e9:.2f} GB')
        except Exception as e: say('  again:', repr(e)[:90]); time.sleep(8)
    assert os.path.getsize(f + '.part') == size, 'FLIR pictures did not load'; os.replace(f + '.part', f)


def data():
    if os.path.exists(P + '/data.done'): say('teaching pictures are ready'); return
    for d in (IM, LB): os.makedirs(d, exist_ok=True)
    r = random.Random(27); f = P + '/open.json'
    if not os.path.exists(f):
        if not os.path.exists(P + '/align/align_train.txt'):
            z = P + '/aligned.zip'; os.path.exists(z) or load('https://huggingface.co/datasets/jsonhash/FLIR_aligned/resolve/main/aligned.zip', z, 1358345083)
            with zipfile.ZipFile(z) as q: [q.extract(n, P) for n in q.namelist() if n.endswith('.txt') or '/Annotations/' in n or 'PreviewData' in n]
            os.remove(z)
        N = []
        for e in rain.flir(P + '/align', 1)[:TINY or None]:
            im = cv2.imread(f"{P}/align/JPEGImages/{e['file']}", 0)
            if im is None: continue
            h, w = im.shape; n = 'flir_' + os.path.splitext(e['file'])[0]; put(n, im, [[{'pedestrian': 0, 'bicycle': 1, 'car': 2}[c], x * w, y * h, (x + a) * w, (y + b) * h] for c, x, y, a, b in e['gt'] if c in ('pedestrian', 'bicycle', 'car')]); N.append(n)
        say('FLIR (USA):', len(N)); S = drives(); S = S[::max(len(S) // 2, 1)][:2] if TINY else S; a = len(N)
        for i, s in enumerate(S):
            F = rain.frames(s, P + '/dsert'); K = list(range(0, len(F), 4)); Q = rain.many([F[k]['sensor']['thermal_left_path'] for k in K], P + '/dsert', 4)
            for k, p in zip(K, Q):
                if p is None: continue
                im = cv2.imread(p, 0); H_, W = im.shape; A = F[k]['annos']; L = []
                for n, b in zip(A['name'], A['gt_boxes_thermal']):
                    x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[0] + b[2]), min(H_, b[1] + b[3])
                    if str(n) in rain.MAP and x1 - x0 >= 2 and y1 - y0 >= 3 and (x1 - x0) * (y1 - y0) >= .4 * b[2] * b[3]: L.append([rain.MAP[str(n)], x0, y0, x1, y1])
                n = s.replace('/', '_') + f'_{k:04d}'; put(n, im, L); N.append(n)
            shutil.rmtree(f'{P}/dsert/{s}/rectified_THERMAL_L', ignore_errors=True)
            if i % 10 == 9: say(f'  drives {i + 1} of {len(S)}')
        say('DSERT-RoLL (Korea):', len(N) - a); a = len(N); z = LY + '/../zut_train.zip'
        if os.path.exists(z):
            z = zipfile.ZipFile(z); have = set(z.namelist())
            for f_ in sorted(n for n in have if n.endswith('.jpg'))[::1500 if TINY else 1]:
                im = cv2.imdecode(np.frombuffer(z.read(f_), np.uint8), 0); h, w = im.shape; t = f_[:-4] + '.txt'; L = [[{8: 16}.get(int(v[0]), 0), *[float(q) for q in v[1:]]] for v in (l.split() for l in (z.read(t).decode().split('\n') if t in have else [])) if len(v) == 5 and int(v[0]) in (0, 1, 3, 4, 5, 8)]
                n = 'zut_' + f_[6:-4].replace('/', '_'); put(n, im, [[c, (x - p / 2) * w, (y - q / 2) * h, (x + p / 2) * w, (y + q / 2) * h] for c, x, y, p, q in L]); N.append(n)
            vehicles(N[a:]); say('ZUT (Germany):', len(N) - a)
        X = more(N, 'open', r); say('pale and far copies:', len(X)); json.dump(dict(plain=N, more=X), open(f, 'w'))
    O = json.load(open(f)); Z = zipfile.ZipFile(DET); J = json.load(Z.open('detection_dataset/metadata/ir_train.json')); nm = {c['id']: c['name'] for c in J['categories']}; by = collections.defaultdict(list); N = []
    [by[a['image_id']].append(a) for a in J['annotations']]
    for i in J['images'][::max(len(J['images']) // TINY, 1) if TINY else 1]:
        im = cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/' + i['file_name']), np.uint8), 0); n = 'ly_' + i['file_name'][:-4]; put(n, im, [[CLS[nm[a['category_id']]], a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2], a['bbox'][1] + a['bbox'][3]] for a in by[i['id']] if nm[a['category_id']] in CLS]); N.append(n)
    say('LYNRED road pictures:', len(N)); T = json.load(open(J_())); s = collections.defaultdict(list); A = collections.defaultdict(list); [A[a['image_id']].append(a['bbox']) for a in T['annotations']]
    [s[os.path.dirname(i['file_name'])].append(i) for i in T['images'] if A[i['id']]]; Z = zipfile.ZipFile(RNG); a = len(N); q = [k for k in sorted(s) if not any(e in k for e in EXAM)]; q = q[::max(len(q) // 4, 1)] if TINY else q
    for j, k in enumerate(q):
        L = s[k]; m = 3 if TINY else 45 if k.startswith('vga') else 20
        for i in L[::max(len(L) // m, 1)][:m]:
            im = cv2.imdecode(np.frombuffer(Z.read('range_dataset/8bits/' + i['file_name']), np.uint8), 0); n = 'rg_' + i['file_name'][:-4].replace('/', '_'); put(n, im, [[0, b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in A[i['id']]]); N.append(n)
        if j % 30 == 29: say(f'  crossings {j + 1} of {len(q)}')
    vehicles(N[a:]); say('LYNRED crossings 10 to 150 m:', len(N) - a); X = more(N, 'french', r, .28, .15); w = O['plain'] + O['more']
    for n, L in (('open', w), ('french', r.sample(w, int(len(w) * .55)) + N + X)):
        r.shuffle(L); open(f'{P}/{n}.txt', 'w').write('\n'.join(f'{IM}/{x}.jpg' for x in L)); open(f'{P}/{n}_v.txt', 'w').write('\n'.join(f'{IM}/{x}.jpg' for x in L[::max(len(L) // 60, 1)])); say(n, 'version:', len(L), 'pictures a round')
        from ultralytics import YOLO
        k = YOLO(H + '/start.pt').names; open(f'{P}/{n}.yaml', 'w').write(f'path: {P}\ntrain: {n}.txt\nval: {n}_v.txt\nnames: {[k[i] for i in range(len(k))]}\n')
    open(P + '/data.done', 'w').write('ok')
def J_():
    f = P + '/range_labels.json'
    if not os.path.exists(f): open(f + '.p', 'wb').write(zipfile.ZipFile(RNG).read('range_dataset/metadata/labels.json')); os.replace(f + '.p', f)
    return f


def teach(arm, start, rounds, lr):
    import torch, ultralytics; from ultralytics import YOLO; import ultralytics.engine.trainer as E
    E.check_amp = lambda m: True; done = f'{P}/{arm}.pt'; last = f'{P}/runs/{arm}/weights/last.pt'; out = RES + ('/private' if arm == 'french' else ''); os.makedirs(out, exist_ok=True)
    if not os.path.exists(done):
        c = dict(t=0, n=0)
        def go(t): [m.eval() for m in t.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]; c['t'] = c['t'] or time.time()
        def step(t):
            c['n'] += 1; n = len(t.train_loader)
            if not all(np.isfinite(float(v)) for v in (t.loss_items.values() if isinstance(t.loss_items, dict) else t.loss_items)): c['bad'] = c.get('bad', 0) + 1; assert c['bad'] < 20, 'the error number is invalid: stopped, so that no time is wasted'
            if c['n'] % (2 if TINY else 200) == 0: i = (c['n'] - 1) % n + 1; q = (time.time() - c['t']) / c['n']; left = ((t.epochs - t.epoch) * n - i) * q / 60; say(f"{arm} round {t.epoch + 1} of {t.epochs}, {i}/{n}, loss {[round(float(v), 3) for v in (t.tloss.values() if isinstance(t.tloss, dict) else t.tloss)]} {t.batch_size / q:.0f} pictures/s, about {left:.0f} min left")
        def saved(t): say(f'saved {arm} round {t.epoch + 1}')
        ok = False
        for b in [int(v) for v in os.environ.get('BATCH', '5,4,3,2').split(',')]:
            try:
                res = False
                if os.path.exists(last):
                    try:
                        res = torch.load(last, map_location='cpu', weights_only=False).get('epoch', -1) >= 0
                        if not res: ok = True; break      # all rounds were done, only the copy was missing
                    except Exception: say('the last save point is broken, starting this part again'); shutil.rmtree(f'{P}/runs/{arm}', ignore_errors=True)
                m = YOLO(last if res else start); m.add_callback('on_train_batch_start', go); m.add_callback('on_train_batch_end', step); m.add_callback('on_model_save', saved); say(f'{arm}:', 'going on' if res else 'starting', f'(bites of {b})')
                a = dict(batch=b, workers=int(os.environ.get('NW', '2')), device=0 if torch.cuda.is_available() else 'cpu')
                if res: m.train(resume=True, **a)
                else: m.train(data=f'{P}/{arm}.yaml', epochs=rounds, imgsz=64 * 3 if TINY else SIZE, optimizer='AdamW', lr0=lr, lrf=.05, cos_lr=True, warmup_epochs=.3, warmup_bias_lr=lr, close_mosaic=2, patience=0, seed=1, hsv_h=0, hsv_s=0, hsv_v=.3, scale=.5, nbs=32, project=P + '/runs', name=arm, exist_ok=True, plots=False, verbose=False, **a)
                ok = True; break
            except torch.OutOfMemoryError: say('card is full, smaller bites'); m = None; c.update(t=0, n=0); torch.cuda.empty_cache()
        assert ok, 'the graphics card has too little free memory'
        from ultralytics.utils.torch_utils import strip_optimizer; shutil.copy(last, done + '.p'); strip_optimizer(done + '.p'); os.replace(done + '.p', done)
    shutil.copy(done, f'{out}/people_{arm}.pt')
    if not os.path.exists(f'{out}/people_{arm}.onnx'): f = YOLO(done).export(format='onnx', imgsz=(768, 960), opset=17, simplify=False, device='cpu'); shutil.move(str(f), f'{out}/people_{arm}.onnx')
    say(arm, 'finished')


def exam(also=None):
    """every detector looks at the same exam pictures once. Only the finds are written down, the marks are given later"""
    import torch; from ultralytics import YOLO
    M = dict(old=H + '/start.pt', rain=H + '/B.pt', open=P + '/open.pt', french=P + '/french.pt'); M = {k: v for k, v in {**M, **(also or {})}.items() if os.path.exists(v)}; Z, R = zipfile.ZipFile(DET), zipfile.ZipFile(RNG); J = json.load(Z.open('detection_dataset/metadata/ir_test.json')); T = json.load(open(J_())); has = {a['image_id'] for a in T['annotations']}; s = collections.defaultdict(list)
    [s[os.path.dirname(i['file_name'])].append(i['file_name']) for i in T['images'] if i['id'] in has and i['file_name'].startswith('vga') and any(e in i['file_name'] for e in EXAM)]
    S = dict(lynred_test=[i['file_name'] for i in J['images']][:TINY or None], lynred_range=[n for k in sorted(s) for n in s[k][::max(len(s[k]) // 16, 1)][:16]][:TINY or None]); K = []
    for d in (rain.CFG['test'] + NIGHT)[:1 if TINY else None]: F = rain.frames(d, P + '/dsert'); k = list(range(0, len(F), 3))[:TINY or None]; q = rain.many([F[i]['sensor']['thermal_left_path'] for i in k], P + '/dsert', 4); K += [(f'{d}/{i}', p) for i, p in zip(k, q) if p]
    S['drives'] = K
    def pic(w, n): return cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/' + n) if w == 'lynred_test' else R.read('range_dataset/8bits/' + n), np.uint8), 1) if w != 'drives' else cv2.cvtColor(cv2.imread(n, 0), cv2.COLOR_GRAY2BGR)
    for w, L in S.items():
        f = f'{RES}/exam_{w}.json'; O = json.load(open(f)) if os.path.exists(f) else {}; N = {n: YOLO(p) for n, p in M.items() if n not in O}
        for n in N: O[n] = {}
        for j, x in enumerate(L):
            key, p = x if w == 'drives' else (x, x); im = pic(w, p)
            for n, m in N.items(): r = m.predict(im, imgsz=SIZE, conf=.01, classes=[0, 1], device=0 if torch.cuda.is_available() else 'cpu', verbose=False)[0]; O[n][key] = [[round(float(q), 4), int(c), *[round(float(v), 1) for v in b]] for q, c, b in zip(r.boxes.conf, r.boxes.cls, r.boxes.xyxy)]
            if j % 300 == 299: say(f'  exam {w}: {j + 1} of {len(L)}')
        json.dump(O, open(f + '.p', 'w')); os.replace(f + '.p', f); say('exam', w, 'done:', len(L), 'pictures')


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'data': data()
    if w == 'open': teach('open', H + '/start.pt', int(os.environ.get('R1', '7')), 4e-4)
    if w == 'french': teach('french', P + '/open.pt', int(os.environ.get('R2', '7')), 4e-4)
    if w == 'exam': exam()
