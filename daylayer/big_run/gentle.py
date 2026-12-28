"""People once more, but gently. The big run taught too fast: the old skill of seeing far was lost, and the French part tipped over.
1. clean: labels nobody can see are taken out, clear people without a label are named, and a watch part is kept away from teaching
2. open, french: small steps. After every round the detector is compared with the old one on the watch part, alone and mixed half and half with it. If two rounds in a row are clearly worse, it stops
3. the best round is taken, then the exam. usage: python gentle.py clean|open|french|exam"""
import sys, os, json, random, shutil, glob, collections, time, numpy as np, cv2
import people as p; from people import H, P, IM, LB, RES, TINY, say
G = P + '/gentle'; LR = float(os.environ.get('GLR', '1e-4')); FAR = 'rg_vga_winter_rural_night_no_dog_no_bike_no_obstruction_woman'
def lab(n): return [l.split() for l in open(f'{LB}/{n}.txt') if l.strip()]
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def clean():
    if os.path.exists(G + '/clean.done'): return say('clean teaching pictures are ready')
    import torch; from ultralytics import YOLO; os.makedirs(G, exist_ok=True); dev = 0 if torch.cuda.is_available() else 'cpu'; m = YOLO(H + '/start.pt'); r = random.Random(28)
    A = sorted(os.path.basename(f)[:-4] for f in glob.glob(IM + '/*.jpg')); A = [n for n in A if not n.endswith(('_p', '_q')) and '_far' not in n and not n.startswith('g_')]; W = p.rain.CFG['all']; ds = tuple(s.replace('/', '_') for s in W)
    src = lambda n: 'flir' if n.startswith('flir_') else 'zut' if n.startswith('zut_') else 'ly' if n.startswith('ly_') else 'rg' if n.startswith('rg_') else 'ds'
    B = collections.defaultdict(list); [B[src(n)].append(n) for n in A]; say('pictures', {k: len(v) for k, v in B.items()}); gone = added = 0; t = time.time()
    if not os.path.exists(G + '/old_labels'): shutil.copytree(LB, G + '/old_labels.p', dirs_exist_ok=True); os.replace(G + '/old_labels.p', G + '/old_labels')
    L = B['ds'] + B['rg'] + B['ly']
    for a in range(0, len(L), 16):
        N = L[a:a + 16]
        for n, q in zip(N, m.predict([f'{IM}/{x}.jpg' for x in N], imgsz=p.SIZE, conf=.6, classes=[0], device=dev, verbose=False)):
            shutil.copyfile(f'{G}/old_labels/{n}.txt', f'{LB}/{n}.txt'); im, K = p.read(n); f = im.astype(np.float32); O = []
            for c, x0, y0, x1, y1 in K:
                if c <= 1:
                    X0, Y0, X1, Y1 = int(max(x0, 0)), int(max(y0, 0)), int(x1) + 1, int(y1) + 1; w, h = X1 - X0, Y1 - Y0; i = f[Y0:Y1, X0:X1]; o = np.r_[f[max(Y0 - 2, 0):Y1 + 2, max(X0 - w, 0):X0].ravel(), f[max(Y0 - 2, 0):Y1 + 2, X1:X1 + w].ravel()]
                    if i.size and o.size and max(np.percentile(i, 92) - np.median(o), np.median(o) - np.percentile(i, 8)) < 4.5: gone += 1; continue
                O.append([c, x0, y0, x1, y1])
            if n in set(()) or src(n) != 'ly':
                for b in q.boxes.xyxy.tolist():
                    if all(iou(b, z[1:]) < .15 and not (z[0] <= 1 and z[1] - 3 < (b[0] + b[2]) / 2 < z[3] + 3) for z in O if z[0] <= 1): O.append([0, *b]); added += 1
            p.put_labels(n, im.shape, O)
        if a % 3200 == 0 and a: say(f'  cleaned {a} of {len(L)}')
    say(f'labels nobody can see taken out: {gone}, people named: {added}'); D = sorted({n[:-5] for n in B['ds']}); wd = set(D[4::11] if not TINY else D[:1]); far = [n for n in B['rg'] if n.startswith(FAR)] or (B['rg'][:4] if TINY else []); ly = B['ly'][-240:] if not TINY else B['ly'][:3]
    watch = dict(far=[n for n in far if any(f'_{z}m_' in n for z in range(90, 160, 10))][::3] if not TINY else far, middle=[n for n in far if any(f'_{z}m_' in n for z in range(30, 90, 10))][::6] if not TINY else far, french_town=ly, dry=[n for n in B['ds'] if n[:-5] in wd and not n.startswith(('Light_', 'Heavy_', 'Fog'))], wet=[n for n in B['ds'] if n[:-5] in wd and n.startswith(('Light_', 'Heavy_', 'Fog'))])
    watch['small'] = p.more(watch['dry'] + watch['wet'], 'g_watch', r, 0., .3)      # four pictures on one sheet: everybody half as big
    watch = {k: v for k, v in watch.items() if v}; off = set(sum(watch.values(), [])) | {n for n in B['ds'] if n[:-5] in wd} | set(far) | {n.replace('rg_vga', 'rg_qvga') for n in far} | {n for n in B['rg'] if n.startswith(FAR.replace('vga', 'qvga'))}
    json.dump(watch, open(G + '/watch.json', 'w')); say('watch part:', {k: len(v) for k, v in watch.items()}); o = [n for k in ('flir', 'zut', 'ds') for n in B[k] if n not in off]; f = [n for k in ('ly', 'rg') for n in B[k] if n not in off]
    X, Y = p.more(o, 'g_open', r, .32, .22), p.more(f, 'g_french', r, .25, .12); w = o + X; k = 0
    for n, L in (('open', w), ('french', r.sample(w, int(len(w) * .6)) + f + Y)):
        r.shuffle(L); open(f'{G}/{n}.txt', 'w').write('\n'.join(f'{IM}/{x}.jpg' for x in L)); open(f'{G}/{n}_v.txt', 'w').write('\n'.join(f'{IM}/{x}.jpg' for x in L[::max(len(L) // 40, 1)])); y = open(f'{P}/{n}.yaml').read(); open(f'{G}/{n}.yaml', 'w').write(y.replace(f'path: {P}\n', f'path: {G}\n')); say(n, 'version:', len(L), 'pictures a round')
    open(G + '/clean.done', 'w').write('ok')


def marks(model, w=.1):
    """people found in every group of the watch part at one wrong find in ten pictures of that group"""
    import torch; W = json.load(open(G + '/watch.json')); o = {}
    for g, N in W.items():
        Hh, F = [], []
        for a in range(0, len(N), 8):
            for n, q in zip(N[a:a + 8], model.predict([f'{IM}/{x}.jpg' for x in N[a:a + 8]], imgsz=p.SIZE, conf=.01, classes=[0], device=0 if torch.cuda.is_available() else 'cpu', verbose=False, half=torch.cuda.is_available())):
                T = p.read(n)[1]; T, al = [z[1:] for z in T if z[0] == 0], [z[1:] for z in T if z[0] in (0, 1, 3)]; used = set()
                for s, b in sorted(zip(q.boxes.conf.tolist(), q.boxes.xyxy.tolist()), reverse=True):
                    e = max(((iou(b, z), j) for j, z in enumerate(T) if j not in used), default=(0, -1))
                    if e[0] >= .3: used.add(e[1]); Hh.append(s)
                    elif all(iou(b, z) < .1 for z in al): F.append(s)
                Hh += [0] * (len(T) - len(used))
        F = sorted(F, reverse=True); i = int(w * len(N)); th = F[i] if len(F) > i else .01; o[g] = round(float(np.mean(np.array(Hh) > th)), 3) if Hh else None
    return o
def mix(a, b, f, s=.5):
    import torch; A, B = [torch.load(x, map_location='cpu', weights_only=False) for x in (a, b)]; X, Y = [(q.get('ema') or q['model']).float() for q in (A, B)]; S, T = X.state_dict(), Y.state_dict(); X.load_state_dict({k: S[k] * (1 - s) + T[k] * s if S[k].is_floating_point() else S[k] for k in S}); A.update(model=X.half(), ema=None, optimizer=None, epoch=-1); torch.save(A, f)
def teach(arm, start, rounds):
    import torch, ultralytics; from ultralytics import YOLO; import ultralytics.engine.trainer as E
    E.check_amp = lambda m: True; torch.cuda.is_available() and torch.set_autocast_dtype('cuda', torch.bfloat16); d = f'{G}/{arm}'; os.makedirs(d, exist_ok=True); last = f'{G}/runs/{arm}/weights/last.pt'; done = f'{G}/{arm}.pt'; T = f'{d}/table.json'; tab = json.load(open(T)) if os.path.exists(T) else {}; out = RES + ('/private' if arm == 'french' else ''); os.makedirs(out, exist_ok=True)
    USE = ('dry', 'wet', 'small') if arm == 'open' else ('dry', 'wet', 'small', 'far', 'middle', 'french_town')      # the public version is never chosen or stopped by LYNRED pictures, they are only shown
    score = lambda q: float(np.mean([v for k, v in q.items() if v is not None and k in USE])); keep = lambda: json.dump(tab, open(T, 'w'))
    def worse(q): return max([tab['old'][k] - q[k] for k in q if q[k] is not None and k in USE] or [0])
    def show(n): say(f"  {n:16s}", ' '.join(f'{k} {v:.0%}' for k, v in tab[n].items() if v is not None), f'| mean {score(tab[n]):.1%}')
    if 'old' not in tab: tab['old'] = marks(YOLO(H + '/start.pt')); keep()
    show('old')
    def watch(k):
        f = f'{d}/round{k}.pt'
        for n, w in ((f'round {k}', f), (f'round {k} + old', f'{d}/mix{k}.pt')):
            if n in tab: continue
            if n.endswith('old'): mix(H + '/start.pt', f, w)
            tab[n] = marks(YOLO(w)); keep(); show(n)
    if not os.path.exists(done):
        c = dict(t=0, n=0, bad=0)
        def go(t): [m.eval() for m in t.model.modules() if isinstance(m, torch.nn.BatchNorm2d)]; c['t'] = c['t'] or time.time()
        def step(t):
            c['n'] += 1; n = len(t.train_loader); q = t.loss_items; ok = all(np.isfinite(float(v)) for v in (q.values() if isinstance(q, dict) else q)); c['bad'] += not ok; assert c['bad'] < 10, 'the error number is invalid: stopped, so that no time is wasted'
            if c['n'] % (4 if TINY else 200) == 0: i = (c['n'] - 1) % n + 1; s = (time.time() - c['t']) / c['n']; say(f"{arm} round {t.epoch + 1} of {t.epochs}, {i}/{n}, loss {[round(float(v), 3) for v in (t.tloss.values() if isinstance(t.tloss, dict) else t.tloss)]} {t.batch_size / s:.0f} pictures/s, about {((t.epochs - t.epoch) * n - i) * s / 60:.0f} min left")
        def saved(t):
            k = t.epoch + 1; f = f'{d}/round{k}.pt'; shutil.copyfile(str(t.last), f + '.p'); os.replace(f + '.p', f); say(f'saved {arm} round {k}'); a = time.time()
            try: torch.cuda.is_available() and torch.cuda.empty_cache(); watch(k)
            except torch.OutOfMemoryError: say('  no room for the comparison now, it is made at the end'); torch.cuda.empty_cache()
            c['t'] += time.time() - a if c['t'] else 0; B = [k_ for k_ in (k - 1, k) if f'round {k_}' in tab and min(worse(tab[f'round {k_}']), worse(tab.get(f'round {k_} + old', tab[f'round {k_}']))) > .12]
            if len(B) == 2: say('two rounds clearly worse than the old detector: this part stops here'); t.stop = True
        res = False
        if os.path.exists(last):
            try: res = torch.load(last, map_location='cpu', weights_only=False).get('epoch', -1) >= 0
            except Exception: shutil.rmtree(f'{G}/runs/{arm}', ignore_errors=True)
        if res or not os.path.exists(last):
            for b in [int(v) for v in os.environ.get('BATCH', '4,3,2').split(',')]:
                try:
                    m = YOLO(last if res else start); m.add_callback('on_train_batch_start', go); m.add_callback('on_train_batch_end', step); m.add_callback('on_model_save', saved); say(f'{arm}:', 'going on' if res else 'starting', f'(bites of {b}, step size {LR})'); a = dict(batch=b, workers=int(os.environ.get('NW', '2')), device=0 if torch.cuda.is_available() else 'cpu')
                    if res: m.train(resume=True, **a)
                    else: m.train(data=f'{G}/{arm}.yaml', epochs=rounds, imgsz=192 if TINY else p.SIZE, optimizer='AdamW', lr0=LR, lrf=.1, cos_lr=True, warmup_epochs=.5, warmup_bias_lr=0., close_mosaic=1, patience=0, seed=2, hsv_h=0, hsv_s=0, hsv_v=.3, scale=.5, mosaic=.6, nbs=32, project=G + '/runs', name=arm, exist_ok=True, plots=False, verbose=False, **a)
                    break
                except torch.OutOfMemoryError: say('card is full, smaller bites'); m = None; c.update(t=0, n=0); torch.cuda.empty_cache()
            else: raise RuntimeError('the graphics card has too little free memory')
        for f in sorted(glob.glob(d + '/round*.pt')): watch(int(os.path.basename(f)[5:-3]))
        C = [n for n in tab if n != 'old']; fine = [n for n in C if worse(tab[n]) <= .02]; best = max(fine or C, key=lambda n: score(tab[n])); say(f'{arm}: taken is "{best}"', '' if fine else '(no round kept every old skill)'); show('old'); show(best); k = best.split()[1]; shutil.copyfile(f"{d}/{'mix' if best.endswith('old') else 'round'}{k}.pt", done + '.p')
        from ultralytics.utils.torch_utils import strip_optimizer; strip_optimizer(done + '.p'); os.replace(done + '.p', done); tab['taken'] = tab.get('taken', {}); json.dump(dict(taken=best, table={a: b for a, b in tab.items() if a != 'taken'}), open(f'{out}/watch_{arm}.json', 'w'))
    shutil.copyfile(done, f'{out}/people2_{arm}.pt'); f = YOLO(done).export(format='onnx', imgsz=(768, 960), opset=17, simplify=False, device='cpu'); shutil.move(str(f), f'{out}/people2_{arm}.onnx'); say(arm, 'finished')


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'clean': clean()
    if w == 'open': teach('open', H + '/start.pt', int(os.environ.get('G1', '5')))
    if w == 'french': teach('french', G + '/open.pt', int(os.environ.get('G2', '4')))
    if w == 'exam': p.exam(dict(open2=G + '/open.pt', french2=G + '/french.pt'))
