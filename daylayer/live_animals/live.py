"""Night Confidence live: a recorded night drive arrives in real time, 10 pictures a second. The detectors, the joining, the memory and the screen have to keep up.
usage: python live.py <folder with drives, models>      keys: see KEYS below"""
import sys, os, json, time, threading, glob, numpy as np, cv2; from concurrent.futures import ThreadPoolExecutor; import way as W_AY, animals as AN, see3, warm as WARM
from brain import *
HOME = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)); FAKE = os.environ.get('LIVE_FAKE'); SHOTS = os.environ.get('LIVE_SHOTS')
SET = os.path.join(HOME, 'my_settings.json'); my = dict(yellow=5., red=2.5, light=1., clear=True, cue=True, cars=False, animal=.18)
if os.path.exists(SET): my.update(json.load(open(SET)))
KEYS = 'SPACE pause   1-5 drive   E eye cue   M mouse   C clear view   V vehicles   Y / H yellow   R / F red   B / N light   Q end'
now = time.perf_counter; LIMIT = 92.      # milliseconds for all detectors, the next picture comes after 100


class Eyes:
    """the four frozen detectors on the graphics card: two for people in the heat picture, one for animals, one for the normal camera"""
    def __init__(s):
        s.three = json.load(open(os.path.join(HOME, 'three.json'))) if os.path.exists(os.path.join(HOME, 'three.json')) else None
        if FAKE: s.D = {k: json.load(open(os.path.join(FAKE, k + '.json'))) for k in ('old', 'rain', 'cam')}; q = os.path.join(FAKE, 'animal.json'); s.D['animal'] = json.load(open(q)) if os.path.exists(q) else {}; s.D['new'] = json.load(open(os.path.join(FAKE, 'new.json'))) if s.three else {}; s.ms = dict(old=1., rain=1., cam=1., animal=1.); s.three and s.ms.update(new=1.); s.size = dict(old=(768, 960), rain=(768, 960), cam=(800, 1280), animal=(640, 800)); s.where = 'imitation'; return
        import onnxruntime as rt; s.M, s.ms, s.size = {}, {}, {}; av = rt.get_available_providers(); o = rt.SessionOptions(); o.enable_mem_pattern = False; o.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL; o.log_severity_level = 3
        for n in ('old', 'rain', 'animal', 'cam') + (('new',) if s.three and os.path.exists(os.path.join(HOME, 'models', 'new16.onnx')) else ()):      # 'new': third detector for people, good in snow. On dry and rainy roads it finds the same, so it is not in the package
            f = os.path.join(HOME, 'models', n + '16.onnx')
            if not os.path.exists(f): q = b''.join(open(p, 'rb').read() for p in sorted(glob.glob(f + '.*'))); open(f + '.part', 'wb').write(q); os.replace(f + '.part', f)
            best = None
            for p in ([[('DmlExecutionProvider', {'device_id': i})] for i in (0, 1)] if 'DmlExecutionProvider' in av else []) + [None]:
                if p is None and best: break
                try:
                    m = rt.InferenceSession(f, o, providers=(p or []) + ['CPUExecutionProvider']); H, W = m.get_inputs()[0].shape[2:]; x = np.zeros((1, 3, H, W), np.float32); m.run(None, {'images': x}); t = now(); [m.run(None, {'images': x}) for _ in range(5)]; t = (now() - t) / 5
                    if best is None or t < best[0]: best = (t, m, (H, W), f'graphics card {p[0][1]["device_id"]}' if p else 'processor')
                except Exception as e: print('  not usable:', str(e)[:160], flush=True)
            t, s.M[n], s.size[n], s.where = best;  s.ms[n] = t * 1000; print(f'  {n}: {s.where}, {t * 1000:.0f} ms', flush=True)
    def animals(s, th, finds):
        """an animal is warmer than what is around it. Paint and patches on the road often are not"""
        nd = WARM.need(th); return [f for f in finds if f[0] > .05 and WARM.warm(th, f[2:6]) >= nd]
    def both(s, old, new):
        """the third detector for people (good in snow) speaks on the scale of the first one, then both are one list"""
        lg = lambda p: np.log(p / (1 - p)); up = lg(s.three['bo']) - lg(s.three['b2']); Q = sorted(old + [[float(1 / (1 + np.exp(-(lg(min(max(f[0], .001), .999)) + up)))), *f[1:]] for f in new], key=lambda f: -f[0]); K = []
        for f in Q:
            if all(iou(f[2:], q[2:]) < .5 for q in K): K.append(f)
        return K
    def prepare(s, n, im):
        H, W = s.size[n]; h, w = im.shape[:2]; r = min(H / h, W / w); nw, nh = round(w * r), round(h * r); dx, dy = (W - nw) / 2, (H - nh) / 2
        if (nw, nh) != (w, h): im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        l, t = round(dx - .1), round(dy - .1)
        if (nh, nw) != (H, W): im = cv2.copyMakeBorder(im, t, H - nh - t, l, W - nw - l, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return cv2.dnn.blobFromImage(im, 1 / 255., swapRB=True), (r, l, t, w, h)
    def look(s, n, x, g, key):
        if FAKE: time.sleep(s.ms[n] / 1000); return s.D[n].get(key, []) if n == 'animal' else s.D[n][key]
        y = s.M[n].run(None, {'images': x})[0]; r, l, t, w, h = g; cl = [0, 1, 2, 3, 5, 7] if n == 'cam' else [0] if n == 'animal' else [0, 1]; y = y[0]; q = y[4:].max(0); m = np.flatnonzero(q > .02)
        if not len(m): return []
        y, q = y[:, m], q[m]; k = y[4:].argmax(0); m = np.isin(k, cl); y, q, k = y[:4, m], q[m], k[m]
        if not len(q): return []
        b = np.stack([y[0] - y[2] / 2, y[1] - y[3] / 2, y[2], y[3]], 1); o = b.copy(); o[:, 0] += k * 7680.; O = []
        for j in np.array(cv2.dnn.NMSBoxes(o.tolist(), q.tolist(), .02, .6 if n == 'animal' else .7)).reshape(-1)[:300]: x0, y0, bw, bh = b[j]; O.append([float(q[j]), int(k[j]), *[float(np.clip(v, 0, z)) for v, z in (((x0 - l) / r, w), ((y0 - t) / r, h), ((x0 + bw - l) / r, w), ((y0 + bh - t) / r, h))]])
        return O


CW, CH, CX, CY = 860, 538, 370, 64
class View:
    """the clear view: tonight's own camera picture, brighter, and where it is black the shapes from the heat picture. Whole numbers only, so it is fast"""
    def __init__(s, d):
        S = CW / 1920; u, v = np.meshgrid(np.arange(CW, dtype=np.float32) / S, np.arange(CH, dtype=np.float32) / S); K, L = d.Kc, d.Lc; q = np.stack([(u - K[0, 2]) / K[0, 0] * 35., (v - K[1, 2]) / K[1, 1] * 35., np.full_like(u, 35.)], -1); X = (q - L[:3, 3]) @ L[:3, :3]; c = X @ d.Lt[:3, :3].T + d.Lt[:3, 3]; mx = (c[..., 0] / c[..., 2] * d.Kt[0, 0] + d.Kt[0, 2]).astype(np.float32); my_ = (c[..., 1] / c[..., 2] * d.Kt[1, 1] + d.Kt[1, 2]).astype(np.float32); e = np.minimum(np.minimum(mx, 479 - mx), np.minimum(my_, 383 - my_)); s.edge = cv2.resize(np.clip(e / 40, 0, 1).astype(np.float32), (CW // 4, CH // 4), interpolation=cv2.INTER_AREA); s.map = cv2.convertMaps(mx, my_, cv2.CV_16SC2); s.lo = s.hi = None; s.gain = 1.; s.tab = {g: np.clip(255 * (np.arange(256) / 255.) ** g, 0, 255).astype(np.uint8) for g in (.62, .8)}
    def make(s, rgb, th):
        half = cv2.resize(rgb, (960, 600), interpolation=cv2.INTER_AREA); m = cv2.resize(half, (CW, CH), interpolation=cv2.INTER_LINEAR); small = cv2.resize(half, (350, 219), interpolation=cv2.INTER_AREA); lum = float(m[::8, ::8].mean())
        if my['clear']:
            m = cv2.LUT(m, s.tab[.62 if lum < 40 else .8]); lo, hi = np.percentile(th[60:340:4, ::4], [2, 99.6]); s.lo = lo if s.lo is None else .9 * s.lo + .1 * lo; s.hi = hi if s.hi is None else .9 * s.hi + .1 * hi; rich = float(np.clip((s.hi - s.lo - 22) / 30, 0, 1)); a = 255. / max(s.hi - s.lo, 8)
            if rich > 0:
                h = cv2.LUT(cv2.GaussianBlur(th, (3, 3), 0), np.clip((np.arange(256) - s.lo) * a, 0, 255).astype(np.uint8)); low = cv2.resize(cv2.GaussianBlur(cv2.resize(h, (60, 48), interpolation=cv2.INTER_AREA), (0, 0), 2.75), (h.shape[1], h.shape[0]), interpolation=cv2.INTER_LINEAR); w = cv2.remap(cv2.addWeighted(h, 1.4, low, -1.1, 15), *s.map, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                g = cv2.GaussianBlur(cv2.resize(m, (CW // 4, CH // 4), interpolation=cv2.INTER_AREA).max(2), (3, 3), 0).astype(np.float32) / 255; k = cv2.resize((np.clip(1.15 - g * 2.2, 0, 1) * s.edge * 150 * rich).astype(np.uint8), (CW, CH), interpolation=cv2.INTER_LINEAR); w = cv2.multiply(w, k, scale=1 / 255.); m = cv2.add(m, cv2.merge([w, cv2.convertScaleAbs(w, alpha=.97), cv2.convertScaleAbs(w, alpha=.9)]))
        mean = float(m[::8, ::8].mean()); top = 62. / max(mean, 1); s.gain = min(s.gain + .2 * (min(my['light'], top) - s.gain), top); return (cv2.convertScaleAbs(m, alpha=s.gain) if abs(s.gain - 1) > .01 else m), small


class Flow:
    """the recording has 10 pictures a second. How the picture moved from the last to this one tells where everything will be a moment later, so the screen can move on smoothly until the next one"""
    def __init__(s): s.D = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); s.old = s.t = s.V = None; s.good = 0.; g = np.meshgrid(np.arange(CW, dtype=np.float32), np.arange(CH, dtype=np.float32)); s.grid = np.dstack(g); s.g4 = s.grid[:CH // 4, :CW // 4]
    def see(s, m, t):
        g = cv2.cvtColor(cv2.resize(m, (CW // 4, CH // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); o, to = s.old, s.t; s.old, s.t = g, t
        if o is None or not .02 < t - to < .35: s.V = None; return None
        go = lambda F: cv2.remap(o, (s.g4 + F).astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); dt = float(t - to); still = cv2.absdiff(o, g)
        if s.V is not None: s.good = .7 * s.good + .3 * float(np.sign(still[50:].mean() * .97 - cv2.absdiff(go(s.V * dt), g)[50:].mean()))      # did the last guess come closer to this picture than standing still?
        F = s.D.calc(g, o, None); bad = cv2.absdiff(go(F), g).astype(np.float32); w = np.clip(1.6 - bad / 8, .02, 1) * (np.abs(F).max(2) < 14); w3 = cv2.GaussianBlur(w, (0, 0), 4.); F = cv2.GaussianBlur(F * w[..., None], (0, 0), 4.) / np.maximum(w3, .05)[..., None] / dt      # a wiper or a drop is not the road
        s.V = F if s.V is None else .6 * F + .4 * s.V; return (s.V * 4).astype(np.float32) if s.good > 0 else None
    def on(s, m, F, dt): return cv2.remap(m, (s.grid + cv2.resize(F, (CW, CH), interpolation=cv2.INTER_LINEAR) * np.float32(dt)).astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    @staticmethod
    def at(F, x, y, dt): v = F[int(np.clip(y / 4, 0, F.shape[0] - 1)), int(np.clip(x / 4, 0, F.shape[1] - 1))]; return x - float(v[0]) * dt, y - float(v[1]) * dt


class Run:
    """one drive in real time. Reader: takes each picture when it is due. Thinker: always works on the newest one. If it cannot keep up, pictures are skipped and counted"""
    def __init__(s, d, eyes, every):
        s.d, s.eyes, s.every = d, eyes, every; w = eyes.three['weights'].get(d.name.replace('deer/', '')) if eyes.use3 else None
        if w: d.m1, d.m2 = [{k: np.array(v) if isinstance(v, list) else v for k, v in w[q].items()} for q in ('m1', 'm2')]; d.m['limit'] = eyes.three['limit']      # learned with all three, never from this drive
        s.B, s.V, s.W, s.A = Joined(d), Places(d), View(d), AN.Animals(d, my['animal']); s.F = Flow(); s.pool = ThreadPoolExecutor(3); s.box = None; s.out = None; s.cv = threading.Condition(); s.stop = False; s.pause = False; s.skip = 0; s.log = []; s.calm = Calm(); s.t0 = now() + .4; s.end = False; s.seen = 0
        s.todo = None; s.vc = threading.Condition(); s.th = [threading.Thread(target=f, daemon=True) for f in (s.reader, s.thinker, s.painter)]; [t.start() for t in s.th]
    def reader(s):
        for k in range(s.d.n):
            due = s.t0 + s.d.t[k]
            while not s.stop and (s.pause or now() < due):
                time.sleep(.002 if not s.pause else .02); due = s.t0 + s.d.t[k]
            if s.stop: return
            def colour_picture(k=k): q = cv2.imread(s.d.file('rgb', k)); return q, s.eyes.prepare('cam', q) if k % s.every == 0 else None
            c = s.pool.submit(colour_picture); R = s.pool.submit(s.d.radar, k); th = cv2.imread(s.d.file('thermal', k), 0); t3 = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR); a = s.eyes.prepare('old', t3); h3 = see3.three(th); an = s.eyes.prepare('animal', h3); got = now()      # all at once: the heat picture can be searched while the big one is still read
            with s.cv:
                if s.box is not None:
                    s.skip += 1
                    kept = s.box['c'] if k % s.every else None      # the camera picture of the skipped one is not lost
                else: kept = None
                s.box = dict(k=k, due=due, th=th, a=a, an=an, h3=h3, c=c, kept=kept, R=R, read=got - due, view=None, flow=None, ready=threading.Event()); g = s.box; s.cv.notify_all()
            with s.vc:
                if s.todo is not None: s.todo['ready'].set()      # replaced before it was painted: nobody has to wait for it
                s.todo = g; s.vc.notify_all()
        s.end = True
        with s.cv: s.cv.notify_all()
    def painter(s):
        while not s.stop:
            with s.vc:
                while s.todo is None and not s.stop and not s.end: s.vc.wait(.1)
                f, s.todo = s.todo, None
            if f is None:
                if s.end or s.stop: return
                continue
            f['view'] = s.W.make(f['c'].result()[0], f['th']); 
            try: f['flow'] = s.F.see(f['view'][0], float(s.d.t[f['k']]))
            except Exception as e: print('no smooth pictures:', repr(e)[:200], file=sys.stderr, flush=True)
            f['ready'].set()
    def thinker(s):
        cam = []
        while not s.stop:
            with s.cv:
                while s.box is None and not s.stop and not s.end: s.cv.wait(.1)
                f, s.box = s.box, None
            if f is None:
                if s.end or s.stop: return
                continue
            k = f['k']; key = f'{s.d.name}/{k}'; t0 = now(); old = s.eyes.look('old', *f['a'], key); t1 = now(); rain = s.eyes.look('rain', *f['a'], key); old = s.eyes.both(old, s.eyes.look('new', *f['a'], key)) if s.eyes.use3 else old; animal = s.eyes.animals(f['th'], s.eyes.look('animal', *f['an'], key)); t2 = now()
            c = f['c'].result()[1] or (f['kept'].result()[1] if f['kept'] else None); f['R'] = f['R'].result()
            if c is not None: cam = s.eyes.look('cam', *c, key)
            t3 = now(); x = s.B.step(k, f['th'], dict(old=old, rain=rain, cam=cam), f['R']); p, v = s.V.step(k, x, f['R'], cam, s.d.m['limit']); p = p + s.A.step(k, animal, f['R'], x, cam, f['th']); t4 = now()
            f.update(finds=x, people=p, cars=v, speed=s.d.speed(k), ms=dict(wait=(t0 - f['due'] - f['read']) * 1000, read=f['read'] * 1000, thermal=(t2 - t0) * 1000, camera=(t3 - t2) * 1000, join=(t4 - t3) * 1000), looked=c is not None, n=s.seen); s.seen += 1
            with s.cv: s.out = f
    def shift(s, dt): s.t0 += dt


class Calm:
    """the eye cue. It calls only for the most urgent danger that the driver has not looked at, gently, and is silent as soon as he has seen it.
    His eyes come from a webcam (gaze.py), or the mouse plays them"""
    def __init__(s): s.P, s.log, s.xy, s.last, s.err, s.lost = {}, [], [CX + CW / 2, CY + CH / 2], None, 0., False      # err: how exact his eyes are known, lost: the webcam cannot see them
    def mouse(s, e, x, y, *_): s.xy = [x, y]
    def radius(s, d):
        """how close his eyes have to come (Dileep's idea): the person's own size, which grows as he comes closer, plus as much as this webcam is usually wrong. It is never drawn"""
        return 1.3 * d['r'] + min(max(1.5 * s.err, 45.), 150.)
    def step(s, t, k, D):
        """D: dangers with id, sec (seconds until we are there), x, y, r in the middle picture, out (-1 left, 1 right, 0 in the picture)"""
        dt = min(t - s.last, .3) if s.last is not None else .1; s.last = t; gx, gy = s.xy[0] - CX, s.xy[1] - CY; best = None; s.long = .12 + .15 * min(s.err, 150) / 100      # the less exact the webcam, the longer he has to rest there
        for d in D: d['R'] = s.radius(d); d['far'] = np.hypot(gx - d['x'], (gy - d['y']) * .85) / d['R'] if not d['out'] else 9.
        top = min((d for d in D if d['far'] < 1), key=lambda d: d['far'], default=None)       # two circles over each other: only the one he is closer to counts, and who stands right beside
        for d in D:
            p = s.P.setdefault(d['id'], dict(seen=-99., dwell=0., a=0., cue=None, looked=None, first=None)); d['p'] = p; side = max(CW * .2, 1.5 * min(s.err, 150)); near = not s.lost and ((gx < side if d['out'] < 0 else gx > CW - side) if d['out'] else d['far'] < 1 and np.hypot(d['x'] - top['x'], d['y'] - top['y']) < 30 + .6 * min(s.err, 100)); p['dwell'] = min(p['dwell'] + dt, 2 * s.long) if near else max(p['dwell'] - 1.5 * dt, 0.); call = d['sec'] < yellow() or bool(d['out'])
            if call and p['first'] is None: p['first'] = t
            if near and p['dwell'] >= s.long:
                p['seen'] = t
                if p['first'] is not None and p['looked'] is None: p['looked'] = t; s.log.append(dict(id=d['id'], k=k, cue=my['cue'], after=round(t - p['first'], 2), after_cue=round(t - p['cue'], 2) if p['cue'] is not None else None, seconds_left=round(d['sec'], 1), beside=bool(d['out'])))
            s.D = D; d['need'] = call and t - p['seen'] > (1.5 if d['sec'] <= red() else 3.)
            if d['need'] and (best is None or d['sec'] < best['sec']): best = d
        for d in D:
            p = d['p']; on = my['cue'] and d is best
            if on and p['cue'] is None: p['cue'] = t
            p['a'] = float(np.clip(p['a'] + (dt / .5 if on else -dt / .3), 0, 1)); d['a'] = p['a']; d['fill'] = min(p['dwell'] / s.long, 1.) if d['need'] else 0.; d['new'] = t - p['seen'] < .5; d['quiet'] = t - p['seen'] <= 3.
        return best
    def draw(s, m, D):
        gx, gy = s.xy[0] - CX, s.xy[1] - CY
        for d in D:
            a = d['a']
            if a <= .02: continue
            c = colour(d['sec']); x, y = d['x'], d['y']; side = d['out'] or (np.sign(x - gx) if abs(x - gx) > 150 and not s.lost else 0)
            if side:                                     # a soft light at the edge of the side where he should look
                y0 = int(np.clip(y, 60, CH - 60)); w = np.exp(-((np.arange(CH) - y0) / 130.) ** 2)[:, None] * np.linspace(1, 0, 110)[None] ** 1.6 * a * .75; w = w if side < 0 else w[:, ::-1]; q = m[:, :110] if side < 0 else m[:, -110:]; q[:] = np.clip(q * (1 - w[..., None]) + np.float32(c) * w[..., None], 0, 255).astype(np.uint8)
            if not d['out']:
                r = int(d['r'] * (1.25 + .9 * (1 - a))) + 8; cv2.circle(m, (int(x), int(y)), r, c, 2 + int(2 * a), 16)      # the radius in which his eyes count (d['R']) is not drawn
            if not s.lost and 0 < gx < CW and 0 < gy < CH and np.hypot(x - gx, y - gy) > 130:
                for f in (.3, .45, .6, .75): cv2.circle(m, (int(gx + (x - gx) * f), int(gy + (y - gy) * f)), 2 + int(3 * a * f), c, -1, 16)


# ---------------------------------------------------------------- the screen
LX, RX, PW = 12, 1238, 350; BG, CARD, LINE = (28, 22, 20), (44, 36, 33), (80, 68, 62); W_, G_, OR, OK, RED, YE = (238, 243, 245), (165, 165, 165), (60, 170, 255), (120, 220, 120), (90, 90, 255), (0, 212, 255)
FF = cv2.FontFace('sans')
def T(im, x, y, s, z=17, c=W_, w=400, an='l'):
    if an != 'l': r = cv2.getTextSize((im.shape[1], im.shape[0]), s, (0, 0), FF, z, w); x -= r[2] if an == 'r' else r[2] // 2
    cv2.putText(im, s, (int(x), int(y)), c, FF, z, w)
def width(s, z, w=400): return cv2.getTextSize((1600, 900), s, (0, 0), FF, z, w)[2]
def card(im, x, y, w, h, s, r='', c=G_, on=None): cv2.rectangle(im, (x, y), (x + w, y + h), CARD, -1); cv2.circle(im, (x + 14, y + 15), 5, on or c, -1, 16); T(im, x + 27, y + 21, s, 16, W_, 600); T(im, x + w - 10, y + 21, r, 14, c, 500, 'r')
def bar(im, x, y, w, h, v, c, lim=None):
    cv2.rectangle(im, (x, y), (x + w, y + h), (66, 56, 52), -1); cv2.rectangle(im, (x, y), (x + int(w * np.clip(v, 0, 1)), y + h), c, -1)
    if lim is not None: cv2.line(im, (x + int(w * lim), y - 3), (x + int(w * lim), y + h + 3), W_, 2)
least = [0.]                # seconds this car needs to stop right now, from speed and road. Own colours never go below it
red = lambda: max(my['red'], least[0])
yellow = lambda: max(my['yellow'], red() + .5)
def colour(sec):
    """calm to urgent, at the limits this driver has set"""
    if sec >= yellow(): return (205, 200, 190)
    if sec <= red(): return (70, 70, 255)
    a = (sec - red()) / max(yellow() - red(), .1); return (0, int(130 + 82 * a), 255)
word = lambda v: 'clear' if v > .7 else 'yes' if v > .5 else 'weak' if v > .15 else 'nothing'


class Screen:
    def between(s, run, dt):
        """the same picture dt seconds later"""
        m = run.F.on(s.raw, s.F, dt) if s.F is not None else s.raw.copy(); s.over(m, s.t + dt, dt if s.F is not None else 0.); s.im[CY:CY + CH, CX:CX + CW] = m; return s.im
    def __init__(s, d):
        s.d = d; s.S = CW / 1920; s.hist = []; s.first = {}; s.firm = {}; s.way = W_AY.Way(); s.J = {}; s.lat = []; s.shown = []; s.base = np.full((900, 1600, 3), BG, np.uint8)
    def judge(s, f, see):
        """can he get in our way? (way.py) Light only for these, a small quiet mark for everybody else"""
        d = s.d; k = f['k']; W = d.pose[k]; s.way.car(d.t[k], W)
        for p in see:
            if p.get('animal'): s.J.setdefault(p['id'], AN.Light()).step(s.way, np.array(p['X'][:2], float), True, p['stands']); continue
            j = s.J.setdefault(p['id'], W_AY.Judge())
            if getattr(j, 'k', -1) != k: X = np.array(p['X'][:2], float); j.see(d.t[k], (W @ np.array([*X, 0., 1.]))[:2]); j.light = j.step(s.way, X, my['yellow']) and not p['ride'] > f['speed'] + 1; j.k = k
    def sure(s, p, k, close):
        """everyone has to be able to believe the light: it needs one very clear find or two pictures in a row. Once believed, a person stays believed"""
        q = s.firm.setdefault(p['id'], dict(ok=False, k=-9, n=0))
        if close and p['a'] and not q['ok']: q['n'] = q['n'] + 1 if k - q['k'] == 1 else q['n'] if k == q['k'] else 1; q['k'] = k; q['ok'] = q['n'] >= 2 or p['a']['s'] >= .7
        return q['ok']
    def cam3(s, X): u, v, z = s.d.proj(np.asarray(X, float), 'c'); return np.array([u, v]) * s.S, z
    def draw(s, f, run, lat):
        d = s.d; im = s.base.copy(); ego = f['speed']; grip = d.m['grip']; ds = ego + ego * ego / 2 / grip; least[0] = ds / ego if ego > 2 else 0.; P = [p for p in f['people'] if p['n'] >= 2]; R = f['R']; dist = lambda p: float(np.linalg.norm(p['X'])); sec = lambda p: dist(p) / max(ego, .5)
        see = [p for p in P if p['a'] and p['n'] >= 3 and dist(p) < 75]; sec0 = sec; sec = lambda p: min(sec0(p), yellow() - .05) if p.get('animal') else sec0(p); th2 = lambda p: d.th2cam(p['a']['b'], p['a']['z']) if p.get('animal') else d.th2cam(p['a']['b']); mem = [p for p in P if not p['a'] and p['n'] >= 4 and p['age'] > .05 and -4 < p['X'][0] and dist(p) < 20]; s.judge(f, see); lit = [p for p in see if s.J[p['id']].light and (p.get('animal') or s.sure(p, f['k'], True))]; mem = [p for p in mem if p['id'] in s.J and s.J[p['id']].light]; main = min(lit, key=dist) if lit else min(mem, key=dist) if mem else None; on = {p['id'] for p in lit}; quiet = [p for p in see if p['id'] not in on and not p['ride'] > ego + 1]
        for p in see: s.first.setdefault(p['id'], (f['k'], dist(p)))
        f['ready'].wait(.5); m, small = f['view'] if f['view'] else run.W.make(f['c'].result()[0], f['th']); m = m.copy(); bright = 100 * float(m[::8, ::8].mean()) / 255; tags = []; late = main and main['a'] and dist(main) < ds and not main['ride']
        for c in f['cars'] if my['cars'] else ():            # only if the driver wants them (key V)
            p, z = s.cam3((*c['X'], -.95))
            if z < 3: continue
            w, h = 1.05 * d.Kc[0, 0] / z * s.S, .85 * d.Kc[1, 1] / z * s.S; x0, y0, x1, y1 = int(p[0] - w), int(p[1] - h), int(p[0] + w), int(p[1] + h)
            if x1 < 5 or x0 > CW - 5: continue
            e = max(int(w * .5), 4)
            for x, y, a, b in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)): cv2.line(m, (x, y), (x + a * e, y), (235, 205, 150), 2, 16); cv2.line(m, (x, y), (x, y + b * e), (235, 205, 150), 2, 16)
            tags.append(((x0 + x1) / 2, y0 - 8, f"{np.linalg.norm(c['X']):.0f} m  {abs(c['v']) * 3.6:.0f} km/h", (235, 205, 150)))
        for p in P:
            if not p['a'] or dist(p) >= 75: continue
            x0, y0, x1, y1 = [int(v * s.S) for v in th2(p)]; cl = (205, 205, 200) if p['ride'] > ego + 1 else colour(sec(p))
            if p['id'] not in on and not p['ride'] > ego + 1: cv2.circle(m, ((x0 + x1) // 2, max(y0 - 9, 6)), 4, (200, 200, 195), -1, 16); continue      # quiet mark: we know him, nothing to do
            if p['id'] not in on: continue                       # a motorbike that drives away from us
            if not my['cue']: cv2.circle(m, ((x0 + x1) // 2, (y0 + y1) // 2), int((y1 - y0) * .62) + 8, cl, 2, 16)      # light switched off: only a thin ring
        DG = []
        for p in lit + mem:
            if p['a']: b = [v * s.S for v in th2(p)]; DG.append(dict(id=p['id'], far_m=('animal ' if p.get('animal') else '') + ('~' if p['n'] < 12 and dist(p) > 22 else '') + f'{dist(p):.0f} m', sec=sec(p), x=(b[0] + b[2]) / 2, y=(b[1] + b[3]) / 2, r=max(b[3] - b[1], b[2] - b[0]) / 2 if p.get('animal') else (b[3] - b[1]) / 2, out=0))
            else: sd = -1 if p['X'][1] > 0 else 1; DG.append(dict(id=p['id'], sec=sec(p), x=30 if sd < 0 else CW - 30, y=300, r=20, out=sd))
        eye = run.calm; F = f['flow']
        def over(m, t, dt=0.):
            """cue, eyes and labels on the picture. dt: seconds since the picture, everything has moved on by then"""
            if ego > 2: hw = min(5.5, .5 * ds); L = np.int32([s.cam3((np.sqrt(ds * ds - y * y), y, GROUND))[0] for y in np.linspace(-hw, hw, 15)]); cv2.polylines(m, [L], False, (90, 90, 255) if late else (235, 235, 235), 3, 16); xr = L[:, 0].max(); fit = xr < CW - 150; T(m, int(xr + 6 if fit else CW - 10), int(min(L[0][1] + (4 if fit else 22), CH - 6)), f'we stop here: {ds:.0f} m', 14, (150, 150, 255) if late else W_, 600, 'l' if fit else 'r')
            G = [dict(g, **dict(zip('xy', Flow.at(F, g['x'], g['y'], dt)))) if dt and not g['out'] else g for g in DG]; best = eye.step(t, f['k'], G); eye.draw(m, G); gx, gy = eye.xy[0] - CX, eye.xy[1] - CY
            for g in G:
                if g['quiet'] and not g['out'] and g['sec'] < yellow(): cv2.circle(m, (int(g['x'] + g['r'] * .5 + 12), int(g['y'] - g['r'])), 5, OK, -1, 16)
            if 0 < gx < CW and 0 < gy < CH: cv2.circle(m, (int(gx), int(gy)), 13, (255, 255, 255), 1, 16); cv2.circle(m, (int(gx), int(gy)), 2, (255, 255, 255), -1, 16)
            used = []
            NOW = [(*(Flow.at(F, x, y, dt) if dt else (x, y)), t, c) for x, y, t, c in tags] + [(g['x'], g['y'] - g['r'] - 14, g['far_m'], colour(g['sec'])) for g in G if not g['out'] and (g['a'] > .15 or not my['cue'])]      # the distance goes with the light, both are gone once he has seen him
            for x, y, t, c in sorted(NOW, key=lambda q: -q[1]):
                w = width(t, 15, 600) + 12; x = int(np.clip(x - w / 2, 2, CW - w - 2)); y = int(max(y, 24))
                while any(x < q[0] + q[2] + 3 and q[0] < x + w + 3 and abs(y - q[1]) < 23 for q in used): y -= 5
                used.append((x, y, w)); cv2.rectangle(m, (x, y - 20), (x + w, y + 2), c, -1); T(m, x + 6, y - 4, t, 15, (24, 20, 20), 600)
            if main and not main['a']:
                lf = main['X'][1] > 0; x = 22 if lf else CW - 22; a = -1 if lf else 1; cv2.polylines(m, [np.int32([[x - a * 10, 270], [x + a * 8, 290], [x - a * 10, 310]])], False, OR, 6, 16); t = f'remembered: {dist(main):.0f} m'; w = width(t, 16, 600) + 14; x = 8 if lf else CW - w - 8; cv2.rectangle(m, (x, 230), (x + w, 256), OR, -1); T(m, x + 7, 249, t, 16, (24, 20, 20), 600)
            [o.update(need=g['need'], quiet=g['quiet'], p=g['p'], a=g['a']) for o, g in zip(DG, G)]; return best
        s.raw, s.over, s.F, s.im, s.t = m.copy(), over, F, im, float(d.t[f['k']]); best = over(m, s.t); gx, gy = eye.xy[0] - CX, eye.xy[1] - CY
        im[CY:CY + CH, CX:CX + CW] = m; a = main['a'] if main else None; ani = bool(main and main.get('animal')); who = 'animal' if ani else 'person'
        # left: what each sensor gives
        q = a.get('cam', 0) if a else 0; q = q / (q + .207); y = 64; card(im, LX, y, PW, 249, 'Normal camera', 'person: ' + word(q), OK if q > .5 else G_); im[y + 30:y + 249, LX:LX + PW] = small
        t = max(a.get('old', 0) / (a.get('old', 0) + .165), a.get('rain', 0) / (a.get('rain', 0) + .046), a.get('animal', 0) / (a.get('animal', 0) + my['animal'])) if a else 0; y = 321; card(im, LX, y, PW, 236, 'Thermal camera', who + ': ' + word(t), OK if t > .5 else G_); h = f['th'][70:352]; lo, hi = np.percentile(h[::4, ::4], [1, 99.8]); z = cv2.cvtColor(cv2.resize(cv2.convertScaleAbs(h, alpha=235 / max(hi - lo, 1), beta=-lo * 235 / max(hi - lo, 1)), (PW, 206)), 8); k = PW / 480
        for p in see: b = [int(v * k) for v in p['a']['b']]; o = int(70 * k); cv2.rectangle(z, (b[0] - 2, b[1] - 2 - o), (b[2] + 2, b[3] + 2 - o), (0, 200, 255), 2 if p is main else 1, 16)
        im[y + 30:y + 236, LX:LX + PW] = z; y = 565; h = 205; e = a['nr'] if a else 0; card(im, LX, y, PW, h, 'Radar', f'{who}: {e} echoes' if a else f"{len(f['cars'])} vehicle{'s' * (len(f['cars']) > 1)}" if f['cars'] else 'on', OK if e or f['cars'] else G_); sc = 2.3; ox, oy = LX + PW // 2, y + h - 26
        c_ = im[y + 30:y + h, LX:LX + PW]
        for r in (20, 40, 60): cv2.ellipse(c_, (ox - LX, oy - y - 30), (int(r * sc), int(r * sc)), 0, 222, 318, LINE, 1, 16); T(im, ox + 4, oy - int(r * sc) - 4, f'{r} m', 12, (130, 130, 130))
        px = (ox + (R['u'] - d.Kt[0, 2]) / d.Kt[0, 0] * R['z'] * sc).astype(int); py = (oy - R['z'] * sc).astype(int); ok = (px > LX + 3) & (px < LX + PW - 3) & (py > y + 32) & (py < oy) & (R['z'] > 1); mv = abs(R['own']) > .5; im[py[ok & ~mv], px[ok & ~mv]] = im[py[ok & ~mv], np.minimum(px[ok & ~mv] + 1, 1599)] = (150, 132, 122)
        for i in np.flatnonzero(ok & mv)[:400]: cv2.circle(im, (int(px[i]), int(py[i])), 2, (60, 170, 255) if R['own'][i] < 0 else (255, 200, 90), -1)
        for c in f['cars']:
            x, yy = int(ox - c['X'][1] * sc), int(oy - c['X'][0] * sc)
            if y + 36 < yy < oy: cv2.rectangle(im, (x - 5, yy - 6), (x + 5, yy + 6), (235, 205, 150), 2, 16)
        cv2.rectangle(im, (ox - 4, oy + 2), (ox + 4, oy + 16), (225, 225, 225), -1); T(im, LX + 10, y + h - 9, f"{len(R['z'])} echoes, {int(mv.sum())} moving", 13, G_)
        y = 778; un = [g for g in DG if g['need']]; ok = [g for g in DG if g['sec'] < yellow() or g['out']]; card(im, LX, y, PW, 110, 'Your eyes', 'cue is off' if not my['cue'] else 'look there' if best else 'you have seen it' if ok else 'cue is quiet', G_ if not my['cue'] else colour(best['sec']) if best else OK if ok else G_); x0, y0, w0, h0 = LX + 14, y + 34, 106, 66; cv2.rectangle(im, (x0, y0), (x0 + w0, y0 + h0), (66, 56, 52), -1)
        for g in DG: cv2.circle(im, (int(x0 + np.clip(g['x'] / CW, .03, .97) * w0), int(y0 + np.clip(g['y'] / CH, .05, .95) * h0)), 4, colour(g['sec']), -1, 16)
        cv2.circle(im, (int(x0 + np.clip(gx / CW, 0, 1) * w0), int(y0 + np.clip(gy / CH, 0, 1) * h0)), 7, W_, 1, 16); lk = [q['after'] for q in eye.log]; T(im, LX + 134, y + 52, f"{len(lk)} danger{'s' * (len(lk) > 1)} looked at" if lk else 'look around freely' if eye.err else 'move the mouse to where', 14, W_, 500); T(im, LX + 134, y + 72, f'last one after {lk[-1]:.1f} s' if lk else 'the webcam follows' if eye.err else 'you look: it plays your eyes', 14, W_, 500); T(im, LX + 134, y + 95, 'I cannot see your eyes' if eye.lost else f'webcam, ±{eye.err:.0f} px     E' if eye.err else 'mouse = your eyes     E', 13, RED if eye.lost else G_)
        # right: memory from above
        y = 64; h = 300; nm = sum(1 for p in mem); card(im, RX, y, PW, h, 'Memory from above', f'{nm} remembered' if nm else 'nobody hidden', OR if nm else G_); sc = 3.35; ox, oy = RX + PW // 2, y + h - 48
        c_ = im[y + 30:y + h, RX:RX + PW]
        for r in (20, 40, 60): cv2.ellipse(c_, (ox - RX, oy - y - 30), (int(r * sc), int(r * sc)), 0, 180, 360, LINE, 1, 16); T(im, ox + 4, oy - int(r * sc) - 4, f'{r} m', 12, (130, 130, 130))
        for s_, c in ((yellow(), YE), (red(), (70, 70, 255))):
            r = int(min(s_ * ego, 66) * sc)
            if r > 8: cv2.ellipse(c_, (ox - RX, oy - y - 30), (r, r), 0, 238, 302, c, 2, 16)
        ins = lambda x, yy: RX + 8 < x < RX + PW - 8 and y + 32 < yy < y + h - 4
        for c in f['cars']:
            x, yy = int(ox - c['X'][1] * sc), int(oy - c['X'][0] * sc)
            if ins(x, yy): cv2.rectangle(im, (x - 4, yy - 8), (x + 4, yy + 8), (235, 205, 150), -1)
        for p in see + mem:
            x, yy = int(ox - p['X'][1] * sc), int(oy - p['X'][0] * sc)
            if ins(x, yy): cv2.circle(im, (x, yy), 8, (170, 170, 165) if p['a'] and p['id'] not in on else colour(sec(p)), -1, 16) if p['a'] else cv2.circle(im, (x, yy), 9, OR, 2, 16)
        cv2.rectangle(im, (ox - 4, oy), (ox + 4, oy + 18), (225, 225, 225), -1); T(im, RX + 10, y + h - 9, 'arcs: your own yellow and red', 13, G_)
        # right: danger
        y = 372; av = min((c for c in f['cars'] if c['v'] > 2 and abs(c['X'][1]) < 4.5), key=lambda c: c['X'][0], default=None); off = main and main['ride'] > ego + 1; gap = av['X'][0] / max(ego, .5) if av else None
        r = ('beside us', OR) if main and not main['a'] else ('drives away', G_) if off else ('no', RED) if late else ('yes', OK) if main else ('nobody ahead', G_); card(im, RX, y, PW, 126, 'Danger: can we stop?', *r); v = f"{main['ride'] * 3.6:.0f} km/h" if off else ('over 9 s' if sec(main) > 9 else f'{sec(main):.1f} s') if main else f'{gap:.1f} s' if gap else 'free'; T(im, RX + 14, y + 72, v, 38, colour(sec(main)) if main and not off else W_, 700); T(im, RX + PW - 12, y + 54, ('motorbike ' if off else who + ' ') + f'{dist(main):.0f} m' if main else f"vehicle {av['X'][0]:.0f} m" if av else '', 16, W_, 500, 'r'); T(im, RX + PW - 12, y + 77, f'we need {ds:.0f} m', 16, G_, 500, 'r'); x0, w = RX + 14, PW - 28; X = lambda q: x0 + int(w * min(q, 9) / 9)
        for a0, a1, c in ((0, red(), (60, 60, 240)), (red(), yellow(), (0, 180, 255)), (yellow(), 9, (110, 100, 95))): cv2.rectangle(im, (X(a0), y + 100), (X(a1) - 2, y + 112), c, -1)
        if main and not off: x = X(sec(main)); cv2.fillPoly(im, [np.int32([[x, y + 98], [x - 7, y + 87], [x + 7, y + 87]])], (255, 255, 255), 16)
        # right: is it really live
        y = 506; h = 234; ms = f['ms']; s.lat.append(lat); med = float(np.median(s.lat[-30:])); good = med < 200; card(im, RX, y, PW, h, 'Live meter', 'keeps up' if good and run.skip <= .05 * (f['k'] + 1) else 'too slow', OK if good and run.skip <= .05 * (f['k'] + 1) else RED); T(im, RX + 14, y + 66, f'{med:.0f} ms', 34, W_, 700); T(im, RX + PW - 12, y + 52, 'from picture to screen', 14, G_, 400, 'r'); T(im, RX + PW - 12, y + 72, f'we drive {med / 1000 * ego:.1f} m meanwhile', 14, G_, 400, 'r')
        for j, (n, v) in enumerate((('take the pictures', ms['read']), (f"thermal, {'four' if run.eyes.use3 else 'three'} detectors", ms['thermal']), ('normal camera', ms['camera']), ('join, memory, screen', ms['join'] + ms['wait'] + getattr(s, 'dt', 25.)))): yy = y + 98 + j * 24; T(im, RX + 14, yy + 5, n, 13, G_); bar(im, RX + 170, yy - 5, 110, 10, v / 120, (240, 190, 110)); T(im, RX + PW - 12, yy + 5, f'{v:.0f} ms', 13, W_, 500, 'r')
        fps = len(s.shown) > 5 and (len(s.shown[-20:]) - 1) / max(s.shown[-1] - s.shown[-20:][0], .01); T(im, RX + 14, y + 210, f'{fps:.1f} pictures a second' if fps else 'starting', 14, W_, 500); T(im, RX + PW - 12, y + 210, f'{run.skip} skipped', 14, G_ if not run.skip else OR, 500, 'r'); T(im, RX + 14, y + 227, run.eyes.where + (', camera every 2nd picture' if run.every == 2 else ''), 12, G_)
        y = 748; card(im, RX, y, PW, 140, 'Your own colours', 'saved for you', G_, YE); T(im, RX + 14, y + 52, f"yellow from {yellow():.1f} s", 17, YE, 600); T(im, RX + PW - 12, y + 52, f"now {yellow() * ego:.0f} m     Y / H", 14, G_, 400, 'r'); T(im, RX + 14, y + 80, f"red from {red():.1f} s", 17, (90, 90, 255), 600); T(im, RX + PW - 12, y + 80, f"now {red() * ego:.0f} m     R / F" if red() <= my['red'] else 'needed to stop     R / F', 14, G_ if red() <= my['red'] else (90, 90, 255), 400, 'r'); T(im, RX + 14, y + 108, f"brightness {bright:.0f} %", 17, W_, 600); T(im, RX + PW - 12, y + 108, 'never over 25 %     B / N', 14, G_, 400, 'r'); T(im, RX + 14, y + 130, 'clear view: ' + ('on' if my['clear'] else 'off') + '     C', 14, G_)
        # below the middle
        y = 610; h = 190; card(im, CX, y, CW, h, f'Who sees the {who} right now?' if main else 'Watching the road', '', G_, YE); J = a['s'] if a else 0
        for j, (n, v, c, t_) in enumerate((('Thermal camera', t, (240, 190, 110), word(t)), ('Normal camera', q, (240, 190, 110), word(q)), ('Radar', min(e / 12, 1), (240, 190, 110), f'{e} echoes'), ('Memory', 1 / (1 + np.exp(-a['mem'])) if a else max(0, 1 - main['age'] / 3) if main else 0, OR, '' if a or not main else f"{main['age']:.1f} s ago"), ('All together', J, YE, 'alarm' if a else 'from memory' if main else 'no alarm'))): yy = y + 48 + j * 28; T(im, CX + 14, yy + 6, n, 15, YE if j == 4 else W_ if v > .02 else G_, 600 if j == 4 else 400); bar(im, CX + 150, yy - 6, 190, 13, v, c, .5 if j in (0, 1) else d.m['limit'] if j == 4 else None); T(im, CX + 352, yy + 6, t_, 14, YE if j == 4 and main else G_)
        gx, gy, gw, gh = CX + 470, y + 34, 378, 134; T(im, gx + gw, y + 21, f'distance to the {who}, last 5 s. White: we need to stop', 12, G_, 400, 'r'); s.hist = [q_ for q_ in s.hist if d.t[f['k']] - q_[0] < 5] + [(d.t[f['k']], main['id'] if main else None, dist(main) if main else None, ds, colour(sec(main)) if main else None)]; pt = lambda tt, r: (int(gx + gw - (d.t[f['k']] - tt) / 5 * (gw - 34)), int(gy + gh - gh * min(r, 76) / 76))
        for r in (0, 20, 40, 60): yy = pt(0, r)[1]; cv2.line(im, (gx + 34, yy), (gx + gw, yy), LINE, 1); T(im, gx + 28, yy + 4, f'{r} m', 12, G_, 400, 'r')
        for p0, p1 in zip(s.hist, s.hist[1:]):
            cv2.line(im, pt(p0[0], p0[3]), pt(p1[0], p1[3]), (215, 215, 215), 1, 16)
            if p0[1] is not None and p0[1] == p1[1]: cv2.line(im, pt(p0[0], p0[2]), pt(p1[0], p1[2]), p1[4], 3, 16)
        fi = s.first.get(main['id']) if main else None; C = ('Beside us and out of sight. The memory holds the place.' if main and not main['a'] else 'A faster motorbike.' if off else 'Closer than our stopping distance.' if late else ('Animal near our way. It can run at any moment.' if ani else 'Person ahead. We can still stop.') if main else f"{len(quiet)} {'beside the road' if any(p.get('animal') for p in quiet) else ('people' if len(quiet) > 1 else 'person') + ' beside the road'}, not in our way." if quiet else 'The road ahead is free of people.' if not av else 'Vehicle ahead, nobody on foot.'); T(im, CX + CW // 2, 832, C, 24, W_, 600, 'c'); T(im, CX + CW // 2, 856, (f'first found at {fi[1]:.0f} m, {(f["k"] - fi[0]) / 10:.1f} s ago' if fi else d.m['title']), 15, G_, 400, 'c'); T(im, CX + CW // 2, 885, KEYS, 12, (140, 140, 140), 400, 'c')
        T(im, 14, 42, 'Night Confidence', 26, W_, 700); T(im, 14 + width('Night Confidence', 26, 700) + 12, 42, 'live', 26, OK if not run.pause else OR, 700); T(im, CX, 42, d.m['title'], 21, W_, 500); T(im, CX + CW, 42, f'{ego * 3.6:.0f} km/h', 26, W_, 700, 'r'); T(im, 1588, 42, 'recorded drive, computed live now' if not run.pause else 'paused', 15, G_, 400, 'r'); return im


def imitate(run):
    """only for tests without a person: looks ahead, and turns to a danger 0.7 s after the cue began"""
    c = run.calm; T_ = [p for p in getattr(c, 'D', []) if p['a'] > 0 and c.last - p['p']['cue'] > .7]; g = (T_[0]['x'], T_[0]['y']) if T_ else (CW * .42, CH * .5); c.xy = [c.xy[0] + .6 * (CX + g[0] - c.xy[0]), c.xy[1] + .6 * (CY + g[1] - c.xy[1])]


def poll():
    k = cv2.pollKey(); return k & 255 if k >= 0 else 255


def unpack():
    """the drives come in pieces, only the first time"""
    import tarfile, io; P = sorted(glob.glob(os.path.join(HOME, 'pieces', 'drives.tar.*'))); f = os.path.join(HOME, 'drives', 'complete.txt')
    if os.path.exists(f) or not P: return
    print('Unpacking the four night drives, only the first time ...', flush=True); tarfile.open(fileobj=io.BytesIO(b''.join(open(p, 'rb').read() for p in P))).extractall(HOME, filter='data'); open(f, 'w').write('ok')


def webcam(win):
    """asks before any camera is switched on"""
    if not os.path.exists(os.path.join(HOME, 'models', 'iris_landmark.onnx')): return None
    im = np.full((900, 1600, 3), BG, np.uint8); T(im, 800, 360, 'What shall be your eyes?', 34, W_, 600, 'c'); T(im, 800, 430, 'W   webcam: the system follows your real eyes', 22, W_, 500, 'c'); T(im, 800, 470, 'M   mouse: you move it to where you look', 22, W_, 500, 'c'); T(im, 800, 540, 'The webcam picture stays in the memory of this laptop. It is never saved and never sent.', 17, G_, 400, 'c'); k = 255
    while k not in (ord('w'), ord('m'), ord('W'), ord('M'), 27): cv2.imshow(win, im); k = cv2.waitKey(30); k = k & 255 if k >= 0 else 255
    if chr(k).lower() != 'w': return None
    q = im.copy(); q[:] = BG; T(q, 800, 440, 'Switching the webcam on ...', 28, W_, 600, 'c'); cv2.imshow(win, q); cv2.waitKey(50)
    try:
        import gaze; look = gaze.Look(os.path.join(HOME, 'models')); ok = look.open()
        if not ok: q[:] = BG; T(q, 800, 440, 'No webcam found. The mouse plays your eyes.', 28, W_, 600, 'c'); cv2.imshow(win, q); cv2.waitKey(3000); look.close(); return None
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        def key(): k = cv2.waitKey(10); k = k & 255 if k >= 0 else 255; return ord(chr(k).lower()) if k < 128 else 255
        if gaze.setup(look, lambda p: cv2.imshow(win, p), key, T): return look
        look.close()
    except Exception as e: print('webcam not usable:', repr(e)[:300], flush=True)
    return None


def main():
    unpack()
    print('Night Confidence live. Starting the detectors ...', flush=True); eyes = Eyes(); th, ca = sum(eyes.ms[n] for n in ('old', 'rain', 'animal')), eyes.ms['cam']; eyes.use3 = 'new' in eyes.ms and th + eyes.ms.get('new', 0) + ca / 2 < LIMIT; th += eyes.ms.get('new', 0) if eyes.use3 else 0; every = 1 if th + ca < 80 else 2; print(f'together {th + ca:.0f} ms per picture, camera on every {"picture" if every == 1 else "second picture"}', flush=True)
    F = sorted(glob.glob(os.path.join(HOME, 'drives', '[0-9]_*')) + glob.glob(os.path.join(HOME, 'drives', 'x5_*'))); i = 0; win = 'Night Confidence live'; shot = 0; os.makedirs(os.path.join(HOME, 'log'), exist_ok=True); rnd = 0
    if not SHOTS: cv2.namedWindow(win, cv2.WINDOW_NORMAL); cv2.resizeWindow(win, 1600, 900); cv2.setMouseCallback(win, lambda *a: now_run[0] and not look and now_run[0].calm.mouse(*a))
    now_run = [None]; look = None if SHOTS else webcam(win)
    while True:
        d = Drive(F[i % len(F)]); xy = now_run[0].calm.xy if now_run[0] else None; run = Run(d, eyes, every); run.calm.xy = xy or run.calm.xy; run.calm.err = look.err if look else 0.; now_run[0] = run; sc = Screen(d); last = None; go = None; pt = None; steps = between = 0
        def look_():
            if look: g_ = look.xy; run.calm.lost = g_ is None; run.calm.xy = g_ or run.calm.xy
        while go is None:
            with run.cv: f = run.out if run.out is not last else None
            if f is not None:
                last = f; t = now(); steps = 0; SHOTS and imitate(run); look_()
                lat = (t - f['due']) * 1000 + (sc.dt if hasattr(sc, 'dt') else 25.); im = sc.draw(f, run, lat)
                if not SHOTS: cv2.imshow(win, im)
                elif f['k'] % int(SHOTS) == 0: cv2.imwrite(os.path.join(HOME, 'log', f'shot_{i % len(F) + 1}_{f["k"]:03d}.png'), im)
            elif last is not None and not run.pause and sc.shown and steps < 2 and now() - sc.shown[-1] > .031 * (steps + 1) and run.out is last:      # two pictures between two real ones
                steps += 1; look_()
                if not SHOTS: cv2.imshow(win, sc.between(run, now() - sc.shown[-1]))
                elif last['k'] % int(SHOTS) == 0: cv2.imwrite(os.path.join(HOME, 'log', f'shot_{i % len(F) + 1}_{last["k"]:03d}_{steps}.png'), sc.between(run, now() - sc.shown[-1]))
                between += 1
            mid = now(); key = poll() if not SHOTS else 255; f is None and time.sleep(.001)
            if f is not None: e = now(); sc.dt = (e - t) * 1000; paint = (mid - t) * 1000; sc.shown.append(e); run.log.append(dict(k=f['k'], late=round((e - f['due']) * 1000, 1), draw=round(sc.dt, 1), window=round((e - mid) * 1000, 1), looked=f['looked'], ms={a: round(b, 1) for a, b in f['ms'].items()}, finds=[[round(c['s'], 4), *[round(v, 1) for v in c['b']]] for c in f['finds'] if c['s'] > .02], people=[[p['id'], round(float(p['X'][0]), 2), round(float(p['X'][1]), 2), p['n'], round(p['age'], 2), bool(p['a'])] for p in f['people']]))
            c = chr(key).lower() if key < 128 else ''
            if c == 'q' or key == 27: go = 'end'
            elif c in '12345' and c: go = int(c) - 1
            elif c == ' ':
                run.pause = not run.pause
                if run.pause: pt = now()
                else: run.shift(now() - pt)
            elif c == 'v': my['cars'] = not my['cars']
            elif c == 'c': my['clear'] = not my['clear']
            elif c == 'm' and look: look.close(); look = None; run.calm.err = 0.; run.calm.lost = False
            elif c == 'e': my['cue'] = not my['cue']
            elif c in 'yhrfbn' and c: n, v, lo, hi = {'y': ('yellow', .5, 2., 9.), 'h': ('yellow', -.5, 2., 9.), 'r': ('red', .25, .5, 6.), 'f': ('red', -.25, .5, 6.), 'b': ('light', .1, .4, 1.6), 'n': ('light', -.1, .4, 1.6)}[c]; my[n] = round(float(np.clip(my[n] + v, lo, hi)), 2); my['red'] = min(my['red'], my['yellow'] - .5)
            if go is None and run.end and run.box is None and last is not None and last is run.out and not run.th[1].is_alive(): go = i + 1
            if not SHOTS and go is None and last is not None and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1: go = 'end'
        run.stop = True; [t.join(1) for t in run.th]; json.dump(my, open(SET, 'w')); L = [x['late'] for x in run.log]
        if len(L) > 5: rnd += 1; r = dict(drive=d.name, detectors_ms={a: round(b, 1) for a, b in eyes.ms.items()}, where=eyes.where, camera_every=every, pictures=len(L), between=between, skipped=run.skip, late_ms=dict(half=round(float(np.median(L)), 1), nine_of_ten=round(float(np.percentile(L, 90)), 1), worst=max(L)), looks=run.calm.log, eyes='webcam' if look else 'mouse', eyes_error_px=look.err if look else None, eyes_ms=round(look.ms, 1) if look else None, dangers=sum(p['first'] is not None for p in run.calm.P.values()), settings=dict(my), log=run.log); json.dump(r, open(os.path.join(HOME, 'log', f'{os.path.basename(d.dir)}_{rnd:02d}.json'), 'w')); print(f"{d.m['title']}: {len(L)} pictures, {run.skip} skipped, picture to screen {r['late_ms']['half']:.0f} ms, nine of ten under {r['late_ms']['nine_of_ten']:.0f} ms", flush=True)
        if go == 'end' or (SHOTS and i + 1 >= len(F)): break
        i = go
    if look: look.close()
    print('End. Write "done" to Claude, the measurements are saved.')


if __name__ == '__main__': main()
