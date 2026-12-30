"""film of the joined system. usage: python film.py <data> <detections> <out.mp4> [still seconds ...]"""
import sys, os, json, pickle, subprocess, numpy as np, cv2
OUT = sys.argv[3]; ST = [float(v) for v in sys.argv[4:]]
from PIL import Image, ImageDraw, ImageFont
import joined as J; from joined import *; from memory import Memory
J.WIDE = True; CA = '/tmp/film_data2.pkl'; SC = [('Light_Rain/2025_07_16_20_56_54', 0, 66, 3), ('Clear/2025_06_27_02_37_22', 52, 134, 6)]      # drive, first, last picture, output pictures per recorded one (3 = real speed)
SC[0] = (SC[0][0], 0, 66, 6); ON = [10, 52]


def data():
    if os.path.exists(CA): return pickle.load(open(CA, 'rb'))
    dets = {k: json.load(open(os.path.join(DET, k + '.json'))) for k in ('old', 'rain', 'cam')}; D = {n: Drive(n) for n in T}; [d.full() for d in D.values()]
    O = {n: candidates(D[n], dets) for n in T}; R = run(D, O, ('cam', 'radar', 'memory'), every=1); TH = json.load(open(os.path.join(H, 'results', 'scores2.json')))['B whole view']['JOINED']['threshold']; o = {}
    for n in [s[0] for s in SC]:
        d = D[n]; E = Memory(d); fr = []
        for k in range(d.n):
            t = d.t[k]; S_ = []
            for v in E.step(k, [x for x in R[f'{n}/{k}'] if x[0] > TH]):
                b = v[1]; ar = lambda q: (q[2] - q[0]) * (q[3] - q[1])            # one outline per person
                if not any(max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])) > .4 * min(ar(b), ar(c)) for _, c, _ in S_): S_.append(v)
            vis = S_; P = [(m['id'], E.local(m), t - m['seen'], m['n']) for m in E.TR]
            fr.append(dict(vis=vis, places=P, R={a: O[n][k]['R'][a] for a in ('u', 'z', 'res', 'v')}, ego=O[n][k]['R']['ego'], t=t))
        o[n] = fr
    pickle.dump(o, open(CA, 'wb')); return o


def enhance(im):
    im = cv2.fastNlMeansDenoisingColored(im, None, 5, 9, 5, 13); f = (im.astype(np.float32) / 255) ** 2.0 * np.float32([1.25, .93, 1.2]); L = f.max(2); s = cv2.resize(np.log(L + .003), (350, 219), interpolation=3)
    for _ in range(2): s = cv2.bilateralFilter(s, -1, 1.1, 9)
    B = np.exp(cv2.resize(cv2.GaussianBlur(s, (0, 0), 1.5), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)); Tt = .34 * (B / (B + .03)) / (1 + B * 1.2) + .02; g = np.clip(Tt / (B + .004), .2, 14); o = f * g[..., None]; Y = o @ np.float32([.0722, .7152, .2126]); o = Y[..., None] + (o - Y[..., None]) * .85
    return (np.clip(o, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


F0 = '/usr/share/fonts/opentype/inter/Inter-'; font = lambda s, w='Medium': ImageFont.truetype(F0 + w + '.otf', s)
BG = (28, 22, 20); MW, MH = 1400, 875; MX, MY = 20, 84; RX, RW = 1440, 460; S = MW / 1920
def col(sec): return (205, 205, 200) if sec > 5 else tuple(int(v) for v in np.array([[0, 212, 255], [0, 140, 255], [40, 60, 240]][0 if sec > 3 else 1 if sec > 1.8 else 2]))
def text(im, L):
    p = Image.fromarray(im[..., ::-1]); d = ImageDraw.Draw(p)
    for x, y, s, f, c, a in L: d.text((x, y), s, font=f, fill=c, anchor=a)
    im[:] = np.asarray(p)[..., ::-1]
def tag(im, x, y, s, c):
    f = font(22, 'SemiBold'); w = f.getlength(s) + 18; x = int(np.clip(x - w / 2, MX + 4, MX + MW - w - 4)); y = int(max(y, MY + 4)); cv2.rectangle(im, (x, y), (int(x + w), y + 32), c, -1, 16); text(im, [(x + 9, y + 16, s, f, (20, 20, 24), 'lm')])


def pictures():
    A = data(); G = lambda a: 1 - (1 - a) ** 3
    def card(L, n):
        for i in range(n):
            im = np.full((1080, 1920, 3), BG, np.uint8); text(im, L); a = min(1, i / 12, (n - 1 - i) / 10); yield cv2.addWeighted(im, a, np.full_like(im, BG), 1 - a, 0)
    yield ('card', [(960, 470, 'Night Confidence', font(76, 'SemiBold'), (245, 243, 238), 'mm'), (960, 550, 'Everything joined: thermal camera, normal camera, radar, memory', font(32), (190, 190, 190), 'mm'), (960, 604, 'Real recordings, Korea, 2025', font(24, 'Regular'), (150, 150, 150), 'mm')], 80)
    C = [[(0, 'Can you see the person crossing?', 'This is the normal camera. Raindrops on the glass, almost no light.'), (10, 'The joined system finds the person.', 'Heat from the thermal camera, distance from radar and size.'), (19, 'Grey box on the left: a false alarm.', 'A warm spot at the oncoming car. This is counted as an error.'), (27, 'Colour: how many seconds away, at our speed.', 'Yellow 5 s, orange 3 s, red 1.8 s.'), (39, 'Gone from the picture, but not forgotten.', 'The memory keeps the last place while the car drives on.')],
         [(52, 'A dry night. Somebody stands at the kerb.', ''), (80, 'Found by its heat, followed through the drive.', ''), (111, 'Now beside the car. No camera sees this person.', 'The memory still knows the place.')]]
    for q, (n, a, b, m) in enumerate(SC): 
        for i in range((b - a) * m): yield ('scene', q, a + i / m, i, (b - a) * m, C[q])
    sc = json.load(open(os.path.join(H, 'results', 'scores2.json')))['A thermal picture']; be = json.load(open(os.path.join(H, 'results', 'beside.json'))); p = lambda k, w: f"{100 * sc[k][w][0]:.0f} %"; w = (245, 243, 238); g = (165, 165, 165); L = [(110, 90, 'People found, ten night drives, same number of false alarms', font(38, 'SemiBold'), w, 'lm')]
    for i, h in enumerate(('Rain', 'Dry', 'All')): L.append((1000 + i * 270, 200, h, font(28), g, 'mm'))
    for j, (k, nm) in enumerate((('normal camera', 'Normal camera alone'), ('old thermal', 'Thermal camera, first detector'), ('pair (used until now)', 'Both thermal detectors, best until today'), ('JOINED', 'Everything joined'))):
        c = (255, 200, 40) if k == 'JOINED' else w; L.append((110, 290 + j * 105, nm, font(34, 'SemiBold' if k == 'JOINED' else 'Medium'), c, 'lm')); L += [(1000 + i * 270, 290 + j * 105, p(k, v), font(52, 'SemiBold'), c, 'mm') for i, v in enumerate(('rain', 'dry', 'all'))]
    L += [(110, 770, f"Beside the car, outside the thermal picture: memory still had the right place in {be['beside_the_car'][0]} of {be['beside_the_car'][1]} moments.", font(28), w, 'lm'), (110, 820, f"It also kept a place without a labelled person {be['false_memories']} times in {be['pictures']} pictures. That has to get better.", font(26, 'Regular'), g, 'lm'),
          (110, 900, f"{sc['JOINED']['all'][1]} labelled moments inside the thermal picture, only {sc['JOINED']['rain'][1]} in rain. 1 false alarm in 10 pictures.", font(24, 'Regular'), g, 'lm')]; yield ('card', L, 270)
    yield ('card', [(160, 330 + i * 56, s, font(28), w, 'lm') for i, s in enumerate(('Calculated afterwards from recorded drives. Not live and not a driving aid.', 'Tonight\'s own picture, brightened. Pictures between the recorded ones (10 per second) are calculated.', 'Two chosen scenes, played at half speed. The numbers come from all ten drives.', 'A colour means "could still happen", not "will happen".'))] + [(160, 640, 'Data: DSERT-RoLL dataset (Jeong et al.), CC BY-NC 4.0, pictures modified. Number plates and faces cannot be read.', font(21, 'Regular'), g, 'lm'), (160, 674, 'Independent student project by Saga Dileep Sai, made with AI help.', font(21, 'Regular'), g, 'lm')], 190)


CACHE = {}
def raw(n, k, e):
    if (n, k, e) not in CACHE:
        if len(CACHE) > 8: CACHE.pop(next(iter(CACHE)))
        im = cv2.resize(cv2.imread(os.path.join(ROOT, DR[n].F[k]['sensor']['rgb_left_path'])), (MW, MH), interpolation=cv2.INTER_AREA); CACHE[(n, k, e)] = enhance(im) if e else im
    return CACHE[(n, k, e)]
def heat(n, k): return cv2.imread(os.path.join(ROOT, DR[n].F[k]['sensor']['thermal_left_path']), 0)
SPEED = 'half speed'; HOOK = None; DIS = cv2.DISOpticalFlow_create(1); FL = {}
def between(A, B, a, key):
    if a < .01: return A.copy()
    if key not in FL:
        FL.clear(); g = [cv2.resize(cv2.cvtColor(v, 6), None, fx=.5, fy=.5) for v in (A, B)]; f, r = DIS.calc(g[0], g[1], None), DIS.calc(g[1], g[0], None); y, x = np.mgrid[:g[0].shape[0], :g[0].shape[1]].astype(np.float32); bad = np.linalg.norm(f + cv2.remap(r, x + f[..., 0], y + f[..., 1], 1), axis=2); FL[key] = [cv2.resize(v, (A.shape[1], A.shape[0])) for v in (f * 2, r * 2, bad)]
    f, r, bad = FL[key]; y, x = np.mgrid[:A.shape[0], :A.shape[1]].astype(np.float32); I = cv2.remap(A, x - a * f[..., 0], y - a * f[..., 1], 1, borderMode=1); K = cv2.remap(B, x - (1 - a) * r[..., 0], y - (1 - a) * r[..., 1], 1, borderMode=1); o = cv2.addWeighted(I, 1 - a, K, a, 0)
    w = (cv2.GaussianBlur((bad > 6).astype(np.float32), (0, 0), 4) * 255).astype(np.uint8); w = cv2.merge([w] * 3).astype(np.float32) / 255; c = cv2.addWeighted(A, 1 - a, B, a, 0); return (o * (1 - w) + c * w).astype(np.uint8)


def scene(q, t, i, N, CP):
    n = SC[q][0]; d = DR[n]; k = int(t); a = t - k; k2 = min(k + 1, d.n - 1); A, B = DATA[n][k], DATA[n][k2]; im = np.full((1080, 1920, 3), BG, np.uint8); on = np.clip((t - ON[q]) / 1.5, 0, 1)
    m = between(raw(n, k, False), raw(n, k2, False), a, (n, k, 0)) if on < 1 else None
    if on > 0:
        e = between(raw(n, k, True), raw(n, k2, True), a, (n, k, 1)); x = int(MW * on)
        if on < 1: m[:, :x] = e[:, :x]; m[:, max(x - 2, 0):x + 1] = 255
        else: m = e
    ego = max((A['ego'] + B['ego']) / 2, .5); L = []; pl = {p[0]: p for p in A['places']}; p2 = {p[0]: p for p in B['places']}; bb = {v[0]: v[1] for v in B['vis']}; shown = set(); hv = heat(n, k if a < .5 else k2)
    if HOOK: m, hv = HOOK('pictures', q, t, m, hv)
    def cambox(b):
        z = d.Kt[1, 1] * PH / (b[3] - b[1]); X = d.lift((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z); c = d.Lc[:3, :3] @ X + d.Lc[:3, 3]; f = d.Kc[0, 0] / c[2] * z / d.Kt[0, 0]; u, v = c[0] / c[2] * d.Kc[0, 0] + d.Kc[0, 2], c[1] / c[2] * d.Kc[1, 1] + d.Kc[1, 2]; w, h = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2; return np.array([u - w, v - h, u + w, v + h]) * S
    cv2.setNumThreads(2)
    if on > 0:
        for (id_, b, s) in A['vis']:
            if id_ not in pl or pl[id_][3] < 2: continue
            shown.add(id_); bt = np.array(b) * (1 - a) + np.array(bb.get(id_, b)) * a; c = cambox(bt); dist = float(np.linalg.norm(pl[id_][1] * (1 - a) + p2.get(id_, pl[id_])[1] * a)); cc = col(dist / ego)
            if c[0] > MW * on or c[2] < 0: continue
            # the heat picture inside the box, in the colour of the danger
            near = np.array(b if a < .5 else bb.get(id_, b)); x0, y0, x1, y1 = [int(v) for v in np.r_[near[:2] - 2, near[2:] + 3]]; x0, y0 = max(x0, 0), max(y0, 0); h = hv[y0:y1, x0:x1]
            cx0, cy0, cx1, cy1 = [int(round(v)) for v in c]
            if h.size and h.shape[1] > 3 and h.shape[0] > 5:
                w, hh = max(int(h.shape[1] / (bt[2] - bt[0]) * (cx1 - cx0)), 3), max(int(h.shape[0] / (bt[3] - bt[1]) * (cy1 - cy0)), 6); g = cv2.GaussianBlur(cv2.resize(h, (w, hh), interpolation=cv2.INTER_CUBIC).astype(np.float32), (0, 0), 1.2); lo, hi = np.percentile(g, [45, 97]); M = np.clip((g - lo - .35 * (hi - lo)) / (.4 * (hi - lo) + 1), 0, 1); ox, oy = int((cx0 + cx1) / 2 - w / 2), int((cy0 + cy1) / 2 - hh / 2); X0, Y0, X1, Y1 = max(ox, 0), max(oy, 0), min(ox + w, MW), min(oy + hh, MH)
                if X1 > X0 and Y1 > Y0: M = M[Y0 - oy:Y1 - oy, X0 - ox:X1 - ox, None] * .72; m[Y0:Y1, X0:X1] = (m[Y0:Y1, X0:X1] * (1 - M) + np.float32(cc) * M).astype(np.uint8)
            if s != 0: cv2.rectangle(m, (cx0 - 5, cy0 - 5), (cx1 + 5, cy1 + 5), cc, 2, 16)
            else:                                             # only remembered at this moment
                for z in range(cx0 - 5, cx1 + 5, 12): cv2.line(m, (z, cy0 - 5), (min(z + 6, cx1 + 5), cy0 - 5), cc, 3); cv2.line(m, (z, cy1 + 5), (min(z + 6, cx1 + 5), cy1 + 5), cc, 3)
                for z in range(cy0 - 5, cy1 + 5, 12): cv2.line(m, (cx0 - 5, z), (cx0 - 5, min(z + 6, cy1 + 5)), cc, 3); cv2.line(m, (cx1 + 5, z), (cx1 + 5, min(z + 6, cy1 + 5)), cc, 3)
            L.append(((cx0 + cx1) / 2 + MX, cy0 - 46 + MY, f'{dist:.0f} m', cc))
    im[MY:MY + MH, MX:MX + MW] = m; gho = []
    if on > 0:
        for id_, X, age, nn in A['places']:
            if id_ in shown or nn < 3 or age < .15: continue
            X = X * (1 - a) + p2.get(id_, (0, X))[1] * a; ang = np.degrees(np.arctan2(X[1], X[0])); 
            if X[0] < -4 or abs(ang) < 27 or np.linalg.norm(X) > 15: continue
            gho.append((X, age))
    for x, y, s, c in L: tag(im, x, y, s, c)
    for X, age in sorted(gho, key=lambda g: np.linalg.norm(g[0]))[:2]:
        r = np.linalg.norm(X); left = X[1] > 0; c = (0, 170, 255); x = MX + 26 if left else MX + MW - 26; s = -1 if left else 1; y = MY + 470
        cv2.polylines(im, [np.int32([[x - s * 14, y - 26], [x + s * 10, y], [x - s * 14, y + 26]])], False, c, 7, 16); tag(im, x - s * 110, y - 62, f'Remembered: {r:.0f} m', c); break
    # view from above
    bx, by, bw, bh = RX, MY, RW, 520; cv2.rectangle(im, (bx, by), (bx + bw, by + bh), (44, 36, 33), -1); sc = 11.; ox, oy = bx + bw / 2, by + bh - 70; pt = lambda X: (int(ox - X[1] * sc), int(oy - X[0] * sc)); inside = lambda p: bx + 4 < p[0] < bx + bw - 4 and by + 4 < p[1] < by + bh - 4
    P0 = im[:, :RX].copy()
    for r in (10, 20, 30, 40): cv2.ellipse(im, (int(ox), int(oy)), (int(r * sc), int(r * sc)), 0, 180 + 48, 360 - 48, (70, 60, 56), 1, 16)
    for g in (np.radians(29), np.radians(-31)): cv2.line(im, pt((0, 0)), pt((38 * np.cos(g), 38 * np.sin(g))) if abs(38 * np.sin(g) * sc) < bw / 2 else pt((bw / 2 / sc / abs(np.tan(g)), np.sign(g) * bw / 2 / sc)), (90, 78, 72), 1, 16)
    R = A['R'] if a < .5 else B['R']; dx = ego * .1 * (a if a < .5 else a - 1); xs, zs = (R['u'] - d.Kt[0, 2]) / d.Kt[0, 0] * R['z'], R['z']; hgt = (R['v'] - d.Kt[1, 2]) / d.Kt[1, 1] * zs
    for u, z, v in zip(xs, zs, R['res']):
        p = (int(ox + u * sc), int(oy - (z - dx) * sc))
        if inside(p) and z > 1: cv2.circle(im, p, 2, (235, 200, 120) if abs(v) > .5 else (120, 104, 96), -1, 16)
    im[:, :RX] = P0; im[:by, bx:] = BG; im[by + bh:, bx:] = BG; im[:, bx + bw:] = BG
    cv2.rectangle(im, (int(ox - 10), int(oy - 6)), (int(ox + 10), int(oy + 40)), (225, 225, 225), -1, 16)
    if on > 0:
        for id_, X, age, nn in A['places']:
            Y = X * (1 - a) + p2.get(id_, (0, X))[1] * a; p = pt(Y)
            if nn < 3 or not inside(p): continue
            if id_ in shown: cv2.circle(im, p, 9, col(np.linalg.norm(Y) / ego), -1, 16)
            else: cv2.circle(im, p, 10, (0, 170, 255), 2, 16)
    # thermal picture
    ty = by + bh + 44; th = cv2.LUT(hv, np.clip((np.arange(256) - np.percentile(hv[80:330], 1)) * 235 / (np.percentile(hv[80:330], 99.8) - np.percentile(hv[80:330], 1) + 1), 0, 255).astype(np.uint8)); th = cv2.cvtColor(cv2.resize(th[70:362], (RW, int(292 * RW / 480)), interpolation=cv2.INTER_CUBIC), 8)
    im[ty:ty + th.shape[0], RX:RX + RW] = th
    if on > 0:
        for v in (A if a < .5 else B)['vis']:
            b = np.array(v[1]) * RW / 480 - np.array([0, 70, 0, 70]) * RW / 480; x0, y0, x1, y1 = [int(round(z)) for z in b]; x0, x1, y0, y1 = max(x0, 0), min(x1, RW - 1), max(y0, 0), min(y1, th.shape[0] - 1)
            if x1 - x0 > 2 and y1 > y0: cv2.rectangle(im, (RX + x0 - 2, ty + y0 - 2), (RX + x1 + 2, ty + y1 + 2), (0, 200, 255), 2, 16)
    w, g = (245, 243, 238), (165, 165, 165); cp = [c for c in CP if t >= c[0]][-1]; yy = MY + MH
    text(im, [(MX + 2, 44, 'The normal camera' if on == 0 else 'What the driver would see', font(32, 'SemiBold'), w, 'lm'), (MX + MW, 46, SPEED, font(22, 'Regular'), g, 'rm'), (RX, 58, 'From above: radar dots, people, memory', font(20), g, 'lm'), (RX, ty - 18, 'Thermal camera', font(20), g, 'lm'), (MX + 2, yy + 38, cp[1], font(32, 'SemiBold'), w, 'lm'), (MX + 2, yy + 78, cp[2], font(24, 'Regular'), g, 'lm'),
              (RX + 14, by + bh - 20, 'ring = remembered', font(18, 'Regular'), (255, 170, 0), 'lm'), (RX + bw - 12, int(oy - 20 * sc), '20 m', font(16, 'Regular'), g, 'rm')])
    if HOOK: HOOK('panel', q, t, im, None)
    f = min(1, i / 8, (N - 1 - i) / 8); return im if f >= 1 else cv2.addWeighted(im, f, np.full_like(im, BG), 1 - f, 0)


def main(pictures, data):
    global DR, DATA
    DR = {n: Drive(n) for n in [s[0] for s in SC]}; DATA = data(); seq = []
    for p in pictures():
        if p[0] == 'card': seq += [('card', p[1], i, p[2]) for i in range(p[2])]
        else: seq.append(p)
    print(len(seq) / 30, 's')
    def draw(p):
        if p[0] == 'scene': return scene(*p[1:])
        im = np.full((1080, 1920, 3), BG, np.uint8); text(im, p[1]); a = max(0, min(1, p[2] / 12, (p[3] - 1 - p[2]) / 10)); return cv2.addWeighted(im, a, np.full_like(im, BG), 1 - a, 0)
    if ST: 
        for s in ST: cv2.imwrite(f'{OUT}_{s:05.1f}.jpg', cv2.resize(draw(seq[int(s * 30)]), (960, 540), interpolation=3))
    else:
        w = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '19', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT + '.part.mp4'], stdin=subprocess.PIPE); last = (None, None)
        for p in seq:
            key = (id(p[1]), 1) if p[0] == 'card' and 12 <= p[2] <= p[3] - 11 else None
            f = last[1] if key and key == last[0] else draw(p); last = (key, f); w.stdin.write(f[..., ::-1].tobytes())
        w.stdin.close(); assert w.wait() == 0; os.replace(OUT + '.part.mp4', OUT)


if __name__ == '__main__': main(pictures, data)
