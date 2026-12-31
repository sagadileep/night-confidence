"""Film of the night rides: old version against the four together, same picture for both. Runs on the laptop, the pictures stay there.
usage: python film.py <film.json> <LYNRED range zip | fake> <out folder> scene <0..6> | still <0..6> <picture number> <png> | join"""
import sys, os, json, zipfile, functools, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
J, SRC, OUT, WHAT = sys.argv[1:5]; W, H, FPS = 1920, 1080, 30; D = json.load(open(J)); L = D['limit']; os.makedirs(OUT, exist_ok=True)
INK, DIM, BG, LINE = (240, 240, 236), (158, 164, 172), (20, 16, 13), (74, 66, 60)[::-1]; OLD_, NEW_, BAD, RED = (92, 178, 250), (170, 226, 96), (70, 120, 255), (72, 72, 226)      # BGR
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'
@functools.lru_cache(4000)
def glyph(t, s, b):
    f = ImageFont.truetype(FONT % ('-Bold' if b else ''), s); x0, y0, x1, y1 = f.getbbox(t); i = Image.new('L', (x1 + 4, int(s * 1.4)), 0); ImageDraw.Draw(i).text((0, 0), t, 255, f); return np.asarray(i, np.float32)[..., None] / 255
def text(im, t, x, y, s=28, c=INK, b=False, a='l'):
    g = glyph(t, s, b); h, w = g.shape[:2]; x = int(x - (w / 2 if a == 'c' else w if a == 'r' else 0)); y = int(y); X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if X1 > X0 and Y1 > Y0: q = im[Y0:Y1, X0:X1]; m = g[Y0 - y:Y1 - y, X0 - x:X1 - x]; im[Y0:Y1, X0:X1] = (q * (1 - m) + np.array(c, np.float32) * m).astype(np.uint8)
    return w
def box(im, b, c, t=3): x0, y0, x1, y1 = [int(round(v)) for v in b]; cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 0), t + 4, cv2.LINE_AA); cv2.rectangle(im, (x0, y0), (x1, y1), c, t, cv2.LINE_AA)
class Pictures:
    def __init__(s): s.z = None if SRC == 'fake' else zipfile.ZipFile(SRC)
    def __call__(s, sc, t):
        if s.z: return cv2.imdecode(np.frombuffer(s.z.read(f"{sc['file']}_{t:08d}.png"), np.uint8), 0)
        im = np.full((480, 640), 45, np.uint8); im[150:] = 170; cv2.fillPoly(im, [np.array([(230, 150), (250, 150), (560, 480), (-60, 480)])], 205); r = min(sc['rows'], key=lambda r: abs(r['t'] - t)); u, v, h = r['u'], r['v'], r['h']; cv2.ellipse(im, (int(u), int(v)), (max(int(h * .16), 1), max(int(h * .5), 2)), 0, 0, 360, 110, -1); return cv2.GaussianBlur(im, (3, 3), 0)
def lights(sc, n):
    """light on after two looks in a row (3 looks a second, as in the exam); it stays while he was seen within the last second"""
    on, last, prev, first, o = False, -999, False, None, []
    for r in sc['rows']:
        hit = bool(r[n] and r[n][0] > L[n]); t = r['t']
        if hit: last = t
        if (t - 3) % 9 == 0:
            if not on and hit and prev: on = True; first = first or (t, r['d'])
            prev = hit
        if on and t - last > 27: on = False; prev = False
        o.append(on)
    return o, first
RX = lambda d: 150 + d * 7.9
def ruler(im, d, F, note):
    y = 985; cv2.rectangle(im, (int(RX(0)), y - 9), (int(RX(97)), y + 9), (52, 44, 120), -1); cv2.rectangle(im, (int(RX(97)), y - 9), (int(RX(210)), y + 9), (62, 70, 52), -1)
    for m in range(0, 211, 50): cv2.line(im, (int(RX(m)), y + 10), (int(RX(m)), y + 18), DIM, 2); m != 100 and text(im, f'{m} m', RX(m), y + 22, 22, DIM, a='c')
    cv2.line(im, (int(RX(97)), y - 14), (int(RX(97)), y + 30), INK, 3); text(im, '97 m to stop at 100 km/h', RX(97), y + 34, 24, INK, True, 'c')
    text(im, 'CAR', RX(0) - 16, y - 16, 24, INK, True, 'r')
    for n, c, up, nm in (('old', OLD_, 34, 'old'), ('four', NEW_, 72, 'four together')):
        if F.get(n): x = int(RX(F[n])); cv2.line(im, (x, y - 10), (x, y - up), c, 3); cv2.circle(im, (x, y - 10), 6, c, -1, cv2.LINE_AA); left = n == 'old' and F.get('four', 0) > F[n] + 1; text(im, f'{nm}: light at {F[n]:.0f} m', x + (-10 if left else 10), y - up - 12, 24, c, True, 'r' if left else 'l')
    x = int(RX(min(d, 212))); cv2.circle(im, (x, y), 15, (0, 0, 0), -1, cv2.LINE_AA); cv2.circle(im, (x, y), 12, INK, -1, cv2.LINE_AA)
PX, PY, PW, PH = (40, 980), 142, 900, 675; K = PW / 640
def frame(sc, P, t, S, F, dark, note='', title='', sub=''):
    im = np.full((H, W, 3), BG, np.uint8); rows = sc['rows']; T = [r['t'] for r in rows]; i = min(max(np.searchsorted(T, t, 'right') - 1, 0), len(rows) - 1); r = rows[i]; q = rows[min(i + 1, len(rows) - 1)]; w = 0 if q is r else (t - r['t']) / max(q['t'] - r['t'], 1); u, v, h, d = [r[k] * (1 - w) + q[k] * w for k in ('u', 'v', 'h', 'd')]
    raw = P(sc, t); g = cv2.cvtColor(cv2.resize(raw, (PW, PH), interpolation=cv2.INTER_CUBIC), 8); Z = 230; e = max(h * 1.1, 14); M = np.float32([[Z / (2 * e), 0, Z / 2 - u * Z / (2 * e)], [0, Z / (2 * e), Z / 2 - v * Z / (2 * e)]]); zoom = cv2.cvtColor(cv2.warpAffine(raw, M, (Z, Z), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 8)
    text(im, title, 40, 20, 36, INK, True); text(im, sub, 40, 66, 24, DIM); text(im, f'{d:.0f} m away', W - 40, 20, 40, INK, True, 'r')
    for n, x, c, nm in (('old', PX[0], OLD_, 'OLD VERSION'), ('four', PX[1], NEW_, 'FOUR TOGETHER')):
        on = S[n][i]; p = g.copy(); a = dark[n]
        if a > 0: m = np.zeros((PH, PW), np.float32); cv2.ellipse(m, (int(u * K), int(v * K)), (int(max(h * K * .9, 46)), int(max(h * K * 1.0, 52))), 0, 0, 360, 1, -1); m = cv2.GaussianBlur(m, (0, 0), 14)[..., None]; p = np.clip(p * (1 - .5 * a * (1 - m)) + 26 * a * m, 0, 255).astype(np.uint8)
        yy = int((v - h / 2) * K) - 12; ux = int(u * K); z = zoom.copy()
        if on and r[n]:
            b = r[n][1:]; du, dv = u - r['u'], v - r['v']; b = [b[0] + du, b[1] + dv, b[2] + du, b[3] + dv]; box(p, [v_ * K for v_ in b], c); s = Z / (2 * e); box(z, [(b[0] - u) * s + Z / 2, (b[1] - v) * s + Z / 2, (b[2] - u) * s + Z / 2, (b[3] - v) * s + Z / 2], c, 2)
        else: cv2.fillConvexPoly(p, np.array([(ux, yy), (ux - 9, yy - 16), (ux + 9, yy - 16)]), (0, 0, 0), cv2.LINE_AA); cv2.fillConvexPoly(p, np.array([(ux, yy - 3), (ux - 6, yy - 14), (ux + 6, yy - 14)]), INK, cv2.LINE_AA)
        for b in r[n + '_x']: box(p, [v_ * K for v_ in b[1:]], BAD, 2)
        p[14:14 + Z, PW - Z - 14:PW - 14] = z; cv2.rectangle(p, (PW - Z - 15, 13), (PW - 14, 14 + Z), INK, 2); im[PY:PY + PH, x:x + PW] = p; text(im, 'zoom', x + PW - Z - 6, PY + 12 + Z - 34, 22, (0, 0, 0), True); text(im, 'zoom', x + PW - Z - 8, PY + 10 + Z - 34, 22, INK, True); text(im, nm, x, PY - 38, 26, c, True)
        cv2.rectangle(im, (x, PY + PH), (x + PW, PY + PH + 50), c if on else (44, 38, 34), -1); text(im, 'LIGHT ON HIM' if on else 'NOT SURE YET, NO LIGHT' if not F.get(n) else 'LOST FOR A MOMENT, NO LIGHT', x + PW / 2, PY + PH + 8, 28, (14, 14, 14) if on else INK, True, 'c'); cv2.rectangle(im, (x, PY), (x + PW - 1, PY + PH + 50), c if on else LINE, 3)
        if r[n + '_x']: text(im, 'wrong find', x + PW, PY - 36, 22, BAD, True, 'r')
    ruler(im, d, F, note)
    if note:
        g2 = glyph(note, 34, True).shape[1]; x0 = W // 2 - g2 // 2 - 28; cv2.rectangle(im, (x0, 700), (x0 + g2 + 56, 772), (12, 12, 12), -1); cv2.rectangle(im, (x0, 700), (x0 + g2 + 56, 772), INK, 2); text(im, note, W // 2, 714, 34, INK, True, 'c')
    return im
RIDES = ((0, 594, 1155, 1, 'Ride 1: country road at night, he comes at 20 km/h', 'Real heat camera pictures. Both sides see the same picture.'), (1, 1461, 2919, 3, 'Ride 2: country road, slow rider. Our hardest ride', 'Shown three times as fast.'), (2, 3, 828, 2, 'Ride 3: street in town', 'Shown twice as fast.'))
def ride(k):
    i, a, b, sp, title, sub = RIDES[k]; sc = D['scenes'][i]; P = Pictures(); S, first = {}, {}
    for n in ('old', 'four'): S[n], first[n] = lights(sc, n)
    F = {}; dark = dict(old=0., four=0.); T = [r['t'] for r in sc['rows']]; t = a; same = first['old'] == first['four']
    while t <= b:
        j = min(max(np.searchsorted(T, t, 'right') - 1, 0), len(T) - 1); new = [n for n in ('four', 'old') if n not in F and first[n] and t >= first[n][0]]
        for n in new: F[n] = first[n][1]
        for n in dark: dark[n] = float(np.clip(dark[n] + (.1 if S[n][j] else -.1), 0, 1))
        yield functools.partial(frame, sc, P, t, S, dict(F), dict(dark), '', title, sub)
        if new:
            note = f'Both see him from the start, {F["old"]:.0f} m away.' if same else f'Four together: light on, {F["four"]:.0f} m away.' if new[0] == 'four' else f'Old version: light on, {F["old"]:.0f} m away. That is {round(F["four"]) - round(F["old"])} m later.'
            for q in range(72):
                for n in new: dark[n] = float(np.clip(dark[n] + .1, 0, 1))
                yield functools.partial(frame, sc, P, t, S, dict(F), dict(dark), note, title, sub)
        t += sp
def card(lines, table=None):
    im = np.full((H, W, 3), BG, np.uint8)
    for t, y, s, c, b in lines: text(im, t, W // 2, y, s, c, b, 'c')
    if table:
        for r, row in enumerate(table):
            y = 330 + r * 92
            if r: cv2.line(im, (300, y - 18), (1620, y - 18), LINE, 2)
            for x, v, c, b, al in row: text(im, v, x, y, 34, c, b, al)
    return im
CARDS = {
    0: (4.5, dict(lines=[('Night Confidence', 330, 34, DIM, True), ('Who sees the cyclist first?', 400, 76, INK, True), ('Real night recordings, heat camera only', 530, 36, INK, False), ('One old detector against four that vote together', 586, 36, INK, False)])),
    1: (6.5, dict(lines=[('A car at 100 km/h needs 97 m to stop', 370, 60, INK, True), ('1.5 seconds to react, then full braking on a dry road.', 480, 36, DIM, False), ('So the light has to be on him before 97 m.', 560, 40, NEW_, True), ('A light comes only after two sure looks in a row.', 640, 36, DIM, False)])),
    5: (11, dict(lines=[('In time at 100 km/h, out of 100 test drives', 200, 48, INK, True), ('Alarm limit: 1 wrong find in 100 pictures. Sharp heat camera alone.', 860, 28, DIM, False), ('Still weak: 120 km/h (1 of 100), a woman in winter (55), a man with a dog (58).', 910, 30, INK, False), ('The camera stands still and the road is free. Few different people.', 958, 28, DIM, False)], table=[[(320, '', INK, False, 'l'), (1180, 'Old', OLD_, True, 'r'), (1600, 'Four together', NEW_, True, 'r')], [(320, 'Cyclist, 8 new night rides', INK, False, 'l'), (1180, '87', INK, True, 'r'), (1600, '93', NEW_, True, 'r')], [(320, 'People on foot, 6 known recordings', INK, False, 'l'), (1180, '59', INK, True, 'r'), (1600, '84', NEW_, True, 'r')], [(320, 'Goal', DIM, False, 'l'), (1600, '90', DIM, True, 'r')]])),
    6: (5, dict(lines=[('Night Confidence, a project by Dileep Sai Saga', 400, 44, INK, True), ('Pictures: LYNRED Mobility Dataset V2 (2026). Private film, not for sharing.', 500, 30, DIM, False), ('Program written with the help of Claude, an AI by Anthropic.', 548, 30, DIM, False), ('The markings are drawn from the real finds, nothing is staged.', 596, 30, DIM, False)]))}
def frames(k):
    if k in CARDS:
        s, a = CARDS[k]; im = card(**a); n = int(s * FPS)
        for i in range(n): f = min(1, i / 12, (n - 1 - i) / 12); yield (lambda f=f: (im * f + np.array(BG) * (1 - f)).astype(np.uint8))
    else:
        L_ = list(ride(k - 2)); n = len(L_)
        for i, g in enumerate(L_):
            f = min(1, i / 10, (n - 1 - i) / 10); yield (lambda g=g, f=f: g() if f >= 1 else (g() * f + np.array(BG) * (1 - f)).astype(np.uint8))
if WHAT == 'still': L_ = list(frames(int(sys.argv[5]))); print(len(L_), 'pictures in this scene'); cv2.imwrite(sys.argv[7], L_[min(int(sys.argv[6]), len(L_) - 1)]())
elif WHAT == 'scene':
    import concurrent.futures as cf; cv2.setNumThreads(1); k = int(sys.argv[5]); f = f'{OUT}/s{k}.mp4'; p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', f[:-4] + '.part.mp4'], stdin=subprocess.PIPE); c = 0
    for g in frames(k): p.stdin.write(g().tobytes()); c += 1
    p.stdin.close(); assert p.wait() == 0; os.replace(f[:-4] + '.part.mp4', f); print(k, c, 'pictures', round(c / FPS, 1), 's')
elif WHAT == 'join': open(OUT + '/l.txt', 'w').write(''.join(f"file 's{k}.mp4'\n" for k in range(7))); subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', OUT + '/l.txt', '-c', 'copy', '-movflags', '+faststart', OUT + '/Night_Rides.mp4'], check=True); print('joined')
