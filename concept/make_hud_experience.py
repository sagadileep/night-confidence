"""Night Confidence: the in-car experience (concept visualisation).
Real dark-road footage (Pexels). A deer (camera-trap photo, CDLA-Permissive) is added at the roadside,
and the HUD is drawn on top. Usage: python make_hud.py en|te [--stills]"""
import math, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '/home/claude/night-confidence')
from night_confidence_demo import lift

LANG = sys.argv[1]; STILLS = '--stills' in sys.argv
W, H, FPS = 1920, 1080, 30
T0, DUR = 15.0, 9.0                       # straight stretch of the road clip
N = int(DUR * FPS)
OUT = f'/home/claude/hud/out_{LANG}'; os.makedirs(OUT, exist_ok=True)
AMBER = (64, 190, 255); AMBER_RGB = (255, 190, 64)
if LANG == 'te':
    F = lambda w, s: ImageFont.truetype(f'/home/claude/vid/fonts/NotoSansTelugu-{w}.ttf', s)
else:
    F = lambda w, s: ImageFont.truetype(f'/usr/share/fonts/opentype/inter/Inter-{w}.otf', s)

T = {
 'en': dict(title='Night Confidence', title2='How it would feel from the driver\'s seat',
            intro='A dark country road at 72 km/h. Watch the right side of the road.',
            without='Without', with_='With Night Confidence', same='Same moment, with Night Confidence',
            deer='Deer at the roadside', right='right', m='m', kmh='km/h', clear='Road clear', nc='NIGHT CONFIDENCE',
            end1='Concept visualisation', end2='The road footage is real (a dark country road at night).',
            end3='The deer and the HUD were added to show the idea.',
            end4='Detection itself was measured separately on real thermal night data.',
            end5='A student concept by Saga Dileep Sai. Not affiliated with any car maker.'),
 'te': dict(title='నైట్ కాన్ఫిడెన్స్', title2='డ్రైవర్ సీటు నుంచి ఇలా కనిపిస్తుంది',
            intro='చీకటి గ్రామీణ రోడ్డు, గంటకు 72 కి.మీ. రోడ్డు కుడి వైపు గమనించండి.',
            without='లేకుండా', with_='నైట్ కాన్ఫిడెన్స్‌తో', same='అదే క్షణం, నైట్ కాన్ఫిడెన్స్‌తో',
            deer='రోడ్డు పక్కన జింక', right='కుడి వైపు', m='మీ', kmh='కి.మీ/గం', clear='రోడ్డు ఖాళీగా ఉంది', nc='నైట్ కాన్ఫిడెన్స్',
            end1='ఇది ఆలోచనను చూపించే వీడియో', end2='రోడ్డు వీడియో నిజమైనది (రాత్రి చీకటి గ్రామీణ రోడ్డు).',
            end3='జింక, హెడ్-అప్ డిస్‌ప్లే ఆలోచనను చూపడానికి జోడించాం.',
            end4='గుర్తించే సామర్థ్యాన్ని నిజమైన రాత్రి వేడి కెమెరా డేటాపై వేరుగా కొలిచాం.',
            end5='సాగ దిలీప్ సాయి, విద్యార్థి ఆలోచన. ఏ కార్ల కంపెనీకీ సంబంధం లేదు.'),
}[LANG]


def text(img, items):
    im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(im)
    for xy, s, w, sz, col, anc in items:
        d.text(xy, s, font=F(w, sz), fill=col, anchor=anc)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


# ---------- road frames ----------
p = subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', str(T0), '-i', '/home/claude/hud/clipA.mp4', '-t', str(DUR),
                    '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, check=True)
road = np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W, 3)[:N]

# vanishing point from the yellow centre line, per frame, smoothed
HOR = 565.0
vx = []
for f in road:
    hsv = cv2.cvtColor(f[620:1060], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (15, 80, 80), (40, 255, 255))
    ys, xs = np.nonzero(m)
    if len(xs) > 200:
        a, b = np.polyfit(ys + 620, xs, 1); vx.append(a * HOR + b)
    else:
        vx.append(vx[-1] if vx else 990.0)
vx = np.convolve(np.pad(vx, 7, mode='edge'), np.ones(15) / 15, mode='valid')

# ---------- deer ----------
deer = cv2.imread('/home/claude/hud/deer.png', cv2.IMREAD_UNCHANGED)
FOC, CAMH, X_DEER, H_DEER = 1000.0, 1.7, 3.8, 1.05
V = 72 / 3.6; Z0 = 178.0
Zs = [Z0 - V * i / FPS for i in range(N)]


def put_deer(img, i, lit):
    Z = Zs[i]
    if Z < 6: return None
    yb = HOR + FOC * CAMH / Z; xc = vx[i] + FOC * X_DEER / Z
    hp = FOC * H_DEER / Z; wp = hp * deer.shape[1] / deer.shape[0]
    if hp < 2: return None
    x0, y0 = int(xc - wp / 2), int(yb - hp)
    d = cv2.resize(deer, (max(2, int(wp)), max(2, int(hp))), interpolation=cv2.INTER_AREA)
    x1, y1 = min(W, x0 + d.shape[1]), min(H, y0 + d.shape[0])
    if x0 >= W or y1 <= 0: return None
    d = d[:y1 - y0, :x1 - x0]
    # headlight lighting: near = lit, far = almost black
    L = 0.05 + 0.75 * np.clip((85 - Z) / 55, 0, 1) ** 1.4
    rgb = d[:, :, :3].astype(np.float32) * L * np.array([0.85, 0.95, 1.05])   # warm headlight tint (BGR)
    a = d[:, :, 3:4].astype(np.float32) / 255
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - a) + rgb * a).astype(np.uint8)
    return (x0, y0, x1, y1, Z)


# ---------- cockpit overlay (drawn once) ----------
cock = np.zeros((H, W, 3), np.uint8); alpha = np.zeros((H, W), np.uint8)
def poly(pts, col, a=255):
    cv2.fillPoly(cock, [np.array(pts, np.int32)], col, cv2.LINE_AA); cv2.fillPoly(alpha, [np.array(pts, np.int32)], a, cv2.LINE_AA)
dash = [(0, H)] + [(x, int(955 + 55 * ((x - W * 0.42) / W) ** 2 * 4)) for x in range(0, W + 1, 40)] + [(W, H)]
poly(dash, (18, 18, 20))
poly([(0, 0), (150, 0), (40, 980), (0, 1000)], (12, 12, 14))          # left A-pillar
poly([(W, 0), (W - 150, 0), (W - 40, 980), (W, 1000)], (12, 12, 14))  # right A-pillar
poly([(0, 0), (W, 0), (W, 34), (0, 34)], (10, 10, 12))                 # roof edge
poly([(860, 34), (1060, 34), (1050, 92), (870, 92)], (16, 16, 18))     # mirror
cv2.ellipse(cock, (640, 1240), (330, 260), 0, 200, 340, (30, 30, 33), 34, cv2.LINE_AA)   # steering wheel top
cv2.ellipse(alpha, (640, 1240), (330, 260), 0, 200, 340, 255, 34, cv2.LINE_AA)
alpha = cv2.GaussianBlur(alpha, (5, 5), 0).astype(np.float32)[:, :, None] / 255


def cockpit(img):
    return (img.astype(np.float32) * (1 - alpha) + cock.astype(np.float32) * alpha).astype(np.uint8)


def rr(img, x0, y0, x1, y1, col, t, r):
    for (cx, cy, a0) in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
        cv2.ellipse(img, (cx, cy), (r, r), a0, 0, 90, col, t, cv2.LINE_AA)
    for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
        cv2.line(img, a, b, col, t, cv2.LINE_AA)


def hazard_frame(img, box, k):
    x0, y0, x1, y1 = box[:4]
    pad = max(8, int((x1 - x0) * 0.18))
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad // 2
    r = max(6, min(18, (x1 - x0) // 5))
    glow = np.zeros_like(img); rr(glow, x0, y0, x1, y1, AMBER, 10, r)
    glow = cv2.GaussianBlur(glow, (0, 0), 7)
    cv2.add(img, (glow * 0.8 * k).astype(np.uint8), dst=img)
    layer = img.copy(); rr(layer, x0, y0, x1, y1, AMBER, 3, r)
    cv2.addWeighted(layer, k, img, 1 - k, 0, dst=img)


def hud_layer(img, i, box, k):
    """virtual HUD image ahead of the driver: speed, status, hazard chip"""
    hx, hy = 640, 860
    items = [((hx, hy), f'72', 'SemiBold', 64, (235, 242, 255), 'rs'),
             ((hx + 12, hy), T['kmh'], 'Regular', 28, (200, 210, 225), 'ls')]
    if box is not None and k > 0:
        Z = box[4]
        items += [((hx - 120, hy - 108), T['deer'], 'SemiBold', 34, AMBER_RGB, 'ls'),
                  ((hx - 120, hy - 66), f"{T['right']}, {Z:.0f} {T['m']}", 'Regular', 30, AMBER_RGB, 'ls')]
    else:
        items += [((hx - 120, hy - 66), T['clear'], 'Regular', 30, (200, 220, 235), 'ls')]
    lay = text(np.zeros_like(img), items)
    cv2.circle(lay, (hx - 140, hy - 76), 9, AMBER if (box is not None and k > 0) else (120, 200, 140), -1, cv2.LINE_AA)
    soft = cv2.GaussianBlur(lay, (0, 0), 6)
    cv2.add(img, (soft * 0.5).astype(np.uint8), dst=img); cv2.add(img, (lay * 0.92).astype(np.uint8), dst=img)


def chip(img, s, col_rgb):
    return text(img, [((60, 80), s, 'SemiBold', 36, col_rgb, 'ls')])


DETECT_Z = 150.0
GAM = np.array([min(255, int(255 * (v / 255) ** 0.82)) for v in range(256)], np.uint8)


def frame(i, mode):
    img = road[i].copy()
    box = put_deer(img, i, True)
    if mode == 'with':
        img = lift(img, 1.0)
        img = cv2.LUT(img, GAM)
        k = 0.0
        if box is not None and box[4] <= DETECT_Z:
            k = min(1.0, (DETECT_Z - box[4]) / (V * 0.3))   # 0.3 s fade-in
            hazard_frame(img, box, k)
        hud_layer(img, i, box if k > 0 else None, k)
        img = cockpit(img)
        img = chip(img, T['with_'], AMBER_RGB)
    else:
        img = cockpit(img)
        img = chip(img, T['without'], (220, 220, 225))
    return img


def card(lines):
    img = np.zeros((H, W, 3), np.uint8); img[:] = (22, 16, 14)
    return text(img, lines)


if STILLS:
    for i in (30, 90, 150, 210):
        cv2.imwrite(f'{OUT}/st_w_{i}.jpg', frame(i, 'with')); cv2.imwrite(f'{OUT}/st_o_{i}.jpg', frame(i, 'without'))
    sys.exit()


class Enc:
    def __init__(self, name):
        self.path = f'{OUT}/{name}.mp4'
        self.p = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS),
                                   '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', self.path + '.tmp.mp4'],
                                  stdin=subprocess.PIPE)
    def put(self, img): self.p.stdin.write(img.tobytes())
    def close(self): self.p.stdin.close(); self.p.wait(); os.replace(self.path + '.tmp.mp4', self.path)


def fades(gen, n, e, f=12):
    for i in range(n):
        img = gen(i); a = min(1, i / f, (n - 1 - i) / f)
        e.put((img * a).astype(np.uint8) if a < 1 else img)


c0 = card([((W // 2, 450), T['title'], 'Bold', 84, (255, 255, 255), 'mm'),
           ((W // 2, 545), T['title2'], 'Medium', 44, AMBER_RGB, 'mm'),
           ((W // 2, 650), T['intro'], 'Regular', 34, (175, 182, 194), 'mm')])
e = Enc('h0'); fades(lambda i: c0, int(4.5 * FPS), e); e.close()
e = Enc('h1'); fades(lambda i: frame(i, 'without'), N, e, 8); e.close()
c2 = card([((W // 2, 540), T['same'], 'SemiBold', 52, AMBER_RGB, 'mm')])
e = Enc('h2'); fades(lambda i: c2, int(2 * FPS), e); e.close()
e = Enc('h3'); fades(lambda i: frame(i, 'with'), N, e, 8); e.close()
c4 = card([((W // 2, 330), T['end1'], 'Bold', 60, (255, 255, 255), 'mm'),
           ((W // 2, 470), T['end2'], 'Regular', 36, (225, 228, 235), 'mm'),
           ((W // 2, 540), T['end3'], 'Regular', 36, (225, 228, 235), 'mm'),
           ((W // 2, 610), T['end4'], 'Regular', 36, AMBER_RGB, 'mm'),
           ((W // 2, 900), T['end5'], 'Regular', 28, (165, 172, 184), 'mm')])
e = Enc('h4'); fades(lambda i: c4, int(7 * FPS), e); e.close()
open(f'{OUT}/list.txt', 'w').write(''.join(f"file 'h{k}.mp4'\n" for k in range(5)))
name = 'Night_Confidence_experience' + ('_Telugu' if LANG == 'te' else '') + '.mp4'
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', f'{OUT}/list.txt', '-c', 'copy', f'{OUT}/{name}'], check=True)
print('done', name)
