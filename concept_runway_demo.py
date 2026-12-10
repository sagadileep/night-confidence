"""
Night Confidence - concept visualisation of the runway lights on a recorded drive.

This is the "how it would look in the car" version. In a real car the road shape far ahead
would come from navigation map + GPS, and the speed from the speedometer. A stock video has
neither, so this script works offline on the whole video and reconstructs both from the
images themselves:

  1. LANE     - YOLOP (hustvl/YOLOP, MIT) finds lane lines and the road area. The car's own
                lane is the space between the nearest line on the left (centre line) and the
                nearest line on the right (road edge line).
  2. SMOOTH   - each lane edge is fitted as a curve in every frame and smoothed over the
                frames before AND after (possible only offline; in the car the map does this).
  3. GEOMETRY - flat-road perspective: image row y <-> ground distance Z = K / (y - y_horizon).
                The horizon is where the two lane edges meet. K = focal length x camera height
                (assumed: 65 deg horizontal field of view, camera 1.3 m above the road).
  4. SPEED    - estimated from how often the dashes of the centre line pass the car
                (dashes per second x dash period, default 13 m = 3 m dash + 10 m gap, the usual
                rural centre line in France), smoothed over 8 s. A rough estimate, not a
                measurement; in a car the speedometer gives it.
  5. LIGHTS   - lights fixed to the ground every few metres along both lane edges, so they
                flow towards the car and pass it, like runway lights. Bright where the camera
                sees the edge; softer and dimmer further ahead (the part a map would supply).
                Reach grows with speed: stopping distance + 2 seconds of travel.

usage: python concept_runway_demo.py input.mp4 output.mp4 [--model yolov8s.pt] [--width 960]
"""
import argparse, math
import cv2
import numpy as np
from night_confidence_demo import lift, draw_frame, hud, tag, HAZARDS, AMBER, PAPER

EDGE_GLOW = (232, 184, 127); EDGE_CORE = (255, 246, 238)     # cool blue-white, as in the film
HFOV_DEG, CAM_H = 65.0, 1.3
SPACING = 6.0                                                  # metres between lights


class Lanes:
    def __init__(self, onnx):
        import onnxruntime as ort
        ort.set_default_logger_severity(4)
        self.s = ort.InferenceSession(onnx, providers=['CPUExecutionProvider'])

    def masks(self, bgr):
        h, w = bgr.shape[:2]; r = min(640 / h, 640 / w)
        nw, nh = int(round(w * r)), int(round(h * r)); dw, dh = (640 - nw) // 2, (640 - nh) // 2
        c = np.full((640, 640, 3), 114, np.float32)
        c[dh:dh + nh, dw:dw + nw] = cv2.resize(bgr[:, :, ::-1], (nw, nh), interpolation=cv2.INTER_AREA)
        x = ((c / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(2, 0, 1)[None].astype(np.float32)
        _, da, ll = self.s.run(None, {'images': x})
        da = np.argmax(da[0, :, dh:dh + nh, dw:dw + nw], 0).astype(np.uint8)
        ll = np.argmax(ll[0, :, dh:dh + nh, dw:dw + nw], 0).astype(np.uint8)
        return da, ll, w / nw

    def edges(self, bgr):
        """Fits (x = a y^2 + b y + c, y_min, y_max) in frame pixels for the own-lane left and right edge."""
        da, ll, sc = self.masks(bgr)
        h, w = ll.shape
        joined = cv2.morphologyEx(ll, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 31)))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
        y_ref = int(h * 0.80); xc = w * 0.5
        cands = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 60:
                continue
            ys, xs = np.nonzero(lab == i)
            if ys.max() - ys.min() < h * 0.08:
                continue
            deg = 2 if ys.max() - ys.min() > h * 0.25 else 1
            p = np.polyfit(ys, xs, deg)
            if deg == 1: p = np.concatenate([[0.0], p])
            cands.append((np.polyval(p, y_ref), p, ys.min(), ys.max()))
        left = [c for c in cands if c[0] < xc]; right = [c for c in cands if c[0] >= xc]
        out = []
        for side, pick in ((left, max), (right, min)):
            if not side:
                out.append(None); continue
            x_ref, p, y0, y1 = pick(side, key=lambda c: c[0])
            out.append(np.array([p[0] / sc, p[1], p[2] * sc, y0 * sc, y1 * sc]))
        return out


def smooth_series(series, half=6):
    """Centered moving average over frames, skipping frames without a fit; None where nothing near."""
    out = []
    for i in range(len(series)):
        win = [s for s in series[max(0, i - half):i + half + 1] if s is not None]
        out.append(np.mean(win, 0) if len(win) >= 3 else None)
    return out


def stopping_distance(kmh):
    v = kmh / 10.0
    return 3 * v + v * v / 2          # German driving-school rule of thumb, emergency braking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input'); ap.add_argument('output')
    ap.add_argument('--model', default='yolov8s.pt')
    ap.add_argument('--road-model', default='weights/yolop-640-640.onnx')
    ap.add_argument('--width', type=int, default=960, help='width of each half of the side-by-side')
    ap.add_argument('--conf', type=float, default=0.45, help='0.45: same false-alarm level as the original model (eval/THERMAL.md)')
    ap.add_argument('--max-frames', type=int, default=0, help='only the first N frames (quick test)')
    ap.add_argument('--dash-period', type=float, default=13.0, help='metres from one centre-line dash to the next')
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.input); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W0, H0 = int(cap.get(3)), int(cap.get(4))
    W = a.width // 2 * 2; H = int(H0 * W / W0) // 2 * 2
    f_px = (W / 2) / math.tan(math.radians(HFOV_DEG / 2)); K = f_px * CAM_H
    lanes = Lanes(a.road_model)

    # ---- pass 1: lane edges and road motion for every frame ----
    L, R, dash = [], [], []
    n = 0; l = r = None
    y_dash = int(H * 0.78)
    while True:
        ok, fr = cap.read()
        if not ok or (a.max_frames and n >= a.max_frames): break
        fr = cv2.resize(fr, (W, H))
        if n % 2 == 0:
            l, r = lanes.edges(fr)
        L.append(l); R.append(r)
        # brightness on the centre line at one row: high while a dash passes
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(float)
        xl = None if l is None or not (l[3] < y_dash < l[4] + 10) else float(np.polyval(l[:3], y_dash))
        dash.append(np.nan if xl is None or not 6 < xl < W - 6 else
                    g[y_dash - 2:y_dash + 3, int(xl) - 6:int(xl) + 7].max() - np.median(g[y_dash]))
        n += 1
        if n % 100 == 0: print('pass 1', n, flush=True)
    N = n
    L = smooth_series(L); R = smooth_series(R)

    # horizon per frame: where the two edges' tangent lines (at their top) meet
    hor = []
    for l, r in zip(L, R):
        yh = None
        if l is not None and r is not None:
            yt = max(l[3], r[3])
            sl = 2 * l[0] * yt + l[1]; sr = 2 * r[0] * yt + r[1]
            xl = np.polyval(l[:3], yt); xr = np.polyval(r[:3], yt)
            if abs(sl - sr) > 1e-3:
                yh = yt - (xr - xl) / (sr - sl)
                if not (0.15 * H < yh < yt): yh = None
        hor.append(yh)
    good = [h for h in hor if h is not None]
    h_med = float(np.median(good)) if good else 0.42 * H
    hor = [h_med if h is None else h for h in hor]
    hor = [float(np.mean(hor[max(0, i - 12):i + 13])) for i in range(N)]

    # speed: dashes passing per second x dash period, smoothed over 8 s, kept within 50-110 km/h
    dash = np.array(dash, float)
    on = (dash > np.nanpercentile(dash, 60)).astype(int); on[np.isnan(dash)] = 0
    arrivals = np.zeros(N); arrivals[np.flatnonzero(np.diff(on) == 1) + 1] = 1
    win = int(8 * fps)
    rate = np.array([arrivals[max(0, i - win // 2):i + win // 2].sum() / (min(N, i + win // 2) - max(0, i - win // 2)) * fps
                     for i in range(N)])
    speed = list(np.clip(rate * a.dash_period * 3.6, 50, 110))
    print(f'speed estimate: mean {np.mean(speed):.0f} km/h, range {min(speed):.0f}-{max(speed):.0f}', flush=True)

    # ---- pass 2: render ----
    from ultralytics import YOLO
    model = YOLO(a.model)
    cap = cv2.VideoCapture(a.input)
    wr = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (2 * W, H))
    phase = 0.0; alert = 0.0; vis = 0.0
    for i in range(N):
        ok, fr = cap.read(); fr = cv2.resize(fr, (W, H))
        view = lift(fr)
        v = speed[i] / 3.6
        phase = (phase - v / fps) % SPACING          # lights are fixed to the road: they come closer
        l, r, yh = L[i], R[i], hor[i]
        vis = min(1.0, vis + 0.08) if (l is not None and r is not None) else max(0.0, vis - 0.08)
        if vis > 0.01 and l is not None and r is not None:
            reach = stopping_distance(speed[i]) + 2.0 * v
            glow, core = np.zeros_like(view), np.zeros_like(view)
            y_seen = max(l[3], r[3])
            z_seen = K / max(1.0, y_seen - yh)
            # tangent lines at the top of the seen edges, to continue the lane towards the horizon
            tl = (np.polyval(l[:3], y_seen), 2 * l[0] * y_seen + l[1])
            tr = (np.polyval(r[:3], y_seen), 2 * r[0] * y_seen + r[1])
            z = phase + 3.0
            while z < reach:
                y = yh + K / z
                if y < H * 0.99:
                    seen = y >= y_seen
                    if seen:
                        xs = [np.polyval(l[:3], y), np.polyval(r[:3], y)]
                    else:
                        xs = [tl[0] + tl[1] * (y - y_seen), tr[0] + tr[1] * (y - y_seen)]
                    # brightness: full where seen, then softer and fading out towards the reach
                    if seen:
                        b = 1.0
                    else:
                        b = 0.55 * max(0.0, 1 - (z - z_seen) / max(1.0, reach - z_seen)) + 0.12
                    b *= vis * min(1.0, (y - yh) / 4.0)
                    size = float(np.clip(f_px * 0.05 / z, 1.0, 6.0 * H / 1080))   # a lamp about 10 cm across
                    for x in xs:
                        if 0 <= x < W:
                            c = (int(x), int(y))
                            cv2.circle(glow, c, max(2, int(size * 3.0)), [q * b for q in EDGE_GLOW], -1, cv2.LINE_AA)
                            cv2.circle(core, c, max(1, int(round(size))), [q * b for q in EDGE_CORE], -1, cv2.LINE_AA)
                z += SPACING
            glow = cv2.GaussianBlur(glow, (0, 0), max(1.5, 2.5 * H / 1080))
            cv2.add(view, np.clip(glow * 1.25, 0, 255).astype(np.uint8), dst=view)
            cv2.add(view, core, dst=view)
        # hazards from the camera model, on the original frame
        res = model.predict(fr, conf=a.conf, imgsz=960, verbose=False, classes=list(HAZARDS))[0]
        big = 0.0; cnt = 0
        for b_ in res.boxes:
            box = b_.xyxy[0].tolist(); draw_frame(view, box); cnt += 1
            big = max(big, (box[3] - box[1]) / H)
        alert = 0.8 * alert + 0.2 * (1.0 if big > 0.35 else 0.0)
        hud(view, cnt, alert)
        s = H / 1080
        cv2.putText(view, f'~{speed[i]:.0f} km/h (est.)   lights to {stopping_distance(speed[i]) + 2 * v:.0f} m',
                    (int(64 * s), int(140 * s)), cv2.FONT_HERSHEY_DUPLEX, 0.6 * s, PAPER, 1, cv2.LINE_AA)
        left = fr.copy()
        tag(left, 'WITHOUT', (200, 200, 200)); tag(view, 'WITH NIGHT CONFIDENCE', AMBER)
        wr.write(np.hstack([left, view]))
        if i % 100 == 0: print('pass 2', i, flush=True)
    wr.release()
    print('done', N, 'frames')


if __name__ == '__main__':
    main()
