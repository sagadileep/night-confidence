"""Runway lights: soft guide lights along the road edges, like an airport runway at night.

1. ROAD    - YOLOP (hustvl/YOLOP, MIT licence, trained on BDD100K incl. night) finds the
             drivable area. We keep the patch of road straight ahead of the car.
2. EDGES   - for each image row, the left and right end of that patch; a smooth curve is
             fitted to each edge and smoothed over time, so lights do not jitter.
3. LIGHTS  - lights along both edges, closer together further away (each gap 0.82 x the
             previous one, like equally spaced lamps seen in perspective), plus a faint centre row. A slow wave of brightness runs
             forward along them to show the road ahead, without pretending to know the speed.
             If the road is not found clearly, the lights fade out instead of guessing.

Colours follow the concept film: cool blue-white edge lights, warm white centre lights.
Amber stays reserved for hazards.

Weights: weights/yolop-640-640.onnx from https://github.com/hustvl/YOLOP (folder weights/).
"""
import cv2
import numpy as np

EDGE_GLOW = (232, 184, 127)    # BGR of #7fb8e8
EDGE_CORE = (255, 246, 238)    # #eef6ff
CENTRE_GLOW = (214, 241, 255)  # #fff1d6
CENTRE_CORE = (232, 247, 255)  # #fff7e8


class RunwayLights:
    def __init__(self, onnx_path, every=2, smooth=0.25, step_m=3.0, centre=True):
        import onnxruntime as ort
        ort.set_default_logger_severity(4)
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.every, self.smooth, self.step, self.centre = every, smooth, step_m, centre
        self.n = 0
        self.state = None      # smoothed (left poly or None, right poly or None, y_top, y_bottom)
        self.alpha = 0.0       # visibility 0..1

    # ---- 1. road area -------------------------------------------------------------
    def road_mask(self, bgr):
        h, w = bgr.shape[:2]
        r = min(640 / h, 640 / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (640 - nw) // 2, (640 - nh) // 2
        c = np.full((640, 640, 3), 114, np.float32)
        c[dh:dh + nh, dw:dw + nw] = cv2.resize(bgr[:, :, ::-1], (nw, nh), interpolation=cv2.INTER_AREA)
        x = (c / 255.0 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        da = self.sess.run(['drive_area_seg'], {'images': x})[0]
        m = np.argmax(da[0, :, dh:dh + nh, dw:dw + nw], 0).astype(np.uint8)
        return m, w / nw   # mask in model resolution, and the scale back to the frame

    # ---- 2. edges -------------------------------------------------------------------
    @staticmethod
    def _robust_fit(ys, xs, span):
        """x(y) after dropping outliers from a straight-line fit, as [c2, c1, c0, y_min, y_max]
        (quadratic over a long stretch of edge, straight over a short one); None if too few points."""
        if len(ys) < 12:
            return None
        a, b = np.polyfit(ys, xs, 1)
        keep = np.abs(xs - (a * ys + b)) < max(6.0, 2.5 * np.std(xs - (a * ys + b)))
        if keep.sum() < 10:
            return None
        y, x = ys[keep], xs[keep]
        if y.max() - y.min() > 0.4 * span:
            c = np.polyfit(y, x, 2)
        else:
            c = np.concatenate([[0.0], np.polyfit(y, x, 1)])
        return np.array([*c, y.min(), y.max()])

    def fit_edges(self, m, scale):
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        h, w = m.shape
        # the road patch straight ahead: the largest component in the lowest band of road
        # pixels in the middle of the image (the car's own bonnet often fills the very bottom)
        mid = m[:, int(w * 0.35):int(w * 0.65)]
        rows = np.flatnonzero(mid.any(1))
        if len(rows) == 0:
            return None
        y0 = rows.max()
        probe = lab[max(0, y0 - int(h * 0.12)):y0 + 1, int(w * 0.35):int(w * 0.65)]
        ids, counts = np.unique(probe[probe > 0], return_counts=True)
        if len(ids) == 0:
            return None
        road = (lab == ids[np.argmax(counts)])
        ys, xl, xr = [], [], []
        for y in range(h - 1, -1, -2):
            row = np.flatnonzero(road[y])
            if len(row) < max(6, w * 0.02):
                if ys and y < ys[-1] - 6:
                    break
                continue
            ys.append(y); xl.append(row[0]); xr.append(row[-1])
        if len(ys) < 20:
            return None
        ys, xl, xr = np.array(ys, float), np.array(xl, float), np.array(xr, float)
        y_top, y_bot = ys.min(), ys.max()
        # drop the lowest 8% of road rows (the bonnet line is not a road edge) and rows where
        # the patch touches the image side (the true edge is outside the view)
        body = ys < y_bot - 0.08 * (y_bot - y_top)
        span = y_bot - y_top
        pl = self._robust_fit(ys[body & (xl > 2)], xl[body & (xl > 2)], span)
        pr = self._robust_fit(ys[body & (xr < w - 3)], xr[body & (xr < w - 3)], span)
        if pl is None and pr is None:
            return None
        S = np.array([1 / scale, 1, scale, scale, scale])   # back to frame pixels
        return (None if pl is None else pl * S, None if pr is None else pr * S,
                y_top * scale, (y_bot - 0.08 * (y_bot - y_top)) * scale)

    # ---- 3. lights --------------------------------------------------------------------
    def update(self, frame):
        if self.n % self.every == 0:
            m, scale = self.road_mask(frame)
            fit = self.fit_edges(m, scale)
            if fit is None:
                self.alpha = max(0.0, self.alpha - 0.15)
            else:
                if self.state is None:
                    self.state = list(fit)
                else:
                    a = self.smooth
                    new = []
                    for old, f in zip(self.state, fit):
                        if f is None:
                            new.append(None)                 # side lost: hide it at once
                        elif old is None:
                            new.append(f)
                        else:
                            new.append((1 - a) * np.asarray(old) + a * np.asarray(f))
                    self.state = new
                self.alpha = min(1.0, self.alpha + 0.2)
        self.n += 1

    def draw(self, img, t):
        if self.state is None or self.alpha <= 0.01:
            return
        h, w = img.shape[:2]
        pl, pr, y_top, y_bot = self.state
        y_bot = min(float(y_bot), h - 1.0)
        span = y_bot - float(y_top)
        if span < 0.08 * h:
            return
        s = h / 1080
        glow, core = np.zeros_like(img), np.zeros_like(img)
        # perspective spacing without a camera model: each gap is 0.82 x the one before,
        # so the lights crowd together towards the horizon like equally spaced lamps do
        y, dy, k = y_bot, 0.11 * span, 0
        while y > y_top + 2 and dy > 1.5:
            depth = (y - y_top) / span                  # 1 near, 0 at the far end of the road
            size = max(1.4, 10.0 * s * (0.25 + 0.75 * depth))
            wave = 0.6 + 0.4 * max(0.0, np.cos(2 * np.pi * (t / 2.4 - k / 12.0))) ** 8
            fade = min(1.0, (y - y_top) / (0.05 * h + 1))
            a = self.alpha * wave * fade
            # only where that edge was actually seen (no guessing beyond it)
            xl = None if pl is None or not (pl[3] - 4 <= y <= pl[4] + 4) else np.polyval(pl[:3], y)
            xr = None if pr is None or not (pr[3] - 4 <= y <= pr[4] + 4) else np.polyval(pr[:3], y)
            pts = [(x, EDGE_GLOW, EDGE_CORE, 1.0) for x in (xl, xr) if x is not None]
            if self.centre and xl is not None and xr is not None and k % 2 == 1 and xr - xl > 40 * s:
                pts.append(((xl + xr) / 2, CENTRE_GLOW, CENTRE_CORE, 0.55))
            for x, gc, cc, rel in pts:
                if 0 <= x < w:
                    c = (int(x), int(y))
                    cv2.circle(glow, c, max(2, int(size * 2.4 * rel)), [v * a * rel for v in gc], -1, cv2.LINE_AA)
                    cv2.circle(core, c, max(1, int(round(size * 0.55 * rel))), [v * a for v in cc], -1, cv2.LINE_AA)
            y -= dy; dy *= 0.82; k += 1
        glow = cv2.GaussianBlur(glow, (0, 0), max(1.5, 3 * s))
        cv2.add(img, np.clip(glow * 1.2, 0, 255).astype(np.uint8), dst=img)
        cv2.add(img, core, dst=img)
