"""Where does the driver look? A normal webcam, three small models by Google (MediaPipe, Apache 2.0) and a short setup in which he looks at dots.
The camera picture lives only in memory: this file never writes a picture and sends nothing. Saved is only how exact the setup was."""
import os, time, threading, numpy as np, cv2
now = time.perf_counter
DOTS = [(.5, .5), (.08, .1), (.92, .1), (.92, .9), (.08, .9), (.5, .1), (.92, .5), (.5, .9), (.08, .5), (.3, .3), (.7, .3), (.7, .65), (.3, .65)]
CHECK = [(.38, .42), (.62, .4), (.5, .28), (.22, .5), (.78, .48)]
TOO_BAD = 200                                             # middle error in pixels of the 1600 wide screen. Worse than this and the mouse stays


class Face:
    """one camera picture -> nine numbers: where the irises stand in the eyes, how open the eyes are, how the head is turned and where it is"""
    def __init__(s, folder):
        import onnxruntime as rt; o = rt.SessionOptions(); o.intra_op_num_threads = 2; o.log_severity_level = 3
        s.f, s.m, s.i = [(lambda q: lambda x: q.run(None, {q.get_inputs()[0].name: x}))(rt.InferenceSession(os.path.join(folder, n + '.onnx'), o, providers=['CPUExecutionProvider'])) for n in ('face_detection_short_range', 'face_landmark', 'iris_landmark')]
        s.an = np.float32([((x + .5) / n, (y + .5) / n) for n, c in ((16, 2), (8, 6)) for y in range(n) for x in range(n) for _ in range(c)]); s.roi = None
    @staticmethod
    def cut(im, c, size, ang, n, flip=False):
        """a turned square out of the picture, and the way back"""
        k = size / n; a, b = np.cos(ang) * k, np.sin(ang) * k; M = np.float64([[a, -b, c[0] - (a - b) * n / 2], [b, a, c[1] - (b + a) * n / 2]])
        if flip: M = M @ np.float64([[-1, 0, n], [0, 1, 0], [0, 0, 1]])
        return cv2.warpAffine(im, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)[None] / 255, M
    def find(s, im):
        h, w = im.shape[:2]; S = max(h, w); x, _ = s.cut(im, (w / 2, h / 2), S, 0., 128); r, c = s.f(x * 2 - 1); i = int(c[0, :, 0].argmax())
        if c[0, i, 0] < .5: return None
        q = r[0, i] / 128; p = (np.vstack([q[:2], q[4:].reshape(-1, 2)]) + s.an[i] - .5) * S + (w / 2, h / 2); e = p[2] - p[1]; return p[0], max(q[2], q[3]) * S * 1.5, float(np.arctan2(e[1], e[0]))
    def __call__(s, im):
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); s.roi = s.roi or s.find(im)
        if s.roi is None: return None
        x, M = s.cut(im, *s.roi, 192); a, b = s.m(x); a, b = (a, b) if a.size > b.size else (b, a); P = a.reshape(468, 3)
        if float(b.ravel()[0]) < 0: s.roi = None; return None
        q = P[:, :2] @ M[:, :2].T + M[:, 2]; k = s.roi[1] / 192; z = P[:, 2] * k; e = q[263] - q[33]; ang = float(np.arctan2(e[1], e[0])); lo, hi = q.min(0), q.max(0); old = s.roi; s.roi = ((lo + hi) / 2, float((hi - lo).max()) * 1.5, ang)
        if not .1 * min(im.shape[:2]) < s.roi[1] < 3 * max(im.shape[:2]): s.roi = None; return None
        E = []; s.iris = []
        for o_, i_, up, dn, fl in ((33, 133, 159, 145, True), (263, 362, 386, 374, False)):   # the eye model knows left eyes, so the right one is mirrored
            c = (q[o_] + q[i_]) / 2; L = float(np.linalg.norm(q[o_] - q[i_])); x, M = s.cut(im, c, L * 2.3, ang, 64, fl); r = s.i(x); r = r[0] if r[0].size < r[1].size else r[1]; p = r.reshape(5, 3)[0, :2] @ M[:, :2].T + M[:, 2]; s.iris.append((p, L))
            u = np.float64([np.cos(ang), np.sin(ang)]); v = np.float64([-u[1], u[0]]); E.append(((p - c) @ u / L, (p - c) @ v / L, (q[dn] - q[up]) @ v / L))
        E = np.mean(E, 0); W = float(np.linalg.norm(e)); H = float(np.linalg.norm(q[152] - q[10])); h, w = im.shape[:2]; m = (q[33] + q[263]) / 2
        return np.float64([E[0], E[1], E[2], (z[263] - z[33]) / W, (z[152] - z[10]) / H, ang, m[0] / w, m[1] / w, W / w])


class Fit:
    """nine numbers -> place on the screen, learned from the dots of this one driver, for this one sitting"""
    def __init__(s, X, Y): X = np.float64(X); s.a, s.b = X.mean(0), X.std(0) + np.float64([.01, .01, .02, .03, .03, .02, .01, .01, .005]); A = s.up(X); s.y = np.float64(Y).mean(0); s.c = np.linalg.solve(A.T @ A + np.diag([1e-6] + [.02 * len(X)] * 9 + [.1 * len(X)] * 5), A.T @ np.float64(Y))
    def up(s, X): Z = np.clip((np.atleast_2d(X) - s.a) / s.b, -4, 4); return np.hstack([np.ones((len(Z), 1)), Z, Z[:, :2] ** 2, Z[:, :1] * Z[:, 1:2], Z[:, :1] * Z[:, 3:4], Z[:, 1:2] * Z[:, 4:5]])
    def __call__(s, x): return s.up(x) @ s.c


class Look:
    """the camera in its own thread. xy: where he looks on the screen, None if his eyes cannot be seen"""
    def __init__(s, folder, cam=None): s.face = Face(folder); s.cam = cam; s.fit = None; s.err = None; s.x = None; s.t = -9.; s.n = 0; s.ms = 0.; s.p = None; s.open_ = []; s.stop = False; s.th = None
    def open(s):
        if s.cam is None:
            for i in range(3):
                c = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY); ok = c.isOpened()
                if ok: c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); c.set(cv2.CAP_PROP_BUFFERSIZE, 1); ok = any(c.read()[0] for _ in range(10))
                if ok: s.cam = c; break
                c.release()
        if s.cam is None: return False
        s.th = threading.Thread(target=s.run, daemon=True); s.th.start(); return True
    def run(s):
        while not s.stop:
            try: ok, im = s.cam.read()
            except Exception: ok = False
            if not ok: time.sleep(.05); continue
            t = now()
            try: x = s.face(im)
            except Exception: x = None; s.face.roi = None
            s.ms = .9 * s.ms + .1 * (now() - t) * 1000; s.light = float(im[::16, ::16].mean())
            if x is None: continue
            s.open_ = (s.open_ + [x[2]])[-150:]
            if x[2] < .55 * np.median(s.open_): continue                                       # a blink says nothing about where he looks
            if s.fit is not None:
                p = s.fit(x)[0]; s.p = p if s.p is None or t - s.t > .5 else s.p + (.75 if np.linalg.norm(p - s.p) > 80 else .3) * (p - s.p)   # quick for a jump, calm while resting
            s.x, s.t, s.n = x, t, s.n + 1
    def close(s):
        s.stop = True; s.th and s.th.join(1); s.cam and s.cam.release()
    @property
    def xy(s): return None if s.p is None or now() - s.t > .4 else [float(np.clip(s.p[0], 0, 1599)), float(np.clip(s.p[1], 0, 899))]


def setup(look, show, key, text, hold=1.7):
    """13 dots to learn, 5 other dots to check. show(picture), key() -> code, text(picture, x, y, words, size, ...). Returns True if exact enough"""
    def page(*L):
        im = np.full((900, 1600, 3), (24, 18, 16), np.uint8); [text(im, 800, 380 + 44 * i, t, 30 if i == 0 else 20, (238, 243, 245) if i == 0 else (165, 165, 165), 600 if i == 0 else 400, 'c') for i, t in enumerate(L)]; return im
    while True:
        seen = now() - look.t < .5; dark = getattr(look, 'light', 99) < 35; show(page('I can see your eyes.' if seen else 'I cannot see your eyes yet.', 'Sit as you will sit later, face to the camera, camera near the screen.' if not dark else 'It is too dark for the camera. Switch on a light in front of you.', 'Look at each dot until it moves on. It takes about half a minute. You may move your head a little.', 'SPACE  start          M  use the mouse instead')); k = key()
        if k in (ord('m'), 27): return False
        if k == 32 and seen: break
    def dots(P):
        X, Y, N = [], [], []
        for j, (a, b) in enumerate(P):
            x, y = a * 1599, b * 899; t = now(); n = look.n; got = 0
            while now() - t < hold or (got < 8 and now() - t < 5):
                f = min((now() - t) / hold, 1); im = np.full((900, 1600, 3), (24, 18, 16), np.uint8); cv2.circle(im, (int(x), int(y)), int(26 - 18 * f), (60, 170, 255), 2, 16); cv2.circle(im, (int(x), int(y)), 5, (238, 243, 245), -1, 16); show(im)
                if key() == 27: return None
                if now() - t > .7 and look.n != n: n = look.n; X.append(look.x); Y.append((x, y)); N.append(j); got += 1
        return np.float64(X), np.float64(Y), np.int32(N)
    look.fit = None; look.p = None; A = dots(DOTS)
    if A is None or len(set(A[2])) < 11: show(page('That did not work. The mouse stays.', 'Your eyes were not visible long enough.')); time.sleep(2.5); return False
    f = Fit(A[0], A[1]); e = np.linalg.norm(f(A[0]) - A[1], axis=1); g = e < max(3 * np.median(e), 60); f = Fit(A[0][g], A[1][g]); C = dots(CHECK)
    if C is None or not len(C[0]): return False
    look.err = float(np.median([np.linalg.norm(np.median(f(C[0][C[2] == j]), 0) - C[1][C[2] == j][0]) for j in set(C[2])])); ok = look.err <= TOO_BAD
    if ok: X, Y = np.vstack([A[0][g], C[0]]), np.vstack([A[1][g], C[1]]); f = Fit(X, Y); e = np.linalg.norm(f(X) - Y, axis=1); g = e < max(3 * np.median(e), 60); look.fit = Fit(X[g], Y[g])      # measured first, then learned from all 18 dots
    show(page(f'Ready. Usual error: {look.err:.0f} pixels of 1600.' if ok else f'Not exact enough: {look.err:.0f} pixels of 1600.', 'Very good.' if look.err < 60 else 'Good.' if look.err < 90 else 'More light from the front, the camera in the middle and a calm head make it better.', 'SPACE  go on' + ('' if ok else ' with the mouse') + '          R  once more')); k = 255
    while k not in (32, ord('r'), 27): k = key()
    return setup(look, show, key, text, hold) if k == ord('r') else ok
