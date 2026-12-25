"""One night moment of "Seeing Through Fog": labels, radar, thermal picture, and the way from the normal camera's picture to the thermal picture. Rules: RULES.md"""
import os, json, zipfile, collections, numpy as np, cv2, urllib.request as U
PH = 1.72; GROUND = -.35; TH, TW = 480, 640; W, H = 1920, 1024; FC, CX, CY = 2355.722801, 988.138054, 508.051838
def rot(x, y, z, w): n = np.sqrt(x * x + y * y + z * z + w * w); x, y, z, w = x / n, y / n, z / n, w / n; return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
RC, TC = rot(-.498, .4986, -.5013, .5021).copy(), np.array([2.117, .087, .891]); RT, TT = rot(.5, -.5, .5, -.5), np.array([1.613, .243, 1.25]); TR_ = np.array([3.95, 0., .28])
LISTS = {'learn': 'train_clear_night', 'clear': ('val_clear_night', 'test_clear_night'), 'light fog': 'light_fog_night', 'dense fog': 'dense_fog_night', 'snow': 'snow_night'}
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
SIDE = 1.2                                              # degrees: allowed error to the side, because the two cameras do not take their pictures at the same moment
def near(a, b, t):                                       # overlap after moving a to the side by at most t pixels
    d = float(np.clip((b[0] + b[2] - a[0] - a[2]) / 2, -t, t)); return iou([a[0] + d, a[1], a[2] + d, a[3]], b)
def inside(a, b): return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / ((a[2] - a[0]) * (a[3] - a[1]) + 1e-9)


class Geometry:
    """f, u0, v0, roll of the thermal camera, measured by geometry.py on the learning part"""
    def __init__(s, f, u0, v0, roll=0., k=0., turn=0.): s.f, s.u0, s.v0, s.roll, s.k, s.turn = f, u0, v0, roll, k, turn; s.c, s.s = np.cos(roll), np.sin(roll); s.side = f * np.radians(SIDE); s.mid = u0
    def moment(s, vs): s.u0 = s.mid + float(np.clip(s.turn * vs, -70, 70)); return s      # the car turns between the two pictures: speed x steering of this moment
    def cam_body(s, u, v, z): return RC @ np.array([(u - CX) / FC * z, (v - CY) / FC * z, z]) + TC
    def body_cam(s, X): q = RC.T @ (X - TC); return q[0] / q[2] * FC + CX, q[1] / q[2] * FC + CY, q[2]
    def body_th(s, X):
        q = RT.T @ (X - TT); x, y = q[0] / q[2], q[1] / q[2]; r = 1 + s.k * (x * x + y * y); x, y = x * r, y * r; return s.f * (s.c * x - s.s * y) + s.u0, s.f * (s.s * x + s.c * y) + s.v0, q[2]
    def th_body(s, u, v, z):
        a, b = (u - s.u0) / s.f, (v - s.v0) / s.f; x, y = s.c * a + s.s * b, -s.s * a + s.c * b; X, Y = x, y
        for _ in range(4): r = 1 + s.k * (X * X + Y * Y); X, Y = x / r, y / r
        return RT @ np.array([X * z, Y * z, z]) + TT
    def box(s, b, z):                                    # box in the normal camera's picture, depth z -> thermal picture
        u, v, t = s.body_th(s.cam_body((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, z)); k = s.f / t * z / FC; w, h = (b[2] - b[0]) * k / 2, (b[3] - b[1]) * k / 2; return [u - w, v - h, u + w, v + h]
    def cam2th(s, b): return s.box(b, FC * PH / max(b[3] - b[1], 1))
    def tall(s, b):
        a, c = s.th_body((b[0] + b[2]) / 2, b[3], 1.), s.th_body((b[0] + b[2]) / 2, b[3], 2.); d = c - a
        if d[2] > -.015: return None
        z = 1 + (GROUND - a[2]) / d[2]; return (b[3] - b[1]) * z / s.f, z


class Data:
    def __init__(s, root, found, lists):
        s.root = root; Z = lambda n: zipfile.ZipFile(os.path.join(root, 'small', n)); s.L, s.R, s.V = Z('cam_left_labels_TMP.zip'), Z('radar_targets.zip'), Z('filtered_relevant_can_data.zip'); s.has = set(s.V.namelist()); s.when = {}
        for w, n in LISTS.items():
            for q in ([n] if isinstance(n, str) else n):
                for l in open(os.path.join(lists, q + '.txt')).read().split(): s.when.setdefault(l.replace(',', '_'), w)
        T = {f.split('.')[0]: f for f in os.listdir(os.path.join(root, 'fir_axis'))}; lr = {k[:19] for k, w in s.when.items() if w == 'learn'}; s.T = T
        s.keys = sorted(k for k, w in s.when.items() if k in T and (w == 'learn' or k[:19] not in lr))
        s.D = {n: dict(json.loads(l) for l in open(os.path.join(found, n + '.jsonl')) if l.endswith('\n')) for n in ('old', 'rain', 'cam', 'new') if os.path.exists(os.path.join(found, n + '.jsonl'))}
    def thermal(s, k): return cv2.imread(os.path.join(s.root, 'fir_axis', s.T[k]), 0)
    def vs(s, k):                                        # speed x steering wheel, 0 if not recorded
        n = [f'filtered_relevant_can_data/can_body_{d}/{k}.json' for d in ('basic', 'chassis')]
        if any(x not in s.has for x in n): return 0.
        a, b = json.loads(s.V.read(n[0])).get('VehSpd_Disp'), json.loads(s.V.read(n[1])).get('StWhl_Angl'); return float(a * b) if a is not None and b is not None and np.isfinite(a * b) else 0.
    def labels(s, k):
        """people: box in the normal camera's picture, depth, distance; and places that count neither way"""
        P, N = [], []
        for l in s.L.read(f'cam_left_labels_TMP/{k}.txt').decode().splitlines():
            q = l.split(); b = [float(v) for v in q[4:8]]; x, z = float(q[11]), float(q[13])
            if q[0] == 'Pedestrian':
                if z < 1: z = FC * PH / max(b[3] - b[1], 1); x = ((b[0] + b[2]) / 2 - CX) / FC * z
                P.append((b, z, float(np.hypot(x, z)), int(q[2])))
            elif q[0] in ('DontCare', 'RidableVehicle') or q[0].endswith('_is_group'): N.append((b, z if z > 1 else 25.))
        return P, N
    def vehicles(s, k):
        O = []
        for l in s.L.read(f'cam_left_labels_TMP/{k}.txt').decode().splitlines():
            q = l.split()
            if q[0] in ('PassengerCar', 'LargeVehicle', 'Vehicle'): z = float(q[13]); O.append(([float(v) for v in q[4:8]], z if z > 1 else 30.))
        return O
    def radar(s, k):
        t = json.loads(s.R.read(f'radar_targets/{k}.json'))['targets']; return np.array([[TR_[0] + q['x_sc'], q['y_sc'], q.get('rVelOverGroundOdo_sc', 0) or 0, q.get('rcsLog', np.nan) if q.get('rcsLog') is not None else np.nan] for q in t], float).reshape(-1, 4)
