"""Night Confidence in CARLA: the same drive at night and by day, the day layer, and calm hazard frames.

Runs on Windows with the CARLA 0.9.15 package (CarlaUE4.exe running) and Python 3.10:
    py -3.10 -m pip install carla==0.9.15 numpy opencv-python
    py -3.10 nc_carla.py --test          # 3 test frames -> out/test_*.jpg (check the look first)
    py -3.10 nc_carla.py                 # full drive -> out/*.mp4 + out/results.json

How it works
* The car is moved along the road by the script (not by physics), so every output frame can be rendered twice
  from exactly the same position: once with night weather, once with day weather. The two images line up pixel-perfectly.
* Night view + day layer (DAY_ALPHA, default 0.45) on the static scene only: sky, people, bikes and cars always come
  from the night image (semantic segmentation decides which pixels are which).
* Hazard frames come from a real detector (YOLOv8, --detector yolo, the default) running on a simulated low-light
  camera (brighter exposure than the eye + sensor noise; CARLA has no thermal camera). --detector gt uses the
  simulator's ground truth instead (a perfect detector, the best case). Both are always measured.
* Measurement: for every person, the distance at which they first become visible to the eye in the plain night
  image (contrast against their surroundings), versus the distance at which the frame appears.
"""
import argparse, json, math, os, queue, time
import numpy as np, cv2
import carla

ap = argparse.ArgumentParser()
ap.add_argument('--host', default='127.0.0.1'); ap.add_argument('--port', type=int, default=2000)
ap.add_argument('--town', default='Town07')
ap.add_argument('--seconds', type=float, default=24.0)
ap.add_argument('--speed', type=float, default=70.0, help='km/h')
ap.add_argument('--width', type=int, default=1280); ap.add_argument('--height', type=int, default=720)
ap.add_argument('--fov', type=float, default=80.0)
ap.add_argument('--night-ev', type=float, default=12.5, help='night camera exposure (EV100): lower = brighter')
ap.add_argument('--day-ev', type=float, default=9.5, help='day camera exposure (EV100)')
ap.add_argument('--alpha', type=float, default=0.28, help='strength of the day layer')
ap.add_argument('--detect-range', type=float, default=150.0, help='metres: when a hazard frame appears')
ap.add_argument('--start', type=int, default=0, help='index of the spawn point to start from')
ap.add_argument('--settle', type=int, default=1, help='ticks after a weather change before capturing')
ap.add_argument('--test', action='store_true')
ap.add_argument('--eye-offset', type=float, default=0.0, help='metres to the right of the centre camera (VR: -0.032 left eye, +0.032 right eye)')
ap.add_argument('--no-runway', action='store_true', help='switch the runway lights off')
ap.add_argument('--no-nav', action='store_true', help='no destination set: runway lights stop before the next junction')
ap.add_argument('--no-brake', action='store_true', help='keep speed even when something crosses')
ap.add_argument('--detector', default='yolo', choices=['yolo', 'gt'], help='what draws the frames: a real detector or ground truth')
ap.add_argument('--sensor-ev', type=float, default=9.5, help='low-light sensor camera exposure (EV100), brighter than the eye')
ap.add_argument('--sensor-noise', type=float, default=6.0, help='sensor noise (grey levels, std)')
ap.add_argument('--yolo', default='yolov8s.pt'); ap.add_argument('--conf', type=float, default=0.40)
ap.add_argument('--tele-fov', type=float, default=30.0, help='second, narrow long-range camera for the detector (degrees; 0 = off)')
ap.add_argument('--confirm', type=int, default=3, help='a frame is shown once a detection was seen in this many of the last 5 frames')
ap.add_argument('--measure', action='store_true', help='measurement only: night tick only, no day layer, no videos, no braking; writes frames.csv.gz')
ap.add_argument('--out', default='out')
args = ap.parse_args()
if args.measure: args.no_brake = True; args.no_runway = True
os.makedirs(args.out, exist_ok=True)
FPS = 30
W, H = args.width, args.height
PERSON_TAGS = (12, 13)           # Pedestrian, Rider (CARLA 0.9.14+ semantic tags)
DYNAMIC_TAGS = (12, 13, 14, 15, 16, 18, 19)
SKY_TAG = 11
AMBER = (64, 190, 255)
HAZARD_TAGS = (12, 13, 14, 15, 16, 18, 19)   # people, riders, vehicles, bikes

client = carla.Client(args.host, args.port); client.set_timeout(120.0)
world = client.get_world()
if world.get_map().name.split('/')[-1] != args.town:
    print('loading', args.town); world = client.load_world(args.town); time.sleep(5)
bl = world.get_blueprint_library(); mp = world.get_map()

settings = world.get_settings(); orig_settings = world.get_settings()
settings.synchronous_mode = True; settings.fixed_delta_seconds = 1.0 / (30 if args.measure else 60)   # measure: one tick per frame
world.apply_settings(settings)

NIGHT = carla.WeatherParameters(cloudiness=15.0, precipitation=0.0, sun_altitude_angle=-90.0, sun_azimuth_angle=0.0,
                                fog_density=2.0, wetness=0.0)
DAY = carla.WeatherParameters(cloudiness=35.0, precipitation=0.0, sun_altitude_angle=40.0, sun_azimuth_angle=120.0,
                              fog_density=0.0, wetness=0.0)

actors = []
try:
    # ---------- route along the road ----------
    sps = mp.get_spawn_points()
    used_start = [args.start % len(sps)]
    start = mp.get_waypoint(sps[args.start % len(sps)].location, project_to_road=True, lane_type=carla.LaneType.Driving)
    step = args.speed / 3.6 / FPS
    n_frames = 3 if args.test else int(args.seconds * FPS)
    route, wp = [], start
    lanew = []; junc = []
    for _ in range(n_frames + 2000):
        route.append(wp.transform); lanew.append(wp.lane_width); junc.append(wp.is_junction)
        nxt = wp.next(step)
        if not nxt: break
        w2 = min(nxt, key=lambda w: abs(((w.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360) - 180))
        if abs(((w2.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360) - 180) > 25: break   # no sharp turns
        wp = w2
    if len(route) < n_frames + 10 and not args.test:
        best = None
        for si in [(args.start + k) % len(sps) for k in range(len(sps))]:   # nearest usable start after the requested one
            w0 = mp.get_waypoint(sps[si].location, project_to_road=True, lane_type=carla.LaneType.Driving); n = 0
            while n < n_frames + 10:
                nx = w0.next(step)
                if not nx: break
                w1 = min(nx, key=lambda w: abs(((w.transform.rotation.yaw - w0.transform.rotation.yaw + 180) % 360) - 180))
                if abs(((w1.transform.rotation.yaw - w0.transform.rotation.yaw + 180) % 360) - 180) > 25: break
                w0 = w1; n += 1
            if best is None or n > best[1]: best = (si, n)
            if n >= n_frames + 10: break
        print('using start', best[0], 'with', best[1], 'frames of road'); used_start[0] = best[0]
        n_frames = min(n_frames, best[1] - 10)
        route, wp = [], mp.get_waypoint(sps[best[0]].location, project_to_road=True, lane_type=carla.LaneType.Driving)
        lanew = []; junc = []
        for _ in range(n_frames + 10):
            route.append(wp.transform); lanew.append(wp.lane_width); junc.append(wp.is_junction)
            nx = wp.next(step); wp = min(nx, key=lambda w: abs(((w.transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360) - 180))

    # smooth centre line for the runway lights (raw waypoints kink and overlap inside junctions)
    P = np.array([[t.location.x, t.location.y, t.location.z] for t in route])
    LW = np.array([3.5 if j else w for w, j in zip(lanew, junc)], np.float64)
    win = max(1, int(6.0 / step))
    ker = np.ones(2 * win + 1) / (2 * win + 1)
    pad = lambda a: np.concatenate([np.repeat(a[:1], win), a, np.repeat(a[-1:], win)])
    PS = np.stack([np.convolve(pad(P[:, k]), ker, 'valid') for k in range(3)], 1)
    LWS = np.convolve(pad(LW), ker, 'valid')
    G = np.gradient(PS[:, :2], axis=0); G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-9
    RIGHT = np.stack([-G[:, 1], G[:, 0]], 1)          # CARLA: x forward, y right

    def along(d):                      # transform d metres along the route
        return route[min(len(route) - 1, int(d / step))]

    def offset(tf, right, fwd=0.0):
        f, r = tf.get_forward_vector(), tf.get_right_vector()
        return carla.Location(tf.location.x + f.x * fwd + r.x * right, tf.location.y + f.y * fwd + r.y * right, tf.location.z + 1.0)

    # ---------- ego car + cameras ----------
    t0f = carla.Transform(carla.Location(route[0].location.x, route[0].location.y, route[0].location.z + 0.5), route[0].rotation)
    ego = world.spawn_actor(bl.find('vehicle.lincoln.mkz_2020'), t0f); actors.append(ego)
    ego.set_simulate_physics(False)
    ego.set_light_state(carla.VehicleLightState(carla.VehicleLightState.LowBeam | carla.VehicleLightState.Position))
    cam_tf = carla.Transform(carla.Location(x=1.6, y=args.eye_offset, z=1.45))

    def cam(kind, ev=None, fov=None):
        b = bl.find(kind)
        b.set_attribute('image_size_x', str(W)); b.set_attribute('image_size_y', str(H)); b.set_attribute('fov', str(fov or args.fov))
        if kind == 'sensor.camera.rgb':
            b.set_attribute('motion_blur_intensity', '0.0')
            b.set_attribute('exposure_mode', 'histogram')
            b.set_attribute('exposure_min_bright', str(ev)); b.set_attribute('exposure_max_bright', str(ev))
        s = world.spawn_actor(b, cam_tf, attach_to=ego); actors.append(s)
        q = queue.Queue(); s.listen(q.put); return q

    q_night = cam('sensor.camera.rgb', args.night_ev)
    q_day = cam('sensor.camera.rgb', args.day_ev) if not args.measure else None   # measure: no day camera (saves rendering)
    q_seg = cam('sensor.camera.semantic_segmentation')
    q_inst = cam('sensor.camera.instance_segmentation')
    q_dep = cam('sensor.camera.depth')
    q_sens = cam('sensor.camera.rgb', args.sensor_ev)
    q_tele = cam('sensor.camera.rgb', args.sensor_ev, args.tele_fov) if args.tele_fov > 0 else None
    # the long-range camera sits at the same spot and looks the same way, so its pixels map to the wide image by a zoom about the centre
    tele_k = math.tan(math.radians(args.tele_fov) / 2) / math.tan(math.radians(args.fov) / 2) if args.tele_fov > 0 else 1.0
    model = None
    if args.detector == 'yolo':
        try:
            from ultralytics import YOLO
            model = YOLO(args.yolo); print('detector:', args.yolo, flush=True)
        except Exception as e:
            print('detector not available, using ground truth:', e, flush=True); args.detector = 'gt'
    rng = np.random.default_rng(0)

    # ---------- people and a cyclist along the road ----------
    total = n_frames * step
    walkers = []                         # (actor, start_location, direction vector, speed)
    plan = [(0.40, 3.2, 0.0, 0.0), (0.62, 2.6, 1.0, 1.1), (0.80, -3.5, 0.0, 0.0), (0.92, 4.0, -1.0, 0.9)]  # (fraction, right offset, cross dir, speed)
    if args.test: plan = [(0.0, 3.0, 0.0, 0.0)]
    wbps = bl.filter('walker.pedestrian.*')
    for k, (fr, right, cross, spd) in enumerate(plan):
        tf = along(60 if args.test else fr * total + 60)
        loc = offset(tf, right)
        b = wbps[(k * 7) % len(wbps)]
        if b.has_attribute('is_invincible'): b.set_attribute('is_invincible', 'false')
        w = None
        for rr_ in (right, right * 0.8, right * 0.6, right * 1.2, 2.0 if right > 0 else -2.0):
            loc = offset(tf, rr_)
            w = world.try_spawn_actor(b, carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + (90 if cross < 0 else -90 if cross > 0 else 0))))
            if w is not None: break
        if w is None:
            print('could not place person', k); continue
        actors.append(w)
        r = tf.get_right_vector(); d = carla.Vector3D(-r.x * cross, -r.y * cross, 0) if cross else carla.Vector3D(0, 0, 0)
        walkers.append((w, d, spd))
    print('people placed:', len(walkers), flush=True)
    bike = None
    if not args.test:
        tfb = along(0.22 * total + 60)
        bike = world.try_spawn_actor(bl.find('vehicle.diamondback.century'), carla.Transform(offset(tfb, 1.4), tfb.rotation))
        if bike: actors.append(bike); bike.set_simulate_physics(False)
    bike_d0 = 0.22 * total + 60

    # the movie moment: something crosses the dark road ahead
    animal_bps = [b for b in bl if not b.id.startswith('static.') and any(k in b.id.lower() for k in ('deer', 'animal', 'dog', 'cow', 'horse', 'boar', 'fox'))]
    print('animal blueprints in this CARLA:', [b.id for b in animal_bps][:10], flush=True)
    crosser, cross_kind, cross_d, cross_state = None, None, 0.70 * total + 40, 'wait'
    if not args.test:
        tfc = along(cross_d)
        for b in animal_bps:
            crosser = world.try_spawn_actor(b, carla.Transform(offset(tfc, -4.5), carla.Rotation(yaw=tfc.rotation.yaw + 90)))
            if crosser: cross_kind = 'animal'; break
        if crosser is None:
            b = wbps[3 % len(wbps)]
            for lat in (-4.5, -4.0, -3.5, -3.0):
                crosser = world.try_spawn_actor(b, carla.Transform(offset(tfc, lat), carla.Rotation(yaw=tfc.rotation.yaw + 90)))
                if crosser: cross_kind = 'person'; break
        if crosser:
            actors.append(crosser)
            if cross_kind == 'animal':
                try: crosser.set_simulate_physics(False)
                except Exception: pass
        print('crossing:', cross_kind, flush=True)
    hazards = [w for w, _, _ in walkers] + ([bike] if bike else []) + ([crosser] if crosser else [])

    def get(q, frame):
        while True:
            x = q.get(timeout=60)
            if x.frame == frame: return x

    def to_np(img):
        return np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)

    def lum(a): return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def rr(img, x0, y0, x1, y1, col, t, r):
        for (cx, cy, a0) in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
            cv2.ellipse(img, (cx, cy), (r, r), a0, 0, 90, col, t, cv2.LINE_AA)
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(img, a, b, col, t, cv2.LINE_AA)

    def hazard(img, box, k):
        x0, y0, x1, y1 = box
        pad = max(6, int((x1 - x0) * 0.25))
        x0, y0, x1, y1 = max(3, x0 - pad), max(3, y0 - pad), min(W - 4, x1 + pad), min(H - 4, y1 + pad // 2)
        r = max(5, min(16, (x1 - x0) // 4))
        glow = np.zeros_like(img); rr(glow, x0, y0, x1, y1, AMBER, 8, r)
        cv2.add(img, (cv2.GaussianBlur(glow, (0, 0), 6) * 0.7 * k).astype(np.uint8), dst=img)
        lay = img.copy(); rr(lay, x0, y0, x1, y1, AMBER, 2, r)
        cv2.addWeighted(lay, k, img, 1 - k, 0, dst=img)

    frame_rows, los_rows = [], []
    has_rays = hasattr(world, 'cast_ray')
    if not has_rays: print('WARNING: this CARLA has no cast_ray: line of sight is not logged', flush=True)
    def line_of_sight(cam_loc, P):
        d = math.sqrt((P.x - cam_loc.x) ** 2 + (P.y - cam_loc.y) ** 2 + (P.z - cam_loc.z) ** 2)
        if d < 3: return 1
        k = 2.5 / d                                    # start 2.5 m ahead of the camera: never hits our own car
        S = carla.Location(cam_loc.x + (P.x - cam_loc.x) * k, cam_loc.y + (P.y - cam_loc.y) * k, cam_loc.z + (P.z - cam_loc.z) * k)
        for hit in world.cast_ray(S, P):
            hd = math.sqrt((hit.location.x - cam_loc.x) ** 2 + (hit.location.y - cam_loc.y) ** 2 + (hit.location.z - cam_loc.z) ** 2)
            if hd < d - 1.0 and 'pedestrian' not in str(hit.label).lower():
                return 0
        return 1
    if not args.test and not args.measure:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        v_night = cv2.VideoWriter(os.path.join(args.out, 'night_only.mp4'), fourcc, FPS, (W, H))
        v_nc = cv2.VideoWriter(os.path.join(args.out, 'night_confidence.mp4'), fourcc, FPS, (W, H))
        v_sbs = cv2.VideoWriter(os.path.join(args.out, 'side_by_side.mp4'), fourcc, FPS, (W, H // 2))
    seen_eye, seen_frame, seen_view, seen_gt = {}, {}, {}, {}
    eye_run, eye_first, tracks, next_id, false_tracks, raw_first = {}, {}, [], [0], set(), {}
    t0 = time.time()
    V0 = args.speed / 3.6; v = V0; s_pos = 0.0; braking = False
    for i in range(n_frames):
        idx = min(len(route) - 1, int(s_pos / step))
        tf = route[idx] if not args.test else along(0)
        ego.set_transform(tf)
        # crossing: starts when the car is 115 m away; car brakes calmly once warned, if not --no-brake
        if crosser and not args.test:
            dist_c = cross_d - s_pos
            if cross_state == 'wait' and dist_c < 115: cross_state = 'go'
            tfc = along(cross_d); r = tfc.get_right_vector()
            spd_c = 3.0 if cross_kind == 'animal' else 1.5
            if cross_state == 'go':
                if cross_kind == 'animal':
                    loc = crosser.get_location()
                    crosser.set_transform(carla.Transform(carla.Location(loc.x + r.x * spd_c / FPS, loc.y + r.y * spd_c / FPS, loc.z), crosser.get_transform().rotation))
                else:
                    crosser.apply_control(carla.WalkerControl(direction=carla.Vector3D(r.x, r.y, 0), speed=spd_c))
            lat = (crosser.get_location().x - tfc.location.x) * r.x + (crosser.get_location().y - tfc.location.y) * r.y
            in_path = -4.0 < lat < 4.0 and 0 < dist_c < args.detect_range
            if not args.no_brake:
                if in_path and cross_state == 'go': braking = True
                if braking and (lat >= 4.0 or dist_c < 0): braking = False
        v = max(25 / 3.6, v - 3.0 / FPS) if braking else min(V0, v + 1.5 / FPS)
        s_pos += v / FPS
        if bike:
            tb = along(bike_d0 + i * (18 / 3.6) / FPS); bike.set_transform(carla.Transform(offset(tb, 1.4), tb.rotation))
        for w, d, spd in walkers:
            w.apply_control(carla.WalkerControl(direction=d, speed=spd))
        # night tick(s)
        if not args.measure or i == 0:
            world.set_weather(NIGHT)
            for _ in range(args.settle if not args.measure else 3): world.tick()
        f_night = world.tick()
        night = to_np(get(q_night, f_night))[:, :, :3].copy()
        seg = to_np(get(q_seg, f_night))[:, :, 2]
        inst = to_np(get(q_inst, f_night))
        dep_img = get(q_dep, f_night)
        sens = to_np(get(q_sens, f_night))[:, :, :3].copy()
        tele = to_np(get(q_tele, f_night))[:, :, :3].copy() if q_tele else None
        noisy = lambda im: np.clip(im.astype(np.int16) + rng.normal(0, args.sensor_noise, im.shape).astype(np.int16), 0, 255).astype(np.uint8)
        if args.sensor_noise > 0:
            sens = noisy(sens)
            if tele is not None: tele = noisy(tele)
        dep_raw = to_np(dep_img).astype(np.float32)
        depth = (dep_raw[:, :, 2] + dep_raw[:, :, 1] * 256 + dep_raw[:, :, 0] * 65536) / (256 ** 3 - 1) * 1000.0
        # day tick(s), same position
        day = None
        if not args.measure:
            world.set_weather(DAY)
            for _ in range(args.settle): world.tick()
            f_day = world.tick()
            day = to_np(get(q_day, f_day))[:, :, :3].copy()
        # drain day-camera images taken on night ticks and vice versa
        for q in [x for x in (q_night, q_day, q_seg, q_inst, q_dep, q_sens, q_tele) if x is not None]:
            while not q.empty(): q.get_nowait()

        if day is None: out = night.copy()
        else:
            # day layer on the static scene only
            keep_night = np.isin(seg, DYNAMIC_TAGS) | (seg == SKY_TAG)
            a = (~keep_night).astype(np.float32)
            a = cv2.GaussianBlur(a, (0, 0), 2.0) * args.alpha
            out = (night.astype(np.float32) * (1 - a[:, :, None]) + day.astype(np.float32) * a[:, :, None]).astype(np.uint8)

        # camera pose for projections
        # projection with the camera's own pose at the moment of capture (the official CARLA way)
        W2C = np.array(dep_img.transform.get_inverse_matrix())
        foc = W / (2 * math.tan(math.radians(args.fov) / 2))

        def project(P):
            q = W2C @ np.array([P.x, P.y, P.z, 1.0])
            x, y, z = q[0], q[1], q[2]            # x forward, y right, z up (camera frame)
            if x < 0.5: return None
            return W / 2 + foc * y / x, H / 2 - foc * z / x, x

        # runway lights: fixed to the lane edges, reaching as far as the car needs to stop calmly
        if not args.no_runway:
            reach = v * (0.3 + 2.5) + v * v / (2 * 3.4)
            glow = np.zeros_like(out); core = np.zeros_like(out); n_drawn = n_hidden = n_off = 0
            SP = 5.0; first = int(math.ceil((s_pos + 6) / SP)); last = int((s_pos + reach) / SP)
            for kk in range(first, last + 1):
                d_w = kk * SP; j = min(len(route) - 1, int(d_w / step))
                if junc[j] and args.no_nav: break          # no destination: the car's way through the junction is unknown
                half = LWS[j] / 2 - 0.15                   # smoothed centre line and lane width: no kinks in junctions
                for side in (-1, 1):
                    C = PS[j] if junc[j] else P[j]             # smoothed path only inside junctions; real road height always
                    Lp = carla.Location(float(C[0] + RIGHT[j, 0] * half * side), float(C[1] + RIGHT[j, 1] * half * side), float(P[j, 2] + 0.08))
                    pr = project(Lp)
                    if pr is None: continue
                    u, vv, x = pr
                    if not (0 <= u < W and 0 <= vv < H): n_off += 1; continue
                    if depth[int(vv), int(u)] < x - 2.0: n_hidden += 1; continue          # hidden behind something
                    n_drawn += 1
                    k = max(0.15, 1 - ((d_w - s_pos) / reach) ** 1.5) * min(1.0, (d_w - s_pos - 6) / 10 + 0.35)   # soft near the car
                    rad = max(1.2, min(4.0, 110.0 / x))
                    col = tuple(int(c * k) for c in (255, 228, 175))     # blue-white (BGR)
                    cv2.circle(glow, (int(u), int(vv)), int(rad * 2.5), col, -1, cv2.LINE_AA)
                    cv2.circle(core, (int(u), int(vv)), max(1, int(rad)), tuple(int(255 * k) for _ in range(3)), -1, cv2.LINE_AA)
            if args.test: print(f'runway lights: drawn {n_drawn}, hidden {n_hidden}, off-screen {n_off}, reach {reach:.0f} m', flush=True)
            cv2.add(out, (cv2.GaussianBlur(glow, (0, 0), 4) * 0.4).astype(np.uint8), dst=out)
            cv2.add(out, (cv2.GaussianBlur(core, (0, 0), 1.2) * 0.9).astype(np.uint8), dst=out)

        # ground truth: pixels from the instance camera (instance id = actor id, checked against the semantic tag),
        # distance from depth, checked against the actor's true position (rejects id clashes with other objects)
        ids = (inst[:, :, 1].astype(np.int32) + inst[:, :, 0].astype(np.int32) * 256)
        tagok = np.isin(inst[:, :, 2], HAZARD_TAGS)
        L = lum(night)
        dbg = out.copy() if args.test else None
        gt, info, kind_of, hits_now, shown_now = {}, {}, {}, {'wide': set(), 'far': set()}, set()
        for act in hazards:
            pid = int(act.id)
            m = (ids == pid) & tagok
            if m.sum() < 4: eye_run[pid] = 0; continue
            prc = project(act.get_location())
            dist = float(np.median(depth[m]))
            if prc is None or abs(dist - prc[2]) > 6.0: eye_run[pid] = 0; continue
            ys, xs = np.nonzero(m); box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            if args.test: cv2.rectangle(dbg, box[:2], box[2:], (0, 255, 0), 2)
            gt[pid] = (box, dist)
            kind_of[pid] = act.type_id.split('.')[0]
            if pid not in seen_view: seen_view[pid] = dict(m=dist, speed_kmh=v * 3.6)
            if dist <= args.detect_range and pid not in seen_gt: seen_gt[pid] = dist
            # eye: clear contrast against the surroundings in the plain night image, for 3 frames in a row
            x0, y0, x1, y1 = box; pad = max(4, (x1 - x0))
            ring = np.zeros_like(m); ring[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad] = True; ring &= ~m
            contrast = abs(float(L[m].mean()) - float(L[ring].mean())) if ring.any() else 0.0
            info[pid] = (int(m.sum()), box[3] - box[1] + 1, round(contrast, 1))
            if contrast > 12 and m.sum() > 30:
                eye_run[pid] = eye_run.get(pid, 0) + 1
                if eye_run[pid] == 1: eye_first[pid] = dist
                if eye_run[pid] >= 3 and pid not in seen_eye: seen_eye[pid] = eye_first[pid]
            else: eye_run[pid] = 0

        def iou(a, b):
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
            return ix * iy / u if u > 0 else 0.0

        # what draws the frames: the detector on the low-light cameras (wide + long-range), or ground truth
        if args.detector == 'yolo':
            imgs = [sens] + ([tele] if tele is not None else [])
            rs = model.predict(imgs, imgsz=1280, conf=args.conf, classes=[0, 1, 3], verbose=False)
            wide = [tuple(int(c) for c in b) for b in rs[0].boxes.xyxy.cpu().numpy()]
            far = []
            if tele is not None:
                for b in rs[1].boxes.xyxy.cpu().numpy():     # tele pixel -> wide pixel
                    x0, y0, x1, y1 = [float(c) for c in b]
                    far.append((int(W / 2 + (x0 - W / 2) * tele_k), int(H / 2 + (y0 - H / 2) * tele_k),
                                int(math.ceil(W / 2 + (x1 - W / 2) * tele_k)), int(math.ceil(H / 2 + (y1 - H / 2) * tele_k))))
            dets = wide + [b for b in far if all(iou(b, w_) < 0.2 for w_ in wide)]   # the long-range camera adds what the wide one missed
            for name, group in (('wide', wide), ('far', far)):
                for pid, (gb, dd) in gt.items():
                    if any(iou(gb, b) > 0.2 or (gb[0] <= (b[0] + b[2]) / 2 <= gb[2] and gb[1] <= (b[1] + b[3]) / 2 <= gb[3]) for b in group):
                        raw_first.setdefault(name, {}).setdefault(pid, dd); hits_now[name].add(pid)
        else:
            dets = [b for b, _ in gt.values()]
        # tracking: match by centre distance relative to box size (small far-away boxes barely overlap from frame to frame),
        # show a frame once a detection was seen in CONFIRM of the last 5 frames
        cands = []
        for b in dets:
            patch = depth[max(0, b[1]):min(H, b[3] + 1), max(0, b[0]):min(W, b[2] + 1)]
            if patch.size == 0: continue
            dd = float(np.percentile(patch, 25))   # nearest part = the object, not the background
            if dd <= args.detect_range: cands.append((b, dd))
        ctr = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        pairs = []
        for ti, t in enumerate(tracks):
            for di, (b, _) in enumerate(cands):
                (cx, cy), (tx, ty) = ctr(b), ctr(t['box'])
                cost = math.hypot(cx - tx, cy - ty) / max(10.0, t['box'][3] - t['box'][1], b[3] - b[1])
                if cost < 1.5: pairs.append((cost, ti, di))
        used_t, used_d = set(), set()
        for cost, ti, di in sorted(pairs):
            if ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di)
            t = tracks[ti]; t['box'] = cands[di][0]; t['hist'] = (t['hist'] + [1])[-5:]; t['miss'] = 0
        for di, (b, _) in enumerate(cands):
            if di not in used_d:
                tracks.append(dict(box=b, hist=[1], fade=0.0, id=next_id[0], miss=0)); next_id[0] += 1
        for ti, t in enumerate(tracks[:len(tracks) - (len(cands) - len(used_d))]):
            if ti not in used_t:
                t['hist'] = (t['hist'] + [0])[-5:]; t['miss'] += 1
        tracks[:] = [t for t in tracks if sum(t['hist']) > 0 and t['miss'] <= 6]
        for t in tracks:
            shown = sum(t['hist']) >= args.confirm or (t['fade'] > 0 and t['miss'] <= 6)
            if not shown: continue
            t['fade'] = min(1.0, t['fade'] + 1 / 8) if t['miss'] == 0 else t['fade'] * 0.85
            hazard(out, t['box'], t['fade'])
            match = [pid for pid, (gb, _) in gt.items() if iou(gb, t['box']) > 0.2 or
                     (gb[0] <= (t['box'][0] + t['box'][2]) / 2 <= gb[2] and gb[1] <= (t['box'][1] + t['box'][3]) / 2 <= gb[3])]
            for pid in match:
                shown_now.add(pid)
                if pid not in seen_frame: seen_frame[pid] = gt[pid][1]
            if not match and t['miss'] == 0: false_tracks.add(t['id'])
        if has_rays:
            cam_loc = dep_img.transform.location
            for act in hazards:
                if not act.type_id.startswith('walker'): continue
                Lw = act.get_location()
                q = W2C @ np.array([Lw.x, Lw.y, Lw.z + 0.6, 1.0])     # walker location is about hip height
                eu = float(math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2))
                if eu > 500 or q[0] < 1: continue
                bearing = math.degrees(math.atan2(q[1], q[0])); elev = math.degrees(math.atan2(q[2], q[0]))
                head = line_of_sight(cam_loc, carla.Location(Lw.x, Lw.y, Lw.z + 0.7))
                torso = line_of_sight(cam_loc, carla.Location(Lw.x, Lw.y, Lw.z + 0.1))
                los_rows.append([i, round(s_pos, 2), int(act.id), round(float(q[0]), 2), round(eu, 2), round(bearing, 2), round(elev, 2), head, torso])
            if i == 0 and args.test: print('line-of-sight rays OK:', len(los_rows), 'people checked', flush=True)
        for pid, (gb, dd) in gt.items():
            px, bh, ct = info[pid]
            frame_rows.append([i, round(s_pos, 2), round(v * 3.6, 1), pid, kind_of[pid], round(dd, 2), px, bh, ct,
                               int(ct > 12 and px > 30), int(pid in hits_now['wide']), int(pid in hits_now['far']), int(pid in shown_now)])
        if args.test:
            uniq = np.unique(ids[np.isin(inst[:, :, 2], PERSON_TAGS)])
            print('hazard actor ids:', [int(h.id) for h in hazards], ' ids seen in instance image:', uniq[:10].tolist(), flush=True)
            cv2.imwrite(os.path.join(args.out, f'test_{i}_debug.jpg'), dbg)
        if args.test:
            cv2.imwrite(os.path.join(args.out, f'test_{i}_night.jpg'), night)
            cv2.imwrite(os.path.join(args.out, f'test_{i}_day.jpg'), day)
            cv2.imwrite(os.path.join(args.out, f'test_{i}_sensor.jpg'), sens)
            if tele is not None: cv2.imwrite(os.path.join(args.out, f'test_{i}_tele.jpg'), tele)
            cv2.imwrite(os.path.join(args.out, f'test_{i}_nc.jpg'), out)
        elif not args.measure:
            v_night.write(night); v_nc.write(out)
            v_sbs.write(np.hstack([cv2.resize(night, (W // 2, H // 2)), cv2.resize(out, (W // 2, H // 2))]))
        if i % 30 == 0: print(f'frame {i}/{n_frames}  ({(i + 1) / (time.time() - t0):.1f} frames/s)', flush=True)

    if not args.test and not args.measure:
        for v in (v_night, v_nc, v_sbs): v.release()
    if los_rows and not args.test:
        import gzip, csv
        with gzip.open(os.path.join(args.out, 'los.csv.gz'), 'wt', newline='') as fz:
            wr = csv.writer(fz); wr.writerow(['frame', 'car_m', 'actor', 'depth_m', 'dist_m', 'bearing_deg', 'elev_deg', 'los_head', 'los_torso'])
            wr.writerows(los_rows)
    if frame_rows:
        import gzip, csv
        with gzip.open(os.path.join(args.out, 'frames.csv.gz'), 'wt', newline='') as fz:
            wr = csv.writer(fz); wr.writerow(['frame', 'car_m', 'speed_kmh', 'actor', 'kind', 'dist_m', 'px', 'box_h', 'contrast',
                                              'eye', 'wide_hit', 'far_hit', 'shown'])
            wr.writerows(frame_rows)
    res = dict(town=args.town, start=args.start, used_start=used_start[0], measure=args.measure, speed_kmh=args.speed, crossing=cross_kind if not args.test else None, detect_range_m=args.detect_range, day_alpha=args.alpha,
               detector=args.detector if args.detector == 'gt' else f'{args.yolo} on low-light cameras {args.fov:.0f} + {args.tele_fov:.0f} deg (EV {args.sensor_ev}, noise {args.sensor_noise}, conf {args.conf}, {args.confirm} frames)',
               seconds=n_frames / FPS, false_frames=len(false_tracks),
               people={str(k): dict(first_in_camera_view_m=vv['m'], speed_kmh_then=vv['speed_kmh'], first_visible_to_eye_m=seen_eye.get(k),
                                    perfect_detector_m=seen_gt.get(k), wide_camera_first_hit_m=raw_first.get('wide', {}).get(k), long_range_camera_first_hit_m=raw_first.get('far', {}).get(k), frame_shown_at_m=seen_frame.get(k)) for k, vv in seen_view.items()})
    json.dump(res, open(os.path.join(args.out, 'results.json' if not args.test else 'test_results.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1)); print('done ->', os.path.abspath(args.out))
finally:
    world.apply_settings(orig_settings)
    for a in actors[::-1]:
        try: a.destroy()
        except Exception: pass
