"""draws the virtual blade and runs the detectors on the pictures it crosses. usage: python blade.py <data> <yolo11l.pt or its openvino folder> <out.json>"""
import sys, os, json, numpy as np, cv2
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'thermal_rain')); import rain
E = json.load(open(os.path.join(H, '..', 'joined', 'night_exam_drives.json'))); SNOW = ['Light_Snow/2025_02_12_' + x for x in ('04_41_57', '04_42_55', '04_45_00', '04_55_40', '04_56_25', '05_13_16')]
DRIVES = SNOW + rain.CFG['test']; EVERY, SWEEP = 20, 4                     # pictures


def mask(shape, step, w=.25):
    """soft bar that leans over while it sweeps from left to right; step 0..3"""
    h, W = shape[:2]; p = (step + .5) / SWEEP; a = np.radians(-28 + 56 * p); y, x = np.mgrid[:h, :W].astype(np.float32); d = (x - p * W) * np.cos(a) - (y - h * .5) * -np.sin(a); s = w * W / 2
    return np.clip((s * 1.15 - abs(d)) / (s * .3), 0, 1)[..., None]


def wiped(im, step, thermal):
    m = mask(im.shape, step); f = im.astype(np.float32) if im.ndim == 3 else im[..., None].astype(np.float32); o = f * (1 - m) + (float(np.mean(im)) if thermal else 4.) * m; return o.astype(np.uint8).squeeze()


if __name__ == '__main__':
    from ultralytics import YOLO
    R, CAM, OUT = sys.argv[1:4]; T = os.path.join(H, '..', 'thermal_rain'); O = {'old': {}, 'rain': {}, 'cam': {}}; M = {'old': (os.path.join(T, 'start_openvino_model'), (768, 960)), 'rain': (os.path.join(T, 'results', 'rain1', 'B_openvino_model'), (768, 960)), 'cam': (CAM, (800, 1280))}
    for w, (f, sz) in M.items():
        m = YOLO(f, task='detect')
        for s in DRIVES:
            F = rain.frames(s, R)
            for k in range(len(F)):
                if k % 10 >= SWEEP: continue                                       # start 0 s and 1 s
                th = w != 'cam'; im = cv2.imread(os.path.join(R, F[k]['sensor']['thermal_left_path' if th else 'rgb_left_path']), 0 if th else 1); im = wiped(im, k % 10, th); im = cv2.cvtColor(im, 8) if th else im
                r = m.predict(im, imgsz=sz, conf=.02, classes=[0, 1] if th else [0, 1, 2, 3, 5, 7], verbose=False)[0]; O[w][f'{s}/{k}'] = [[round(float(q), 3), int(c), *[round(float(v), 1) for v in b]] for q, c, b in zip(r.boxes.conf, r.boxes.cls, r.boxes.xyxy)]
        print(w, len(O[w]), flush=True)
    json.dump(O, open(OUT, 'w'))
