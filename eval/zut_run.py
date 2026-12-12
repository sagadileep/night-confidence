"""Run a detector (ONNX export of YOLOv8) on the ZUT FIR ADAS night drives, straight from the zip.

ZUT FIR ADAS (Tumas et al.): thermal driving in Germany, 320x240, with the car's speed from the CAN bus.
Labelled frames are every 10th camera frame (about 3 per second). Only the night drives are used
(Germany zip: Berlin 23:08, Berlin 23:14, Berlin->Szczecin 23:57).
The 8-bit annotation JPEGs are used, upscaled to the 640 px model input.

usage: python zut_run.py Germany.zip MODEL.onnx out.json [--budget SECONDS]
Resumable: frames already in out.json are skipped; stops after --budget seconds (default: no limit).
writes {drive: [{"frame": idx, "speed": kmh, "gt": [[cls, x1, y1, x2, y2] px], "det": [[score, x1, y1, x2, y2] px]}]}
"""
import io, json, os, re, sys, time, zipfile
import cv2, numpy as np, onnxruntime as ort

NIGHT = ['Germany/Berlin/2019-11-16_23.08.04_done/', 'Germany/Berlin/2019-11-16_23.14.28_done/',
         'Germany/Berlin->Sczcecin/2019-11-16_23.57.38_done/']
S = 640


def detect(sess, img, conf=0.05):
    h, w = img.shape[:2]
    r = S / max(h, w)
    nw, nh = round(w * r), round(h * r)
    canvas = np.full((S, S, 3), 114, np.uint8)
    top, left = (S - nh) // 2, (S - nw) // 2
    canvas[top:top+nh, left:left+nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]   # (84, 8400)
    p = out[4]                                                    # class 0 = person
    k = p >= conf
    cx, cy, bw, bh = out[0][k], out[1][k], out[2][k], out[3][k]; p = p[k]
    boxes = np.stack([(cx - bw/2 - left) / r, (cy - bh/2 - top) / r, bw / r, bh / r], 1)
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), p.tolist(), conf, 0.7)
    keep = np.array(keep).reshape(-1)
    return [[round(float(p[i]), 4), round(float(boxes[i, 0]), 1), round(float(boxes[i, 1]), 1),
             round(float(boxes[i, 0] + boxes[i, 2]), 1), round(float(boxes[i, 1] + boxes[i, 3]), 1)] for i in keep]


if __name__ == '__main__':
    zpath, mpath, opath = sys.argv[1:4]
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(mpath, so, providers=['CPUExecutionProvider'])
    budget = float(sys.argv[sys.argv.index('--budget') + 1]) if '--budget' in sys.argv else 1e18
    t0 = time.time()
    res = json.load(open(opath)) if os.path.exists(opath) else {}
    for d in NIGHT:
        speed = {}
        for line in z.read(d + 'carParams.csv').decode().splitlines()[1:]:
            f = line.split(',')
            if len(f) >= 7 and f[0].strip().isdigit() and f[6].strip().isdigit():
                speed[int(f[0])] = int(f[6])
        jpgs = sorted((n for n in names if n.startswith(d + 'annotations/') and n.endswith('.jpg')),
                      key=lambda n: int(re.search(r'frameIndex_(\d+)_', n).group(1)))
        rows = res.get(d, [])
        done = {r['frame'] for r in rows}
        for j, n in enumerate(jpgs):
            if time.time() - t0 > budget:
                res[d] = rows; json.dump(res, open(opath, 'w'))
                print('paused', d, len(rows), len(jpgs), flush=True); sys.exit(0)
            idx = int(re.search(r'frameIndex_(\d+)_', n).group(1))
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            H, W = img.shape[:2]
            gt = []
            t = n[:-4] + '.txt'
            if t in z.NameToInfo:
                for l in z.read(t).decode(errors='replace').splitlines():
                    v = l.split()
                    if len(v) == 5:
                        c, x, y, w, h = int(v[0]), *map(float, v[1:])
                        gt.append([c, round((x-w/2)*W, 1), round((y-h/2)*H, 1), round((x+w/2)*W, 1), round((y+h/2)*H, 1)])
            if idx in done: continue
            rows.append(dict(frame=idx, speed=speed.get(idx), gt=gt, det=detect(sess, img)))
            if len(rows) % 500 == 0:
                print(d, j, len(jpgs), flush=True)
                res[d] = rows; json.dump(res, open(opath, 'w'))
        rows.sort(key=lambda r: r['frame'])
        res[d] = rows
        json.dump(res, open(opath, 'w'))
    print('done', flush=True)
