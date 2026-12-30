"""Zoomed camera look taught on people at night, small test. Rules: RULES_NIGHT_EYE.md
usage: python night_eye.py lessons <bdd folder> <out.npz> <dino weights>   |   python night_eye.py places <data> <places.json> <out.npz> <dino weights>   |   python night_eye.py ready <data> <places.json> <yolo11l.pt> <out.json>"""
import sys, os, json, zipfile, cv2, numpy as np
G = np.random.default_rng(3); S = 224
def crop(I, b, S=S):
    r = max(1.5 * (b[3] - b[1]), 24); u, v = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; z = S / (2 * r); M = np.array([[z, 0, S / 2 - u * z], [0, z, S / 2 - v * z]]); q = cv2.GaussianBlur(I, (0, 0), .5 / z) if z < .7 else I
    return cv2.warpAffine(q, M, (S, S), flags=cv2.INTER_LINEAR)
def dirt(c):
    """glare, haze, drops, blur, noise and darkness on a cut-out"""
    c = c.astype(np.float32); y, x = np.mgrid[:S, :S].astype(np.float32)
    if G.random() < .5: k = int(G.integers(3, 15)); K = np.zeros((k, k), np.float32); K[k // 2] = 1. / k; c = cv2.filter2D(c, -1, cv2.warpAffine(K, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), G.uniform(-30, 30), 1), (k, k)))
    if G.random() < .5: c = c * G.uniform(.25, .9)
    for _ in range(int(G.integers(0, 4))):                                   # drops: out of focus discs that carry light
        u, v, r = G.uniform(0, S), G.uniform(0, S), G.uniform(12, 70); a = np.clip((r - np.hypot(x - u, y - v)) / 6, 0, 1)[..., None] * G.uniform(.3, .9); c = c * (1 - a) + a * (cv2.GaussianBlur(c, (0, 0), 9) + G.uniform(0, 90) * G.uniform(.4, 1, 3))
    if G.random() < .6:                                                      # glare: a wide veil and a hot middle
        u, v = G.uniform(-S * .3, S * 1.3, 2); d = np.hypot(x - u, y - v); c = c + (G.uniform(20, 160) * np.exp(-d / G.uniform(40, 200)) + G.uniform(0, 200) * np.exp(-(d / G.uniform(10, 50)) ** 2))[..., None] * G.uniform(.5, 1, 3)
    if G.random() < .5: t = G.uniform(.1, .6); c = c * (1 - t) + t * G.uniform(20, 110) * G.uniform(.6, 1, 3)
    return np.clip(c + G.normal(0, G.uniform(0, 9), c.shape), 0, 255).astype(np.uint8)
class Reader:
    def __init__(s, w):
        import torch, timm; from safetensors.torch import load_file
        s.t = torch; s.m = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False, img_size=S, num_classes=0); from timm.models.vision_transformer import checkpoint_filter_fn; s.m.load_state_dict(checkpoint_filter_fn(load_file(w), s.m), strict=False); s.m.eval()
    def __call__(s, C):
        x = np.stack(C)[..., ::-1].astype(np.float32) / 255; x = (x - [.485, .456, .406]) / [.229, .224, .225]
        with s.t.no_grad(): f = s.m.forward_features(s.t.tensor(x.transpose(0, 3, 1, 2), dtype=s.t.float32)).numpy()
        p = f[:, 1:].reshape(len(C), 16, 16, -1); return np.c_[f[:, 0], p[:, 5:11, 7:9].mean((1, 2)), p[:, 3:13, :].mean((1, 2))]       # whole, the person's place, the surroundings
def read(m, C, n=32):
    o = []
    for i in range(0, len(C), n): o.append(m(C[i:i + n])); print(i, len(C), flush=True)
    return np.concatenate(o).astype(np.float32)
def lessons(root, out, w):
    import pandas as pd
    T = pd.read_csv(os.path.join(root, 'bdd100k.csv')); Z = zipfile.ZipFile(os.path.join(root, 'v.zip')); C, Y, W, seen = [], [], [], 0; hold = lambda b: [b.xmin, b.ymin, b.xmax, b.ymax]
    for nm, t in sorted(T.groupby('image_path'), key=lambda _: G.random()):
        p = [hold(b) for b in t[t.label == 'pedestrian'].itertuples() if b.ymax - b.ymin >= 32 and (b.xmax - b.xmin) < .75 * (b.ymax - b.ymin)]
        if not p: continue
        I = cv2.imdecode(np.frombuffer(Z.read(nm.lstrip('/')), np.uint8), 1)
        if np.median(I[:240].max(2)) > 60 or I.mean() > 75: continue                                           # keep the night
        seen += 1; ev = np.array([hold(b) for b in t[t.label.isin(['pedestrian', 'rider', 'bicycle'])].itertuples()]); G.shuffle(p); N = []
        far = lambda b: not ((np.minimum(ev[:, 2], b[2]) > np.maximum(ev[:, 0], b[0]) - 4) & (np.minimum(ev[:, 3], b[3]) > np.maximum(ev[:, 1], b[1]))).any()
        for b in p[:4]:
            h = b[3] - b[1]; j = G.normal(0, 1, 3); C.append((I, [b[0] + .06 * h * j[0], b[1] + .05 * h * j[1], b[2] + .06 * h * j[0], b[1] + .05 * h * j[1] + h * np.exp(.12 * j[2])])); Y.append(1); W.append('person')
            for _ in range(12):                                              # a place without a person, of similar size
                a = G.random(); hh = h * np.exp(G.normal(0, .3)); q = t[t.label.isin(['car', 'truck', 'bus'])] if a < .4 else t[t.label.isin(['traffic sign', 'traffic light'])]; v = (b[1] + b[3]) / 2 + G.normal(0, .3 * h)
                if a < .7 and len(q): e = q.iloc[int(G.integers(len(q)))]; u = (e.xmin if G.random() < .5 else e.xmax) + G.normal(0, .15) * hh if a < .4 else (e.xmin + e.xmax) / 2; k = 'car' if a < .4 else 'sign'
                else: u = G.uniform(0, 1280); k = 'any'
                if k == 'car': hh = float(np.clip((e.ymax - e.ymin) * G.uniform(.7, 1.3), 32, 300)); v = (e.ymin + e.ymax) / 2
                nb = [u - .2 * hh, v - hh / 2, u + .2 * hh, v + hh / 2]
                if 0 < u < 1280 and v < 640 and far(nb): N.append((nb, k)); break
        for nb, k in N: C.append((I, nb)); Y.append(0); W.append(k)
        if sum(Y) >= 2400: break
        C = [crop(*c) if isinstance(c, tuple) else c for c in C]
    C = [crop(*c) if isinstance(c, tuple) else c for c in C]; half = G.random(len(C)) < .5; C = [dirt(c) if a else c for c, a in zip(C, half)]
    print('night pictures', seen, 'people', sum(Y), 'others', len(Y) - sum(Y), {k: W.count(k) for k in set(W)}, flush=True); i = G.permutation(len(C))[:48]; cv2.imwrite(out + '.jpg', np.vstack([np.hstack([cv2.putText(C[j].copy(), str(Y[j]), (5, 20), 0, .7, (0, 255, 255), 2) for j in i[k:k + 8]]) for k in range(0, 48, 8)])[::2, ::2]); np.savez(out, X=read(Reader(w), C), y=np.array(Y), dirt=half, kind=np.array(W))
def places(ds, inp, out, w):
    P = json.load(open(inp)); last = None; C = []
    for p in P:
        if p['pic'] != last: I = cv2.imread(os.path.join(ds, p['pic'])); last = p['pic']
        C.append(crop(I, p['box']))
    np.savez(out, X=read(Reader(w), C))
def ready(ds, inp, wt, out):
    from ultralytics import YOLO; from light_spot import crop as big, iou; P = json.load(open(inp)); m = YOLO(wt); last = None; o = {}
    for i, p in enumerate(P):
        if p.get('zoom') is not None: continue
        if p['pic'] != last: I = cv2.imread(os.path.join(ds, p['pic'])); last = p['pic']
        c, b = big(I, p['box']); r = m.predict(c, imgsz=640, conf=.01, classes=[0], verbose=False)[0]; o[i] = max([float(q) for q, x in zip(r.boxes.conf, r.boxes.xyxy.tolist()) if iou(x, b) > .3], default=0.)
    json.dump(o, open(out, 'w'))
if __name__ == '__main__': sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); {'lessons': lessons, 'places': places, 'ready': ready}[sys.argv[1]](*sys.argv[2:])
