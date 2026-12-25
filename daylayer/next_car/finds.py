"""the three frozen detectors on every night picture, on the own computer. Can be stopped and started again.
usage: python finds.py old|rain|cam <folder fog_night> <models> <out> [seconds]"""
import sys, os, json, time, glob, numpy as np, cv2, concurrent.futures as cf
what, DATA, MOD, OUT = sys.argv[1:5]; LIM = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9; t0 = time.time()


def model(what, MOD, gpu=True):
    """returns a function picture -> raw answer. Tries the graphics cards one after the other and takes the fastest"""
    import onnxruntime as rt
    b = os.path.join(MOD, what + '.onnx')
    if not os.path.exists(b): q = b''.join(open(f, 'rb').read() for f in sorted(glob.glob(b + '.*'))); open(b, 'wb').write(q)
    best = None; o = rt.SessionOptions(); o.enable_mem_pattern = False; o.execution_mode = rt.ExecutionMode.ORT_SEQUENTIAL; o.log_severity_level = 3
    P = [[('DmlExecutionProvider', {'device_id': i})] for i in (0, 1)] if gpu and 'DmlExecutionProvider' in rt.get_available_providers() else []
    for p in P + [None]:
        if p is None and best: break
        try:
            m = rt.InferenceSession(b, o, providers=(p or []) + ['CPUExecutionProvider']); H, W = m.get_inputs()[0].shape[2:]; x = np.zeros((1, 3, H, W), np.float32); n = m.get_inputs()[0].name; m.run(None, {n: x}); t = time.time(); [m.run(None, {n: x}) for _ in range(3)]; t = (time.time() - t) / 3
            print(f'  {what}: ' + (f'graphics card {p[0][1]["device_id"]}' if p else 'processor') + f' {t * 1000:.0f} ms per picture', flush=True)
            if best is None or t < best[0]: best = (t, m, n, H, W)
        except Exception as e: print('  not usable:', str(e)[:150], flush=True)
    _, m, n, H, W = best; return (lambda x: m.run(None, {n: x})), H, W


def prepare(im, H, W):
    h, w = im.shape[:2]; r = min(H / h, W / w); nw, nh = round(w * r), round(h * r); dx, dy = (W - nw) / 2, (H - nh) / 2
    if (nw, nh) != (w, h): im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    l, t = round(dx - .1), round(dy - .1); im = cv2.copyMakeBorder(im, t, H - nh - t, l, W - nw - l, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255, (r, l, t, w, h)


def boxes(y, g, classes, conf=.02, over=.7):
    r, l, t, w, h = g; y = y[0].T; s = y[:, 4:]
    k = s.argmax(1); q = s[np.arange(len(s)), k]; m = (q > conf) & np.isin(k, classes); y, k, q = y[m, :4], k[m], q[m]
    if not len(q): return []
    b = np.stack([y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2, y[:, 2], y[:, 3]], 1); o = b.copy(); o[:, 0] += k * 7680.
    i = np.array(cv2.dnn.NMSBoxes(o.tolist(), q.tolist(), conf, over)).reshape(-1)[:300]; O = []
    for j in i:
        x0, y0, bw, bh = b[j]; O.append([round(float(q[j]), 3), int(k[j]), *[round(float(np.clip(v, 0, z)), 1) for v, z in (((x0 - l) / r, w), ((y0 - t) / r, h), ((x0 + bw - l) / r, w), ((y0 + bh - t) / r, h))]])
    return O


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); f = os.path.join(OUT, what + '.jsonl'); done = set()
    if os.path.exists(f):
        L = [l for l in open(f) if l.endswith('\n')]; done = {json.loads(l)[0] for l in L}
    A = sorted(glob.glob(os.path.join(DATA, 'cam_stereo_left_lut' if what == 'cam' else 'fir_axis', '*.*'))); A = [a for a in A if os.path.basename(a).split('.')[0] not in done]
    if not A: print(what, 'is complete.'); sys.exit()
    M, H, W = model(what, MOD); cl = [0, 1, 2, 3, 5, 7] if what == 'cam' else [0, 1]; n = 0; N = len(A)
    def load(a):
        im = cv2.imdecode(np.fromfile(a, np.uint8), 1 if what == 'cam' else 0)
        if what != 'cam': im = cv2.cvtColor(im, 8)
        return os.path.basename(a).split('.')[0], *prepare(im, H, W)
    t1 = time.time()
    with cf.ThreadPoolExecutor(4) as X, open(f, 'a') as out:
        A = iter(A); J = [X.submit(load, a) for _, a in zip(range(8), A)]
        while J and time.time() - t0 < LIM:
            k, x, g = J.pop(0).result(); a = next(A, None)
            if a: J.append(X.submit(load, a))
            out.write(json.dumps([k, boxes(M(x)[0], g, cl)]) + '\n'); n += 1
            if n % 50 == 0: out.flush(); print(f'  {what}: {n} of {N}, about {(time.time() - t1) / n * (N - n) / 60:.0f} min left   ', end='\r', flush=True)
    print(f'\n{what}: {n} pictures done, {N - n} left')
