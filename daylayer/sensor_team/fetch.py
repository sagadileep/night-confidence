"""laser points of every third picture inside the heat picture, one small file per drive (centimetres, brightness, which laser). usage: python fetch.py <data> <out>"""
import sys, os, io, re, json, time, urllib.request as u, urllib.error, numpy as np, concurrent.futures as cf
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'thermal_rain')); import rain
ROOT, OUT = sys.argv[1:3]; N = json.load(open(os.path.join(H, '..', 'joined', 'night_exam_drives.json'))); DR = rain.CFG['test'] + sum(N.values(), []); os.makedirs(OUT, exist_ok=True)


def raw(p):
    for k in range(60):
        try: return u.urlopen(rain.B + p, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            t = re.search(r't=(\d+)', e.headers.get('ratelimit') or ''); time.sleep(int(t.group(1)) + 2 if t and e.code == 429 else 20)      # wait as long as the server asks
        except Exception: time.sleep(2 ** min(k, 5))
    raise RuntimeError('cannot load ' + p)


def one(job):
    f, C = job; A = []; K = C['Thermal_L']['intrinsic']; M = C['Livox']['Thermal_L']
    for i, (n, q) in enumerate((('Livox', 'livox_path'), ('Ouster', 'ouster_path'))):
        b = raw(f['sensor'][q])
        if b is None: A.append(np.zeros((0, 5), np.int16)); continue
        a = np.load(io.BytesIO(b), allow_pickle=False); X = np.stack([a['x'], a['y'], a['z']], 1).astype(float); g = np.isfinite(X).all(1) & (np.linalg.norm(X, axis=1) > 2); X, r = X[g], a['intensity'][g].astype(float); L = C[n]['Thermal_L']; c = X @ L[:3, :3].T + L[:3, 3]
        z = np.maximum(c[:, 2], .1); x, y = c[:, 0] / z * K[0, 0] + K[0, 2], c[:, 1] / z * K[1, 1] + K[1, 2]; m = (c[:, 2] > 1.5) & (c[:, 2] < 110) & (x > -30) & (x < 510) & (y > -30) & (y < 414)
        A.append(np.c_[np.round((c[m] - M[:3, 3]) @ M[:3, :3] * 100), np.clip(r[m], 0, 30000), np.full(m.sum(), i)].astype(np.int16))
    return np.concatenate(A)


for s in DR:
    o = os.path.join(OUT, s.replace('/', '_') + '.npz')
    if os.path.exists(o): continue
    p = rain.Safe(open(rain.get(f'{s}/label.pkl', ROOT), 'rb')).load(); F = p['info']; K = list(range(0, len(F), 3))
    with cf.ThreadPoolExecutor(8) as x: R = list(x.map(one, [(F[k], p['meta']['calibration']) for k in K]))
    np.savez_compressed(o + '.part.npz', n=np.array([len(r) for r in R]), k=np.array(K), P=np.concatenate(R)); os.replace(o + '.part.npz', o); print(s, len(K), flush=True)
