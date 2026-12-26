"""packs the scenes of the second eye test. usage: python pack_eye_test2.py <kaist folder with img/, win.json, full_0.json, full_1.json> <out> [round]"""
import sys, os, json, itertools, random, numpy as np, cv2
K, OUT = sys.argv[1:3]; ROUND = int(sys.argv[3]) if len(sys.argv) > 3 else 1; W_, H_ = 640, 512; N = 36; OUTSIDE = json.load(open(os.path.join(K, 'out.json'))) if os.path.exists(os.path.join(K, 'out.json')) else {}      # scenes thrown out by eye, with the reason
DET = {}
for i in (0, 1): DET.update(json.load(open(os.path.join(K, f'full_{i}.json')))['old'])
iou = lambda a, b: (lambda i: i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9))(max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])))
pic = lambda v, k, m: cv2.imread(os.path.join(K, 'img', v, m, f'I{k:05d}.jpg'), 0 if m == 'lwir' else 1)


class Track:
    """heat finds, picture by picture, past only: certain after three finds, kept for half a second when a find is missing"""
    def __init__(s): s.T, s.n = [], 0
    def step(s, D):
        D = [(q, np.array(b, float)) for q, c, *b in D if q >= .15 and b[3] - b[1] >= 24]; used = set()
        for t in s.T: t['b'] = t['b'] + t['v']; t['hit'] = False
        for v, i, j in sorted(((iou(t['b'], b), i, j) for i, t in enumerate(s.T) for j, (q, b) in enumerate(D)), reverse=True):
            t = s.T[i]
            if v < .2: break
            if t['hit'] or j in used: continue
            q, b = D[j]; used.add(j); e = b - t['b']; t['b'] = t['b'] + .7 * e; m = (e[:2] + e[2:]) / 2; t['v'] = np.clip(t['v'] + .25 * np.r_[m, m], -25, 25); t['hit'] = True; t['n'] += 1; t['s'] += q; t['gone'] = 0
        for t in s.T:
            if not t['hit']: t['gone'] += 1; t['v'] *= .8
        for j, (q, b) in enumerate(D):
            if j not in used: s.n += 1; s.T.append(dict(id=s.n, b=b, v=np.zeros(4), n=1, s=q, gone=0, hit=True))
        s.T = [t for t in s.T if t['gone'] <= (5 if t['n'] >= 3 else 1) and t['b'][2] > 4 and t['b'][0] < W_ - 4]; return [t for t in s.T if t['n'] >= 3 and t['s'] >= 1. and t['b'][3] - t['b'][1] >= 28]


class Clear:
    """the clear view of live.py for two cameras that already lie on each other"""
    def __init__(s): s.lo = s.hi = None; s.gain = 1.; s.tab = {g: np.clip(255 * (np.arange(256) / 255.) ** g, 0, 255).astype(np.uint8) for g in (.62, .8)}
    def make(s, m, th):
        lum = float(m[::8, ::8].mean()); m = cv2.LUT(m, s.tab[.62 if lum < 40 else .8]); lo, hi = np.percentile(th[80:450:4, ::4], [2, 99.6]); s.lo = lo if s.lo is None else .9 * s.lo + .1 * lo; s.hi = hi if s.hi is None else .9 * s.hi + .1 * hi; rich = float(np.clip((s.hi - s.lo - 8) / 20, 0, 1)); a = 255. / max(s.hi - s.lo, 8)
        h = cv2.LUT(cv2.GaussianBlur(th, (3, 3), 0), np.clip((np.arange(256) - s.lo) * a, 0, 255).astype(np.uint8)); low = cv2.resize(cv2.GaussianBlur(cv2.resize(h, (80, 64), interpolation=cv2.INTER_AREA), (0, 0), 2.75), (W_, H_), interpolation=cv2.INTER_LINEAR); w = cv2.addWeighted(h, 1.4, low, -1.1, 15); g = cv2.GaussianBlur(cv2.resize(m, (W_ // 4, H_ // 4), interpolation=cv2.INTER_AREA).max(2), (3, 3), 0).astype(np.float32) / 255
        k = cv2.resize((np.clip(1.15 - g * 2.2, 0, 1) * 150 * rich).astype(np.uint8), (W_, H_), interpolation=cv2.INTER_LINEAR); w = cv2.multiply(w, k, scale=1 / 255.); m = cv2.add(m, cv2.merge([w, cv2.convertScaleAbs(w, alpha=.97), cv2.convertScaleAbs(w, alpha=.9)])); top = 62. / max(float(m[::8, ::8].mean()), 1); s.gain = min(s.gain + .2 * (min(1., top) - s.gain), top); return cv2.convertScaleAbs(m, alpha=s.gain)


def contrast(g, b):
    x0, y0, x1, y1 = [int(q) for q in b]; w, h = x1 - x0, y1 - y0; X0, X1, Y0, Y1 = max(x0 - w, 0), min(x1 + w, W_), max(y0 - h // 6, 0), min(y1 + h // 6, H_); m = np.zeros(g.shape, bool); m[Y0:Y1, X0:X1] = 1; m[max(y0, 0):y1, max(x0, 0):x1] = 0; c = g[max(y0 + h // 10, 0):y1 - h // 10, max(x0 + w // 5, 0):x1 - w // 5]; return abs(float(c.mean()) - float(g[m].mean())) if c.size and m.any() else 0.


def scenes():
    S = []
    for w in json.load(open(os.path.join(K, 'win.json'))):
        F = list(range(w['a'] - w['a'] % 2, w['b'], 2)); T = Track(); O = []; seen = None
        for k in F:
            c = T.step(DET.get(f"{w['v']}/*/I{k:05d}.jpg", [])); O.append([(t['id'], *t['b']) for t in c])
        if w['kind'] == 'quiet': j = 10
        else:                                        # start where a certain person is there and stays longest, but no earlier than the car has watched for half a second
            near = lambda j: max((b[4] - b[2] for b in O[j]), default=0); good = [j for j in range(5, len(F) - 25) if near(j) >= 30]; stay = lambda j: sum(1 for q in O[j:j + N] if q); j = max(good, key=lambda j: (stay(j) >= 28, stay(j), -abs(F[j] - w['k']))) if good else None
        if j is None or len(F) - j < 26: print('left out', w['id'], 'no certain person'); continue
        n = min(N, len(F) - j); S.append(dict(w, F=F[j:j + n], O=O[j:j + n], pre=F[max(j - 8, 0):j], stay=sum(1 for q in O[j:j + n] if q)))
    return S


if __name__ == '__main__':
    S = [s for s in scenes() if s['id'] not in OUTSIDE]; P = [s for s in S if s['kind'] == 'person' and s['stay'] >= 20]; Q = [s for s in S if s['kind'] == 'quiet' and s['stay'] == 0]; print(len(P), 'with people', len(Q), 'quiet')
    for s in P: b = max(s['O'][0], key=lambda b: b[4] - b[2]) if s['O'][0] else max(next(o for o in s['O'] if o), key=lambda b: b[4] - b[2]); g = [contrast(cv2.cvtColor(pic(s['v'], k, 'visible'), 6).astype(np.float32), b[1:]) for k in s['F'][:3]]; s['see'] = round(float(np.log(np.mean(g) + 2) + np.log(b[4] - b[2])), 3)
    P.sort(key=lambda s: s['see']); P = P[:len(P) // 3 * 3]; Q = Q[:len(Q) // 3 * 3]; g = random.Random(2026)
    for L, name in ((P, 'group'), (Q, 'quiet_group')):
        for i in range(0, len(L), 3):
            o = list('ABC'); g.shuffle(o)
            for q, s in enumerate(L[i:i + 3]): s['cond'] = 'ABC'[('ABC'.index(o[q]) + ROUND - 1) % 3]; s['group'] = i // 3
    lie = [s for s in Q if s['cond'] == 'C']; g.shuffle(lie); lie = lie[:(len(lie) + 1) // 2]; os.makedirs(OUT, exist_ok=True); M = []; order = P + Q
    while True:                                      # drawn by lot, but no neighbours from the same drive within 15 s of it, and not more than three of a kind in a row
        g.shuffle(order); near = sum(a['v'] == b['v'] and abs(a['F'][0] - b['F'][0]) < 300 for a, b in zip(order, order[1:])); row = max(len(list(q)) for _, q in itertools.groupby(order, key=lambda s: s['cond']))
        if near <= 2 and row <= 3: break
    for i, s in enumerate(order):
        o = os.path.join(OUT, f'e{i:02d}'); os.makedirs(o, exist_ok=True); C = Clear(); D = []; fake = None
        if s in lie: x, y, r = g.uniform(80, 560), g.uniform(235, 290), g.uniform(20, 45); a = g.randint(0, 6); fake = (x, y, r, a)
        for k in s['pre']: C.make(pic(s['v'], k, 'visible'), pic(s['v'], k, 'lwir'))
        for j, k in enumerate(s['F']):
            m = pic(s['v'], k, 'visible'); m = C.make(m, pic(s['v'], k, 'lwir')) if s['cond'] != 'A' else m; cv2.imwrite(os.path.join(o, f'{j:03d}.jpg'), m, [cv2.IMWRITE_JPEG_QUALITY, 80]); q = [dict(id=int(b[0]), x=round((b[1] + b[3]) / 2, 1), y=round((b[2] + b[4]) / 2, 1), r=round((b[4] - b[2]) / 2, 1)) for b in sorted(s['O'][j], key=lambda b: b[2] - b[4])[:1]]
            if fake and j >= fake[3]: q = [dict(id=999, x=round(fake[0] + j * (fake[0] - 320) * .004, 1), y=round(fake[1], 1), r=round(fake[2] * (1 + .008 * j), 1))]
            D.append(q)
        M.append(dict(id=f'e{i:02d}', src=s['id'], v=s['v'], start=s['F'][0], kind=s['kind'], cond=s['cond'], group=s['group'], see=s.get('see'), n=len(s['F']), lie=bool(fake), digit=g.randint(1, 9), dangers=D))
    # two scenes to practise, from the two long stops, other moments than in the test
    X = json.load(open(os.path.join(K, 'pracd_0.json')))['old']; R = []
    for i, (v, k0, c) in enumerate((('set04/V000', 1890, 'A'), ('set04/V001', 1350, 'C'))):
        T, C, D = Track(), Clear(), []; o = os.path.join(OUT, f'x{i}'); os.makedirs(o, exist_ok=True)
        for j, k in enumerate(range(k0, k0 + 86, 2)):
            t = sorted(T.step(X[f'{v}/*/I{k:05d}.jpg']), key=lambda t: t['b'][1] - t['b'][3])[:1]; m = pic(v, k, 'visible'); q = C.make(m, pic(v, k, 'lwir')); m = q if c != 'A' else m
            if j >= 7: cv2.imwrite(os.path.join(o, f'{j - 7:03d}.jpg'), m, [cv2.IMWRITE_JPEG_QUALITY, 80]); D.append([dict(id=t_['id'], x=round(float(t_['b'][0] + t_['b'][2]) / 2, 1), y=round(float(t_['b'][1] + t_['b'][3]) / 2, 1), r=round(float(t_['b'][3] - t_['b'][1]) / 2, 1)) for t_ in t])
        R.append(dict(id=f'x{i}', src='practice', kind='person', cond=c, n=len(D), lie=False, digit=(4, 8)[i], dangers=D))
    json.dump(R, open(os.path.join(OUT, 'practice.json'), 'w'))
    json.dump(dict(round=ROUND, scenes=M), open(os.path.join(OUT, 'scenes.json'), 'w')); print(len(M), 'scenes', {c: sum(m['cond'] == c and m['kind'] == 'person' for m in M) for c in 'ABC'}, {c: sum(m['cond'] == c and m['kind'] == 'quiet' for m in M) for c in 'ABC'}, 'false calls', sum(m['lie'] for m in M)); print({c: round(float(np.mean([m['see'] for m in M if m['cond'] == c and m['kind'] == 'person'])), 2) for c in 'ABC'})
