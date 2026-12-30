"""Part B of the hold exam. Rules: RULES_HOLD_EXAM.md. usage: python hold_exam.py <kaist folder> <out folder> [checked.json]"""
import sys, os, json, re, zipfile, collections, cv2, numpy as np
K, OUT = sys.argv[1:3]; HMIN = 45; STEP = 6                                  # pictures of the 20 Hz film, 0.3 s apart
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def load():
    A = {}
    for i in (0, 1): A.update(json.load(open(f'{K}/alld_{i}.json'))['old'])
    Z = zipfile.ZipFile(f'{K}/mask/m.zip'); N = set(Z.namelist()); D = collections.defaultdict(list)
    for k in json.load(open(f'{K}/all.json')):
        n = int(k[-9:-4]); v = k.split('/*')[0]
        if n % STEP: continue
        m = 'tight_mask/' + (v if '/V' in v else v + '/V000') + f'/I{n:05d}.png'; P, S = [], []
        if m in N:
            for q in cv2.connectedComponentsWithStats((cv2.imdecode(np.frombuffer(Z.read(m), np.uint8), 0) > 127).astype(np.uint8))[2][1:]:
                if q[4] >= 40: b = [float(q[0]), float(q[1]), float(q[0] + q[2]), float(q[1] + q[3])]; (P if q[3] >= HMIN and q[2] <= .8 * q[3] else S).append(b)
        F = []
        for q, c, *b in sorted(A[k], reverse=True):
            if c in (0, 1) and q >= .03 and all(iou(b, f[2:6]) < .5 for f in F): F.append([float(np.log(q / (1 - min(q, .999)))), 0, *b])
        D[v].append(dict(k=k, n=n, people=P, skip=S, finds=F))
    return D
def shifts(D):
    """how far the picture moved since the one before, from the heat picture itself, in steps of 0.1 s"""
    f = OUT + '/shifts.json'
    if os.path.exists(f): return json.load(open(f))
    rd = lambda v, n: cv2.GaussianBlur(cv2.imread(f'{K}/img/{v}/lwir/I{n:05d}.jpg', 0)[40:330].astype(np.float32), (0, 0), 2); w = cv2.createHanningWindow((640, 290), cv2.CV_32F); S = {}
    for v, L in D.items():
        a = rd(v, L[0]['n'])
        for p, q in zip(L, L[1:]):
            s = np.zeros(2)
            for n in range(p['n'] + 2, q['n'] + 1, 2): b = rd(v, n); s += cv2.phaseCorrelate(a, b, w)[0]; a = b
            S[q['k']] = s.tolist()
    json.dump(S, open(f, 'w')); return S
def hold(D, S, T=1.):
    """same rule as hold.py: a find keeps the best own strength of the last second while a weaker find is at its place"""
    O = {}
    for v, L in D.items():
        mem = []
        for p in L:
            X = [list(x) for x in p['finds']]; now = p['n'] / 20; dx, dy = S.get(p['k'], (0, 0)); own = [x[0] for x in X]; new = {}; C = []
            for b, h in mem:
                h = [q for q in h if now - q[0] <= T + .05]
                if h: C.append((max(q[1] for q in h), [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], h))
            for st, b, h in sorted(C, key=lambda c: -c[0]):
                H = b[3] - b[1]; u = (b[0] + b[2]) / 2; e = [(abs((x[2] + x[4]) / 2 - u) / H, i) for i, x in enumerate(X) if i not in new and .6 < (x[5] - x[3]) / H < 1.6 and abs((x[2] + x[4]) / 2 - u) < .5 * H and abs(x[5] - b[3]) < .4 * H]
                if e: i = min(e)[1]; new[i] = h; X[i][0] = max(X[i][0], st)
            mem = [(X[i][2:6], new.get(i, []) + [(now, own[i])]) for i in range(len(X))]; O[p['k']] = X
    return O
def count(D, O, wrong=()):
    """strength at every person; strength of every false find. wrong: finds that are people without a label"""
    G, F = [], []
    for v, L in D.items():
        for p in L:
            X = O[p['k']]; at = (v, p['n'] // 600)
            for b in p['people']:
                u, h = (b[0] + b[2]) / 2, b[3] - b[1]; s = [x[0] for x in X if (abs((x[2] + x[4]) / 2 - u) < .35 * h or x[2] <= u <= x[4]) and min(x[5], b[3]) - max(x[3], b[1]) > .5 * min(h, x[5] - x[3]) and .5 < (x[5] - x[3]) / h < 2]; G.append((at, max(s, default=-99.), p['k'], b))
            for j, x in enumerate(X):
                b = x[2:6]
                if b[3] - b[1] < HMIN or any(iou(b, q) > .1 for q in p['people'] + p['skip']) or any((q[0] - 5 < (b[0] + b[2]) / 2 < q[2] + 5) and min(q[3], b[3]) > max(q[1], b[1]) for q in p['skip'] + p['people']) or any(iou(b, y[2:6]) > .3 for y in X[:j]) or any(k == p['k'] and iou(b, q) > .3 for k, q in wrong): continue
                F.append((x[0], p['k'], b, at))
    return G, sorted(F, key=lambda f: -f[0]), sum(map(len, D.values()))
def lim(S, n, r): S = np.sort(S)[::-1]; i = int(r * n); return S[i] if len(S) > i else -90.
def main():
    D = load(); S = shifts(D); V = {'now': {p['k']: p['finds'] for L in D.values() for p in L}, 'hold 1 s with a weak find': hold(D, S)}; w = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else []; R = {v: count(D, o, w) for v, o in V.items()}; n = R['now'][2]
    U = []                                                                   # strongest false finds of both versions, for the look
    for v in R:
        for f in R[v][1][:150]:
            if not any(f[1] == a and iou(f[2], b) > .3 for a, b in U): U.append((f[1], f[2]))
    import random; random.Random(4).shuffle(U)
    if not w: json.dump(U, open(OUT + '/look.json', 'w')); print('pictures', n, 'to look at', len(U), 'people', len(R['now'][0])); return
    at = sorted({(v, p['n'] // 600) for v, L in D.items() for p in L}); N = collections.Counter((v, p['n'] // 600) for v, L in D.items() for p in L); o = dict(pictures=n, people=len(R['now'][0]), pieces=len(at))
    for nm, r in (('strict', .01), ('loose', .1)):
        for v, (G, F, _) in R.items(): t = lim([f[0] for f in F], n, r); s = np.array([g[1] for g in G]); o[f'{v}, {nm}'] = round(100 * float(np.mean(s > t)), 1)
        g_ = np.random.default_rng(1); q = []; I = {v: ({a: [g[1] for g in R[v][0] if g[0] == a] for a in at}, {a: [f[0] for f in R[v][1] if f[3] == a] for a in at}) for v in R}
        for _ in range(1000): c = [at[i] for i in g_.integers(len(at), size=len(at))]; m = sum(N[a] for a in c); z = [np.mean(np.array(sum((I[v][0][a] for a in c), [])) > lim(sum((I[v][1][a] for a in c), []), m, r)) for v in R]; q.append(100 * (z[1] - z[0]))
        o[f'gain {nm} (90 % range)'] = [round(float(x), 1) for x in np.percentile(q, [5, 50, 95])]
    for v in ('set03', 'set04', 'set05'): o[v] = {nm + ' ' + x: round(100 * float(np.mean([g[1] > lim([f[0] for f in R[x][1]], n, r) for g in R[x][0] if g[0][0].startswith(v)])), 1) for nm, r in (('strict', .01), ('loose', .1)) for x in R}
    print(json.dumps(o, indent=1)); json.dump(o, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hold_exam_result.json'), 'w'), indent=1)
main()
