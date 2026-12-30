"""Second count: all numbers of a find, six kinds of things. Exec'd after fingerprints.py. Rules: RULES.md"""
from sklearn.ensemble import HistGradientBoostingClassifier
GROUP = {'car': 1, 'post': 2, 'tree': 2, 'building': 2, 'parked bike': 3, 'warm spot, unclear': 4}; ELSE = 5
if not all('f' in c for C_ in M.values() for c in C_):
    for key, CC in M.items():
        n, k = key.rsplit('/', 1); I = cv2.imread(os.path.join(TM.J.ROOT, D[n].F[int(k)]['sensor']['thermal_left_path']), 0).astype(np.float32); look = [(i, x[1:]) for i, x in enumerate(G) if x[0] == key]
        for c in CC:
            c['f'] = measure(I, [float(v) for v in c['b']], (0, 0)); i = next((i for i, b in look if TM.iou(c['b'], b) > .5), None); kd = kind.get(i, '')
            c['k'] = 0 if c['y'] == 1 else None if c['y'] is None or 'person' in kd else GROUP.get(kd, ELSE)
def more(c):
    m = list(c['f']); m[1], m[2] = [float(np.sign(v) * np.log1p(abs(v) / 8)) for v in m[1:3]]; m[7] = float(np.log(max(m[7], .02))); m[10] = float(np.log(m[10] + .02)); m[0] = float(np.log(max(m[0], .05))); del m[9]
    return [float(np.clip(v, -4, 4)) for v in m]
FULL = lambda c: TM.row(c, (TM.HEAT, TM.RADAR, TM.LASER, TM.CAM)) + [c['l_H'], c['l_W']] + more(c)
def taught():
    S = {}
    for g in TM.NI:
        L = [c for k, C_ in M.items() if TM.night(k) != g for c in C_ if c['k'] is not None]; X, y = np.array([FULL(c) for c in L]), np.array([c['k'] for c in L]); mu, sd = X.mean(0), X.std(0) + 1e-6
        E = lambda X: (lambda z: np.c_[z, z[:, -10:] ** 2])(np.clip((X - mu) / sd, -4, 4)); a = LogisticRegression(C=.1, max_iter=6000).fit(E(X), y); T = [HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=5., max_features=.4, random_state=i).fit(X, y) for i in range(3)]
        for k, C_ in M.items():
            if TM.night(k) != g: continue
            if not C_: S[k] = []; continue
            Z = np.array([FULL(c) for c in C_]); odd = lambda p: np.log(np.clip(p[:, 0], 1e-4, 1 - 1e-4) / (1 - np.clip(p[:, 0], 1e-4, 1 - 1e-4))); S[k] = (.5 * odd(a.predict_proba(E(Z))) + .5 * np.mean([odd(t.predict_proba(Z)) for t in T], 0)).tolist()
    return S
from sklearn.linear_model import LogisticRegression
TM.M = M; R['taught in numbers'] = TM.merge(M, taught()); OUT2 = {}
for nm, p in (('people without label taken out', Q), ('as labelled', ())):
    o, q = TM.table({v: R[v] for v in ('heat alone', 'all four', 'taught in numbers')}, A, p); OUT2[nm] = dict(table=o, gain={f'{b} over {a}, {r}': TM.chance(q, a, b, x) for a, b in (('all four', 'taught in numbers'), ('heat alone', 'taught in numbers')) for r, x in (('strict', .01), ('loose', .1))}); print(nm); [print('  ', v.ljust(20), {r: [o[v][r]['all'][0], *[o[v][r][b][0] for b in ('0-15 m', '15-30 m', '30-60 m')]] for r in ('strict', 'loose')}, {x[5:]: (o[v]['strict']['by_night'][x][0], o[v]['loose']['by_night'][x][0]) for x in o[v]['strict']['by_night']}) for v in o]; print('  ', OUT2[nm]['gain'])
json.dump(OUT2, open(os.path.join(os.path.dirname(os.path.abspath(TM.__file__)), 'kinds_result.json'), 'w'), indent=1)
