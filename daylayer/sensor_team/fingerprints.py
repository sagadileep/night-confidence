"""People against every kind of thing that is taken for a person, in numbers from all sensors. Exec'd after team.py: needs TM (team), D, M, A, G (looked-at finds), Q (people without label), R (finds of every version), clear, maybe."""
import json, numpy as np, cv2, os
from collections import Counter
src = open(os.path.join(os.path.dirname(os.path.abspath(TM.__file__)), '..', 'stop_in_time', 'mistakes.py')).read(); exec(src[src.index('def measure('):src.index('def ground(')])
C = {'car': [6,16,18,24,37,43,119,122,127,175,182,186,207,213,220,228,258],
 'post': [7,9,13,17,26,27,28,29,31,33,34,35,36,40,42,51,53,57,59,60,62,63,65,69,70,71,73,84,85,87,88,90,99,101,102,108,115,123,124,128,132,133,134,146,158,161,172,174,183,184,189,190,193,208,212,214,215,217,218,221,223,225,226,229,231,233,234,236,238,242,243,245,247,249,254,255,261,267],
 'tree': [3,14,22,23,67,104,113,194,199,210,230,248,262], 'parked bike': [21,48,58,76,91,110,142,171,202,204,205,263,270], 'building': [12,15,19,61,66,89,137,139,144,179,180,232]}
kind = {i: k for k, v in C.items() for i in v}
for i in range(len(G)): kind[i] = 'person without label' if i in clear else 'perhaps person' if i in maybe else kind.get(i, 'warm spot, unclear')
print(Counter(kind.values()))
NUM = ['width/height', 'warmer than beside (grey steps)', 'hottest spot (grey steps)', 'evenly warm', 'head warm', 'warm share', 'free on both sides', 'top narrower', 'warm top to bottom', '-', 'busy beside', 'real height m', 'real width m', 'laser: distance does not fit size', 'laser hits against a person', 'moving radar echoes', 'radar echoes', 'normal camera: person', 'normal camera: on a car']
def nums(n, k, c):
    I = cv2.imread(os.path.join(TM.J.ROOT, D[n].F[k]['sensor']['thermal_left_path']), 0).astype(np.float32); h = c['l_has']
    return measure(I, [float(x) for x in c['b']], (0, 0)) + [c['l_H'] if h else np.nan, c['l_W'] if h else np.nan, c['l_far'] if h else np.nan, c['l_n'], c['nm'], c['nr'], c.get('cam', 0.), c['incar']]
ROW = []
for key, CC in M.items():
    n, k = key.rsplit('/', 1); k = int(k); a = A[n][k]; seen = set()
    for c in sorted((c for c in CC if c['y'] == 1 and c.get('p') is not None), key=lambda c: -c['p']):
        B = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in a['gt_boxes_thermal']]; j = max(range(len(B)), key=lambda j: TM.iou(c['b'], B[j]))
        if j in seen or str(a['name'][j]) != 'Pedestrian' or np.hypot(*a['gt_boxes_livox'][j][:2]) > 60: continue
        seen.add(j); ROW.append(('person', n, nums(n, k, c)))
for i, x in enumerate(G):
    n, k = x[0].rsplit('/', 1); c = max(M[x[0]], key=lambda c: TM.iou(c['b'], x[1:])); ROW.append((kind[i], n, nums(n, int(k), c)))
K = ['person', 'car', 'post', 'tree', 'parked bike', 'building', 'warm spot, unclear']
V = {k: np.array([r[2] for r in ROW if r[0] == k], float) for k in K}; print({k: (len(V[k]), 'drives', len({r[1] for r in ROW if r[0] == k})) for k in K})
TAB = {}
for j, nm in enumerate(NUM):
    if nm == '-': continue
    TAB[nm] = {k: [round(float(v), 2) for v in np.nanpercentile(V[k][:, j], [10, 50, 90])] for k in K}; print(nm.ljust(34), ' | '.join(f'{k[:8]} {v[1]} [{v[0]},{v[2]}]' for k, v in TAB[nm].items()))
def auc(p, q):
    p, q = p[~np.isnan(p)], q[~np.isnan(q)]
    if len(p) < 5 or len(q) < 5: return 0.
    a = np.mean((p[:, None] > q[None]) + .5 * (p[:, None] == q[None])); return float(max(a, 1 - a))
SEP = {}; print('\nhow well one number alone tells a person from ... (50 = not at all, 100 = always)')
for k in K[1:]: SEP[k] = sorted(((round(100 * auc(V['person'][:, j], V[k][:, j])), nm) for j, nm in enumerate(NUM) if nm != '-'), reverse=True); print(k.ljust(20), SEP[k][:5])
def rate(v, drop):
    g, f, n = TM.count(R[v], A, Q); f = [x for x in f if not any(kind[i] in drop and G[i][0] == x[1] and TM.iou(G[i][1:], x[2]) > .3 for i in range(len(G)))]
    return [round(100 * float(np.mean([y[2] > TM.limit(f, n, r) for y in g])), 1) for r in (.01, .1)]
BEST = {}; print('\npeople found if one kind of mistake were gone completely: strict, loose')
for v in ('heat alone', 'all four'):
    BEST[v] = {'now': rate(v, ()), **{'without ' + k: rate(v, (k,)) for k in K[1:]}, 'without the five known kinds': rate(v, K[1:6]), 'without any': rate(v, K[1:])}; print(v, json.dumps(BEST[v]))
json.dump(dict(numbers=TAB, one_number_alone=SEP, best_possible=BEST, count={k: len(V[k]) for k in K}), open(os.path.join(os.path.dirname(os.path.abspath(TM.__file__)), 'fingerprints.json'), 'w'), indent=1)
