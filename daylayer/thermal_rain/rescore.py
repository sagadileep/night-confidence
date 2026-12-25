"""score again after taking unlabelled people out of the false alarms, the same list for every detector (unlabelled_people.json)"""
import json, sys, numpy as np, rain
root = sys.argv[1]; IG = json.load(open('unlabelled_people.json'))
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def clean(R): return {k: [x for x in d if not any(k == c and iou(x[2:], b) > .3 for c, b in IG)] for k, d in R.items()}
old = {k: [[q, c, *[v / 2 for v in b]] for q, c, *b in d['t']] for k, d in json.load(open('../v9/night_count/det.json')).items() if '04_01_15_38' not in k}
D = {'old': old, 'B': json.load(open('results/rain1/test_B.json')), 'C': json.load(open('results/rain2/test_C.json')), 'M': json.load(open('results/rain2/test_M.json'))}
L = {s: rain.frames(s, root) for s in rain.CFG['test']}
def false(R, skip):
    o = []; n = 0
    for k, d in R.items():
        s, f = k.rsplit('/', 1)
        if s == skip: continue
        n += 1; a = L[s][int(f)]['annos']; g = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for c, b in zip(a['name'], a['gt_boxes_thermal']) if str(c) in ('Pedestrian', 'Bike')]
        o += [x[0] for x in d if all(iou(x[2:], q) < .1 for q in g)]
    return np.sort(o)[::-1], n
def pair(P):
    M = {}
    for s in rain.CFG['test']:
        C = [false(R, s) for R in P]
        for k in P[0]:
            if k.rsplit('/', 1)[0] != s: continue
            X = [[float(1 / (1 + 10 * (np.searchsorted(-fa, -x[0], 'right') + .5) / n)), *x[1:]] for R, (fa, n) in zip(P, C) for x in R[k]]; X.sort(key=lambda x: -x[0]); K = []
            for x in X:
                if all(iou(x[2:], y[2:]) < .5 for y in K): K.append(x)
            M[k] = K
    return M
rain.frames = lambda s, r: L[s]
E = {k: clean(v) for k, v in D.items()}; E['old + B'] = pair([E['old'], E['B']]); S = {k: rain.score(v, root) for k, v in E.items()}
for k, v in S.items(): print(k.ljust(8), {a: v[a][0] for a in ('rain', 'dry', 'all', '0-15 m', '15-30 m', '30-60 m')}, round(v['threshold'], 3))
json.dump(S, open('results/rain2/rescored.json', 'w'), indent=1)
