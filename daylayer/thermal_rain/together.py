"""the old thermal detector and the rain detector together, one shared list of finds. Looked at after the run, not planned.
A find counts with how rare a false alarm of that strength is for its own detector, measured on the OTHER drives (never on the drive being scored)."""
import sys, json, numpy as np, rain
root, oldf = sys.argv[1:3]
B = json.load(open('results/rain1/test_B.json')); old = {k: [[q, c, *[v / 2 for v in b]] for q, c, *b in d['t']] for k, d in json.load(open(oldf)).items() if k in B}
def iou(a, b): i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)
def false(D, skip):
    o = []; n = 0
    for k, d in D.items():
        s, f = k.rsplit('/', 1)
        if s == skip: continue
        n += 1; a = L[s][int(f)]['annos']; g = [[b[0], b[1], b[0] + b[2], b[1] + b[3]] for c, b in zip(a['name'], a['gt_boxes_thermal']) if str(c) in ('Pedestrian', 'Bike')]
        o += [x[0] for x in d if all(iou(x[2:], q) < .1 for q in g)]
    return np.sort(o)[::-1], n
L = {s: rain.frames(s, root) for s in rain.CFG['test']}; M = {}
for s in rain.CFG['test']:
    C = [false(D, s) for D in (old, B)]
    for k in B:
        if k.rsplit('/', 1)[0] != s: continue
        X = []
        for D, (fa, n) in zip((old, B), C):
            for x in D[k]: r = (np.searchsorted(-fa, -x[0], 'right') + .5) / n; X.append([float(1 / (1 + 10 * r)), *x[1:]])       # 1 false alarm in 10 pictures -> 0.5
        X.sort(key=lambda x: -x[0]); K = []
        for x in X:
            if all(iou(x[2:], y[2:]) < .5 for y in K): K.append(x)
        M[k] = K
json.dump(rain.score(M, root), open('results/rain1/together.json', 'w'), indent=1)
for n, D in (('old', old), ('rain', B), ('together', M)): print(n, {a: b for a, b in rain.score(D, root).items() if a not in ('drives', 'pictures')})
print(rain.score(M, root)['drives'])
