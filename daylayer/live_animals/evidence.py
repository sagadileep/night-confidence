"""evidence over time: a find counts for or against, a missing find counts against. The light comes when enough has been collected"""
import os, numpy as np
BASE, NEED, MISS, TOP, KEEP = float(os.environ.get('EVBASE', '.18')), 2.5, .5, 1.6, .9       # strength that says nothing; how much is needed; a picture without a find; most that one picture can add; how fast old evidence fades
lo = lambda p: float(np.log(max(p, .01) / (1 - min(p, .99))))
class Evidence:
    def __init__(s, base=BASE, need=NEED, miss=MISS, top=TOP, keep=KEEP): s.b, s.need, s.miss, s.top, s.keep, s.e, s.n, s.on = lo(base), need, miss, top, keep, 0., 0, False
    def step(s, strength):
        """strength of the find in this picture, or None. -> is it an animal"""
        s.e = s.keep * s.e + (min(lo(strength) - s.b, s.top) if strength is not None else -s.miss); s.e = min(max(s.e, -1.), 3. * s.need); s.n += strength is not None; s.on = s.e >= (s.need if not s.on else 0.) and s.n >= 2; return s.on
def near(a, b): return abs(a[0] + a[2] - b[0] - b[2]) / 2 < 25 + (b[2] - b[0]) and abs(a[1] + a[3] - b[1] - b[3]) / 2 < 20 + (b[3] - b[1]) * .7
def tracks(run, low=.05, **k):
    """run: for every picture a list of (strength, x0, y0, x1, y1). -> list of places: dict(on=[pictures with light], box={picture: box})"""
    T, out = [], []
    for i, D in enumerate(run):
        used = set()
        for t in sorted(T, key=lambda t: -t['ev'].e):
            j = [(-q[0], n) for n, q in enumerate(D) if n not in used and q[0] > low and near(t['b'], q[1:5])]
            if j: n = min(j)[1]; used.add(n); t['b'] = D[n][1:5]; t['box'][i] = D[n][1:5]; t['last'] = i
            if t['ev'].step(D[n][0] if j else None): t['on'].append(i)
        for n, q in enumerate(D):
            if n in used or q[0] <= low or any(near(t['b'], q[1:5]) for t in T): continue
            t = dict(ev=Evidence(**k), b=q[1:5], box={i: q[1:5]}, on=[], last=i); t['ev'].step(q[0]); T.append(t); out.append(t)
        T = [t for t in T if i - t['last'] < 6 and (t['ev'].e > -.9 or i - t['last'] < 2)]
    return out
