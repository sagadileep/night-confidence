"""The one count of the small test. Rules: RULES_NIGHT_EYE.md. usage: python night_eye_count.py <teamcache folder>"""
import sys, json, os, collections, numpy as np
from sklearn.linear_model import LogisticRegression
T = sys.argv[1]; P = json.load(open(T + '/places.json')); Rd = json.load(open(T + '/ready.json')); X = np.load(T + '/places.npz')['X']; L = np.load(T + '/lessons.npz')
for i, v in Rd.items(): P[int(i)]['zoom'] = v
n, M_ = 1700, 565; y = np.array([p['kind'] == 'person' for p in P]).astype(int); st = np.array([p['st'] for p in P]); nt = np.array([p['key'].split('/')[1][:10] for p in P]); dr = np.array([p['key'].rsplit('/', 1)[0] for p in P]); zo = np.array([p['zoom'] for p in P]); lg = lambda p: np.log(np.clip(p, .003, .997) / (1 - np.clip(p, .003, .997))); Lx, Ly = L['X'], L['y']; mu, sd = Lx.mean(0), Lx.std(0) + 1e-6
def head(tr):                                                                # simple line on BDD and the given Korean places; both sides weigh the same
    a, b = (Lx - mu) / sd, (X[tr] - mu) / sd; w = np.r_[np.where(Ly == 1, .5 / Ly.sum(), .5 / (1 - Ly).sum()), np.where(y[tr] == 1, .5 / max(y[tr].sum(), 1), .5 / (1 - y[tr]).sum()) if tr.any() else []]; return LogisticRegression(C=3e-3, max_iter=3000).fit(np.r_[a, b], np.r_[Ly, y[tr]], sample_weight=w * len(w) / w.sum())
val = lambda m, i: m.decision_function((X[i] - mu) / sd); NI = sorted(set(nt)); S = {'ready-made zoomed look': lg(zo).astype(float), 'taught on BDD nights only': val(head(np.zeros(len(P), bool)), np.arange(len(P))), 'taught on BDD and other Korean nights': np.zeros(len(P)), 'joined (main)': np.zeros(len(P))}
for h in NI:
    te = nt == h; inner = np.zeros(len(P))
    for k in NI:
        if k != h: inner[nt == k] = val(head(~te & (nt != k)), nt == k)       # answers for the joining never come from a line that saw the same night
    a = val(head(~te), te); S['taught on BDD and other Korean nights'][te] = a; F = lambda q, i: np.c_[q, S['ready-made zoomed look'][i]]; m = LogisticRegression(C=1., class_weight='balanced').fit(F(inner[~te], ~te), y[~te]); S['joined (main)'][te] = m.decision_function(F(a, te))
def yes(s, share=.03):
    o = np.zeros(len(P), bool)
    for h in NI: te = nt == h; o[te] = s[te] > np.quantile(s[~te & (y == 0)], 1 - share)
    return o
def system(o, idx, N, people, sel=None, zoom=True):
    F, Pq = idx[y[idx] == 0], idx[y[idx] == 1]; B = int(.01 * N); v = np.sort(st[F])[::-1]
    if not zoom: return 100 * np.mean(np.r_[st[Pq] > v[B], np.zeros(people - len(Pq))]) if sel is None else 100 * np.sum(st[Pq][sel[Pq]] > v[B]) / people
    a = B // 2; hi = v[a]; c = np.sort(st[F][o[F] & (st[F] < hi)])[::-1]; lo = max(c[B - a] if len(c) > B - a else -90, v[min(int(.45 * N), len(v) - 1)]); k = (st[Pq] > hi) | (o[Pq] & (st[Pq] > lo)); return 100 * np.sum(k if sel is None else k & sel[Pq]) / people
if __name__ == '__main__':
    R1 = json.load(open(T + '/drives.json')); al = np.arange(len(P)); t1 = np.sort(st[y == 0])[::-1][17]; db = (y == 1) & (st <= t1); miss = M_ - y.sum(); snow = np.array(['Snow' in d for d in dr]); OUT = {'doubtful moments': int(db.sum() + miss), 'without zoomed look': round(system(None, al, n, M_, None, False), 1)}
    ps = sum(v['people'] for d, v in R1.items() if 'Snow' in d)
    for nm, s in S.items():
        o = yes(s); g = np.random.default_rng(1); D = list(R1); by = {d: np.where(dr == d)[0] for d in D}; q = []
        for _ in range(1000):
            w = g.choice(D, len(D)); i = np.concatenate([by[d] for d in w]); N = sum(R1[d]['pictures'] for d in w); m = sum(R1[d]['people'] for d in w); q.append(system(o, i, N, m) - system(None, i, N, m, None, False))
        OUT[nm] = dict(all_people_kept=round(100 * o[y == 1].sum() / M_, 1), doubtful_confirmed=round(100 * o[db].sum() / (db.sum() + miss), 1), fooled=round(100 * o[y == 0].mean(), 1), system=round(system(o, al, n, M_), 1), snow=round(system(o, al, n, ps, snow), 1), dry_rain=round(system(o, al, n, M_ - ps, ~snow), 1), gain_range=[round(float(v), 1) for v in np.percentile(q, [5, 50, 95])]); print(nm, OUT[nm])
        c = collections.Counter(); t = collections.Counter()
        for i in np.where(db)[0]: k = dr[i][-14:] + ' ' + P[i]['oid']; t[k] += 1; c[k] += bool(o[i])
        OUT[nm]['doubtful_by_person'] = {k: [c[k], t[k]] for k in t}
    print({k: v for k, v in OUT.items() if not isinstance(v, dict)}); print(OUT['joined (main)']['doubtful_by_person']); json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'night_eye_result.json'), 'w'), indent=1); np.savez(T + '/night_eye_scores.npz', **{k.split(' (')[0].replace(' ', '_'): v for k, v in S.items()})
