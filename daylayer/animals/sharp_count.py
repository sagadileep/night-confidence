"""counts sharp_night.py. usage: python sharp_count.py folder"""
import sys,json,glob,numpy as np; F=sys.argv[1]; CAMS=('now','sharp18','sharp23'); T=np.round(np.arange(.06,.9,.01),2); FARZ=(40,50,60,75)
def load(n): L=[json.loads(l) for f in sorted(glob.glob(f'{F}/{n}_*.jsonl')) for l in open(f)]; return [r for r in L if r['id'][0]=='road'],[r for r in L if r['id'][0]=='far' and not r.get('out')]
col=lambda R,c: np.array([r[c] for r in R]); H=lambda R: np.array([r['half'] for r in R]); best=[]
for det in('now','mix'):
    R,A=load(det); print(f'\n=== {det}: {len(R)} empty road pictures, {len(A)} animals'); 
    if not R or not A: continue
    z=np.array([r['id'][1] for r in A])
    for c in CAMS: print(f'  {c:8s} strength .18: '+' '.join(f'{q} m {np.mean(col(A,c)[z==q]>.18)*100:.0f}%' for q in sorted(set(z)))+f' | wrong in 100: {np.mean(col(R,c)>.18)*100:.1f} | size at 50 m {np.median(col([a for a in A if a["id"][1]==50],"px_"+c)):.0f} points')
    f=np.isin(z,FARZ)
    for sysn,cs in(('ours alone',('now',)),('1.8 x alone',('sharp18',)),('2.3 x alone',('sharp23',)),('ours + 1.8 x',('now','sharp18')),('ours + 2.3 x',('now','sharp23'))):
        for lim in(2.5,):
            r,a=[np.stack([col(q,c) for c in cs]) for q in(R,A)]; hr,ha=H(R),H(A); o=None
            for t1 in T:
                for t2 in(T if len(cs)>1 else [0]):
                    t=np.array([t1,t2][:len(cs)])[:,None]; w=np.mean((r[:,hr==0]>t).any(0))*100
                    if w>lim: continue
                    g=np.mean((a[:,(ha==0)&f]>t).any(0))*100
                    if o is None or g>o[0]: o=(g,w,t)
                    if len(cs)>1 and False: break
            if o is None: print(f'  {sysn}: nothing strict enough'); continue
            g,w,t=o; W=(r[:,hr==1]>t).any(0); G=(a[:,(ha==1)&f]>t).any(0); rg=np.random.default_rng(0); ci=lambda v: np.percentile([v[rg.integers(len(v),size=len(v))].mean()*100 for _ in range(2000)],[2.5,97.5]).round(0)
            print(f'  {sysn:13s} strength {t.ravel()}: chosen half {g:.0f}% found, {w:.1f} wrong | RESULT half {G.mean()*100:.0f}% {ci(G)} of {len(G)}, {W.mean()*100:.1f} wrong {ci(W)} in 100 of {len(W)}'); best.append((g,det,sysn,G.mean()*100,W.mean()*100))
            by={q:f'{np.mean((a[:,z==q]>t).any(0))*100:.0f}%' for q in sorted(set(z))}; print('                 all distances, both halves:',by)
if best: print('\nchosen:',max(best))
