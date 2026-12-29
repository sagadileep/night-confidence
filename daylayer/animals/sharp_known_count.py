"""usage: python sharp_known_count.py folder first|last [strength conf share]"""
import sys,json,glob,numpy as np; F,step=sys.argv[1:3]; R=[json.loads(l) for f in glob.glob(f'{F}/known_{step}*.jsonl') for l in open(f)]; A=[r for r in R if r['id'][0]=='far']; E=[r for r in R if r['id'][0]=='road']; z=np.array([r['id'][1] for r in A]); f=np.isin(z,(40,50,60,75)); g=np.random.default_rng(1); CONF=(.05,.1,.2,.3)
def top(Q,c,h): return np.array([max([d[0] for d in r['finds'] if c is None or d[1+CONF.index(c)]<h] or [0.]) for r in Q])
def show(n,c,h,t):
    a,e=top(A,c,h)>t,top(E,c,h)>t; ci=lambda v: np.percentile(v[g.integers(len(v),size=(4000,len(v)))].mean(1)*100,[2.5,97.5]).round(1); print(f'{n:34s} strength {t}: found 40-75 m {a[f].mean()*100:.1f} {ci(a[f])} | wrong in 100 {e.mean()*100:.1f} {ci(e)} ({int(e.sum())} of {len(e)}) |',{int(q):round(a[z==q].mean()*100) for q in sorted(set(z))})
print('roads',len(E),'recordings',len({r['rec'] for r in E}),'animals 40-75 m',f.sum())
if len(sys.argv)>3: t,c,h=map(float,sys.argv[3:6]); show('without the rule',None,0,t); show('with the rule',c,h,t)
else:
    show('without the rule',None,0,.24)
    for c in CONF:
        for h in(.5,.7,.9):
            e=np.sort(top(E,c,h))[::-1]; t=round(float(e[int(.015*len(e))])+.0005,3); show(f'known from {c}, {h} inside',c,h,.24); show('   as strict as 1.5 in 100',c,h,t)
