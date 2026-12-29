"""the last exam of RULES8.md. usage: python exam.py folder"""
import sys,json,glob,numpy as np; F=sys.argv[1]; L=lambda p: np.log(np.clip(p,.02,.98)/(1-np.clip(p,.02,.98))); R=[json.loads(l) for f in sorted(glob.glob(F+'/exam*.jsonl')) for l in open(f)]
A=[r for r in R if r['id'][0]=='far' and not r.get('out')]; E=[r for r in R if r['id'][0]=='road']; z=np.array([r['id'][1] for r in A]); c=lambda Q,n: np.array([r[n] for r in Q]); f=np.isin(z,(40,50,60,75)); g=np.random.default_rng(1); ci=lambda v: np.percentile(v[g.integers(len(v),size=(4000,len(v)))].mean(1)*100,[2.5,97.5]).round(1)
print('roads',len(E),'animals',len(A),'at 40-75 m',f.sum())
for n,w,t in(('our camera, strength as live','now',.18),('sharp camera, two looks',None,.24)):
    v=[(L(c(Q,w)) if w else .65*L(c(Q,'sharp23'))+.35*L(c(Q,'mid31')))>L(t) for Q in(A,E)]; print(n,'| found at 40-75 m',round(v[0][f].mean()*100,1),ci(v[0][f]),'| wrong in 100',round(v[1].mean()*100,1),ci(v[1]),int(v[1].sum()),'pictures |',{int(q):round(v[0][z==q].mean()*100) for q in sorted(set(z))})
k=np.array([r['kind'] for r in A]); v=.65*L(c(A,'sharp23'))+.35*L(c(A,'mid31'))>L(.24); o=c(A,'now')>.18; print({x:(round(o[f&(k==x)].mean()*100),round(v[f&(k==x)].mean()*100),int((f&(k==x)).sum())) for x in sorted(set(k))},'ours, sharp, number')
