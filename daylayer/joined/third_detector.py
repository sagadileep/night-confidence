"""does a third heat detector help the whole system? The 32 night exam drives, weights from the ten old drives only, as in exam.py"""
import sys,json,os,numpy as np; H0='/home/claude/night-confidence/daylayer/joined'; sys.path.insert(0,H0); sys.argv=['x','/home/claude/ds','/home/claude/jn','/home/claude/ne']
import exam as X
o2,n2=json.load(open('/home/claude/o2/ten/open2.json')),json.load(open('/home/claude/o2/ne/open2.json')); do,dn=X.do,X.dn
def bar(R,ok=lambda k:int(k.rsplit('/',1)[1])%3==0):      # how strong a wrong find is on the ten drives, one in ten pictures
    G,F,n=X.count({k:v for k,v in R.items() if ok(k)},X.OLD); return max(.03,F[int(.1*n)][0]) if len(F)>.1*n else .03
bo,b2=bar(do['old']),bar(o2); print('bars old',bo,'new',b2)
lg=lambda p:np.log(p/(1-p)); f=lambda p:float(1/(1+np.exp(-(lg(min(max(p,.001),.999))-lg(b2)+lg(bo)))))
def merge(a,b):
    R={}
    for k in a:
        Q=sorted(a[k]+[[round(f(d[0]),3),*d[1:]] for d in b.get(k,[])],key=lambda d:-d[0]); K=[]
        for d in Q:
            if all(X.iou(d[2:],q[2:])<.5 for q in K): K.append(d)
        R[k]=K
    return R
def go(name,a,b):
    X.Oo.clear(); X.On.clear(); X.Oo.update({n:X.candidates(X.D[n],a) for n in X.OLD}); X.On.update({n:X.candidates(X.D[n],b) for n in X.N}); U=('cam','radar','memory')
    s=X.On; X.On=X.Oo; T=X.frozen(U,drives=X.OLD); X.On=s; G0,F0,n0=X.count(T,X.OLD); 
    R=X.frozen(U); out=[name]
    for w,L in(('ten',X.OLD),('snow',X.E['snow']),('all32',X.N)):
        G,F,n=X.count(T if w=='ten' else R,L); 
        if w=='ten':
            fx={q:max(.03,F[int(q*n)][0]) for q in(.03,.05,.1)}
        lim=max(.03,F[int(.1*n)][0] if len(F)>.1*n else .03); m=lambda t:round(float(np.mean([g[2]>t for g in G])),3); fr=lambda t:round(float(np.mean([g[2]>t for g in G if g[1]>=30])),3)
        out.append((w,'people',len(G),'found at one in ten',m(lim),'30-60 m',fr(lim),{f'limit {q}':(m(t),'wrong per 100',round(100*sum(z[0]>t for z in F)/n,1)) for q,t in fx.items()}))
    print(*out,sep='\n   ',flush=True)
go('old + rain (live now)',do,dn)
go('new + rain',{**do,'old':o2},{**dn,'old':n2})
go('old and new + rain',{**do,'old':merge(do['old'],o2)},{**dn,'old':merge(dn['old'],n2)})
