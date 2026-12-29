"""counts people by distance for both cameras. RULES.md. usage: python count_people.py <NightConfidence folder> <folder with small_*.jsonl> <out.json>"""
import sys,os,json,glob,numpy as np; S,F,OUT=sys.argv[1:4]; sys.path[:0]=[S+'/next_car/test']; from fog import *
A=Data(S+'/next_car/fog_night',S+'/next_car/found',S+'/next_car/test'); G=Geometry(1358.2965922288406,299.3920365392365,269.0264200509444,-0.0002929198817877166,-0.001680135176267256,0.06050252092736131); T=G.side; SM={}
for f in glob.glob(F+'/small_*.jsonl'): SM.update(json.loads(l) for l in open(f) if l.endswith('\n'))
K=[k for k in A.keys if k in SM]; LE=[k for k in K if A.when[k]=='learn']; TE=[k for k in K if A.when[k]!='learn']; print('pictures',len(K),'learning',len(LE),'result',len(TE),'recordings',len({k[:19] for k in TE}))
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(iou(x[1],a[1])<.5 for a in R): R.append(x)
    return R
P_,N_,TH_={},{},dict(sharp={},ours={})
for k in K:
    G.moment(A.vs(k)); p,n=A.labels(k); P_[k]=[]; N_[k]=[G.box(b,z) for b,z in n]
    for b,z,r,o in p: t=G.box(b,z); P_[k].append((t,r,o,bool(t[0]>0 and t[2]<TW and t[1]>0 and t[3]<TH)))
    TH_['sharp'][k]={m:[(q,b) for q,c,*b in A.D[m][k] if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW] for m in('old','rain')}; TH_['ours'][k]={m:[(q,b) for q,c,*b in SM[k][m] if c==0 and q>=.03] for m in('old','rain')}
def truth(k,b):
    v=max([near(b,g[0],T) for g in P_[k]],default=0); return 1 if v>=.3 else None if v>.1 or any(inside(b,[n[0]-T,n[1],n[2]+T,n[3]])>.5 for n in N_[k]) else 0
def join(cam):
    """how rare is a find this strong where nobody is (learning recordings)? The rarer one of the two detectors counts"""
    tab={m:np.array(sorted([q for k in LE for q,b in slim(TH_[cam][k][m]) if truth(k,b)==0])) for m in('old','rain')}
    return {k:slim([(1/(1+10*((len(tab[m])-np.searchsorted(tab[m],q,'left'))+.5)/len(LE))+1e-4*q,b) for m in('old','rain') for q,b in TH_[cam][k][m]]) for k in K}
def count(FD,keys,other=None):
    P,Q=[],[]
    for k in keys:
        X=sorted(FD[k],key=lambda x:-x[0]); L=P_[other[k] if other else k]; used,ug,st=set(),set(),[0.]*len(L)
        for o,_,i,j in sorted(((near(x[1],g[0],T),x[0],i,j) for i,g in enumerate(L) for j,x in enumerate(X)),key=lambda t:(-t[0],-t[1])):
            if o<.3: break
            if i not in ug and j not in used: ug.add(i); used.add(j); st[i]=X[j][0]
        for j,x in enumerate(X):
            if j in used or truth(k,x[1])!=0 or any(iou(x[1],X[i][1])>.3 for i in range(j)): continue
            Q.append((x[0],k))
        P+=[(k,g[1],v,g[2]) for g,v in zip(L,st) if g[3] and g[1]<=130]
    return P,Q
BANDS=[(5,15),(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]; R={}; rec=sorted({k[:19] for k in TE}); ix={r:i for i,r in enumerate(rec)}; g=np.random.default_rng(3); W=[np.bincount(g.integers(0,len(rec),len(rec)),minlength=len(rec)) for _ in range(1500)]; keep={}
by={}; [by.setdefault(A.when[k],[]).append(k) for k in TE if P_[k]]; oth={k:next((x for x in (by[w][i] for i in np.random.default_rng(5).integers(0,len(by[w]),30)) if x[:19]!=k[:19]),k) for w in by for k in by[w]}
for cam in('ours','sharp'):
    FD=join(cam); _,q=count(FD,LE); v=sorted((x for x,_ in q),reverse=True); t=v[int(.1*len(LE))]; P,Q=count(FD,TE); fa=sum(x>t for x,_ in Q)/len(TE)*10; r=dict(false_in_10=round(fa,2)); lu,_=count(FD,[k for k in oth],oth); keep[cam]=(P,t)
    for name,ok in(('not hidden',lambda p:p[3]==0),('all',lambda p:True)):
        r[name]={f'{a}-{b}':[round(100*float(np.mean([p[2]>t for p in P if a<=p[1]<b and ok(p)])),1),sum(a<=p[1]<b and ok(p) for p in P)] for a,b in BANDS}
    r['luck']={f'{a}-{b}':round(100*float(np.mean([p[2]>t for p in lu if a<=p[1]<b and p[3]==0])),1) for a,b in BANDS}
    for w in('clear','light fog','dense fog','snow'): q=[p[2]>t for p in P if 60<=p[1]<100 and p[3]==0 and A.when[p[0]]==w]; q2=[p[2]>t for p in P if 30<=p[1]<50 and p[3]==0 and A.when[p[0]]==w]; r[w]=dict(m30_50=[round(100*float(np.mean(q2)),1),len(q2)],m60_100=[round(100*float(np.mean(q)),1) if q else None,len(q)],false_in_10=round(10*sum(x>t for x,k in Q if A.when[k]==w)/max(sum(A.when[k]==w for k in TE),1),2))
    R[cam]=r; print(cam,json.dumps(r))
def draw(cam,a,b,w): P,t=keep[cam]; q=[(ix[p[0][:19]],p[2]>t) for p in P if a<=p[1]<b and p[3]==0]; i=np.array([x for x,_ in q]); h=np.array([y for _,y in q]); return (w[i]*h).sum()/max(w[i].sum(),1)
R['ratio 60-100 sharp/ours']=[round(float(v),2) for v in np.percentile([draw('sharp',60,100,w)/max(draw('ours',60,100,w),1e-3) for w in W],[2.5,50,97.5])]; R['sharp 60-100 minus ours 30-50, points']=[round(100*float(v),1) for v in np.percentile([draw('sharp',60,100,w)-draw('ours',30,50,w) for w in W],[2.5,50,97.5])]
R['range sharp 60-100']=[round(100*float(v),1) for v in np.percentile([draw('sharp',60,100,w) for w in W],[2.5,97.5])]; R['range ours 60-100']=[round(100*float(v),1) for v in np.percentile([draw('ours',60,100,w) for w in W],[2.5,97.5])]; print({k:R[k] for k in R if k not in('ours','sharp')}); json.dump(R,open(OUT,'w'),indent=1)
