"""do detectors that were taught small, far people BEFORE (big_run/gentle: `french` with real far people, private; `open` with people made smaller) find more far people on a car they never saw?
Nothing is taught here. Learning recordings of the Ulm nights, up to 4 pictures each (the same 575 as in diagnose.py); no detector here was taught on them.
usage: python taught_before.py <NightConfidence> <out folder> look part of | count
Written before counting: `french` minus the pair at 60-100 m, both at exactly 1 false find in 10 pictures; at least 3 points with the range above 0 = teaching with real far people carries over to another car."""
import sys,os,json,glob; S,F,WHAT=sys.argv[1:4]; ARG=sys.argv; sys.path[:0]=[S+'/next_car/test',S+'/next_car/detectors',S+'/far_run/sharp']
import numpy as np,cv2; from fog import *; cv2.setNumThreads(1)
A=Data(S+'/next_car/fog_night',S+'/next_car/found',S+'/next_car/test'); G=Geometry(1358.2965922288406,299.3920365392365,269.0264200509444,-0.0002929198817877166,-0.001680135176267256,0.06050252092736131); T=G.side
R_={}; [R_.setdefault(k[:19],[]).append(k) for k in A.keys if A.when[k]=='learn']; PICK=[k for r in sorted(R_) for k in (R_[r] if len(R_[r])<=4 else [R_[r][int(i)] for i in np.linspace(0,len(R_[r])-1,4)])]
if WHAT=='look':
    part,of=int(ARG[4]),int(ARG[5]); sys.argv=['x','old',S,S,F]; from finds import prepare,boxes; from sharp_night import load; f1=glob.glob(S+'/big_run/results/private/*french*.onnx'); print(f1); M={'french':load(f1[0]),'open':load(S+'/big_run/results/people2_open.onnx')}
    f=f'{F}/before_{part}.jsonl'; done={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); o=open(f,'a')
    for k in PICK[part::of]:
        if k in done: continue
        P=cv2.cvtColor(A.thermal(k),8); r={}
        for m,net in M.items(): i=net.get_inputs()[0]; X,g=prepare(P,*i.shape[2:]); r[m]=[[q,c,*[round(v,1) for v in b]] for q,c,*b in boxes(net.run(None,{i.name:X})[0],g,[0])]
        o.write(json.dumps([k,r])+'\n'); o.flush()
    print(part,'done'); sys.exit()
N={}; [N.update(json.loads(l) for l in open(f)) for f in glob.glob(F+'/before_*.jsonl')]; K=[k for k in PICK if k in N]; g=np.random.default_rng(0); PP,NN={},{}
for k in K: G.moment(A.vs(k)); p,n=A.labels(k); PP[k]=[(G.box(b,z),r,o) for b,z,r,o in p]; NN[k]=[G.box(b,z) for b,z in n]
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(iou(x[1],a[1])<.5 for a in R): R.append(x)
    return R
def truth(k,b):
    v=max([near(b,q[0],T) for q in PP[k]],default=0); return 1 if v>=.3 else None if v>.1 or any(inside(b,[n[0]-T,n[1],n[2]+T,n[3]])>.5 for n in NN[k]) else 0
src=lambda m,k:[(q,b) for q,c,*b in (N[k][m] if m in('french','open') else A.D[m][k]) if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW]
def joined(ds):
    tab={m:np.array(sorted(q for k in K for q,b in slim(src(m,k)) if truth(k,b)==0)) for m in ds}
    return {k:slim([(1/(1+10*((len(tab[m])-np.searchsorted(tab[m],q,'left'))+.5)/len(K))+1e-4*q,b) for m in ds for q,b in src(m,k)]) for k in K}
def count(FD):
    P,Q=[],[]
    for k in K:
        X=sorted(FD[k],key=lambda x:-x[0]); L=PP[k]; used,ug,st=set(),set(),[0.]*len(L)
        for o,_,i,j in sorted(((near(x[1],q[0],T),x[0],i,j) for i,q in enumerate(L) for j,x in enumerate(X)),key=lambda t:(-t[0],-t[1])):
            if o<.3: break
            if i not in ug and j not in used: ug.add(i); used.add(j); st[i]=X[j][0]
        Q+=[(x[0],k) for j,x in enumerate(X) if j not in used and truth(k,x[1])==0 and not any(iou(x[1],X[i][1])>.3 for i in range(j))]
        P+=[(k,q[1],v) for q,v in zip(L,st) if q[0][0]>0 and q[0][2]<TW and q[0][1]>0 and q[0][3]<TH and q[1]<=130 and q[2]==0]
    t=sorted((q for q,_ in Q),reverse=True)[int(.1*len(K))]; return np.array([p[2]>t for p in P]),P
B=[(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]; rec=sorted({k[:19] for k in K}); ix={r:i for i,r in enumerate(rec)}; W=[np.bincount(g.integers(0,len(rec),len(rec)),minlength=len(rec)) for _ in range(3000)]; Z={}; R=dict(pictures=len(K),recordings=len(rec))
for n,ds in dict(pair=['old','rain'],old=['old'],rain=['rain'],open=['open'],french=['french'],pair_french=['old','rain','french'],pair_open=['old','rain','open']).items():
    Z[n],P=count(joined(ds)); r=np.array([p[1] for p in P]); I=np.array([ix[p[0][:19]] for p in P]); R[n]={}
    for a,b in B:
        m=(r>=a)&(r<b); d=(Z[n]*1.-Z['pair'])[m]; i=I[m]; v=[(d*w[i]).sum()/max(w[i].sum(),1)*100 for w in W]; R[n][f'{a}-{b}']=[round(100*float(Z[n][m].mean()),1),int(m.sum())]+[round(float(q),1) for q in(d.mean()*100,*np.percentile(v,[2.5,97.5]))]
    print(n,{k:v if n!='pair' else v[:2] for k,v in R[n].items()})
json.dump(R,open(F+'/taught_before.json','w'),indent=1)
