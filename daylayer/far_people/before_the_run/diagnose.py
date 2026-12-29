"""before any teaching: where are far people lost, and what is possible at all? Only the LEARNING recordings of the Ulm nights (clear), never the exam ones.
step 1 (part of_parts): a second, enlarged look at the strip around the horizon with the same frozen detectors. step 2 (count): what is lost where.
usage: python diagnose.py <NightConfidence> <out folder> look part of_parts | count"""
import sys,os,json,glob; S,F,WHAT=sys.argv[1:4]; ARG=sys.argv; sys.path[:0]=[S+'/next_car/test',S+'/next_car/detectors',S+'/far_run/sharp']
import numpy as np,cv2; from fog import *; cv2.setNumThreads(1)
A=Data(S+'/next_car/fog_night',S+'/next_car/found',S+'/next_car/test'); G=Geometry(1358.2965922288406,299.3920365392365,269.0264200509444,-0.0002929198817877166,-0.001680135176267256,0.06050252092736131); T=G.side
LE=[k for k in A.keys if A.when[k]=='learn']; R_={}; [R_.setdefault(k[:19],[]).append(k) for k in LE]; PICK=[k for r in sorted(R_) for k in (R_[r] if len(R_[r])<=4 else [R_[r][int(i)] for i in np.linspace(0,len(R_[r])-1,4)])]
TILES=[(0,149,320,256),(160,149,320,256),(320,149,320,256)]          # x, y, width, height: 2.5 times as large in the detector
if WHAT=='look':
    part,of=int(ARG[4]),int(ARG[5]); sys.argv=['x','old',S,S,F]; from finds import prepare,boxes; from sharp_night import load; M={n:load(f'{S}/next_car/detectors/{n}.onnx') for n in('old','rain')}; f=f'{F}/zoom_{part}.jsonl'; done={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); o=open(f,'a')
    if part==0: print('detector input',M['old'].get_inputs()[0].shape,'pictures',len(PICK),flush=True)
    for k in PICK[part::of]:
        if k in done: continue
        P=A.thermal(k); r={}
        for m,net in M.items():
            i=net.get_inputs()[0]; H,W_=i.shape[2:]; r[m]=[]
            for x,y,w,h in TILES:
                X,g=prepare(cv2.cvtColor(P[y:y+h,x:x+w],8),H,W_)
                for q,c,*b in boxes(net.run(None,{i.name:X})[0],g,[0]):
                    if (b[0]<2 and x>0) or (b[2]>w-2 and x+w<640) or b[1]<2 or b[3]>h-2: continue      # cut by the edge of the strip: the whole picture sees it
                    r[m].append([q,c,round(b[0]+x,1),round(b[1]+y,1),round(b[2]+x,1),round(b[3]+y,1)])
        o.write(json.dumps([k,r])+'\n'); o.flush()
    print(part,'done'); sys.exit()
ZO={}; [ZO.update(json.loads(l) for l in open(f)) for f in glob.glob(F+'/zoom_*.jsonl')]; SM={}; [SM.update(json.loads(l) for l in open(f)) for f in glob.glob(F+'/small_*.jsonl')]; K=[k for k in PICK if k in ZO]; g=np.random.default_rng(0)
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(iou(x[1],a[1])<.5 for a in R): R.append(x)
    return R
PP,NN={},{}
for k in K: G.moment(A.vs(k)); p,n=A.labels(k); PP[k]=[(G.box(b,z),r,o) for b,z,r,o in p]; NN[k]=[G.box(b,z) for b,z in n]
def truth(k,b):
    v=max([near(b,q[0],T) for q in PP[k]],default=0); return 1 if v>=.3 else None if v>.1 or any(inside(b,[n[0]-T,n[1],n[2]+T,n[3]])>.5 for n in NN[k]) else 0
own=lambda src: {m:{k:[(q,b) for q,c,*b in src(m,k) if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW] for k in K} for m in('old','rain')}
SRC=dict(ours=own(lambda m,k:SM[k][m]),whole=own(lambda m,k:A.D[m][k]),zoom=own(lambda m,k:ZO[k][m]))
def rare(X):                                             # each detector and look: how rare is a find this strong where nobody is?
    O={k:[] for k in K}
    for D in X:
        t=np.array(sorted(q for k in K for q,b in slim(D[k]) if truth(k,b)==0))
        for k in K: O[k]+=[(1/(1+10*(len(t)-np.searchsorted(t,q,'left')+.5)/len(K))+1e-4*q,b) for q,b in D[k]]
    return {k:slim(v) for k,v in O.items()}
def count(FD):
    P,Q=[],[]
    for k in K:
        X=sorted(FD[k],key=lambda x:-x[0]); L=PP[k]; used,ug,st=set(),set(),[0.]*len(L)
        for o,_,i,j in sorted(((near(x[1],q[0],T),x[0],i,j) for i,q in enumerate(L) for j,x in enumerate(X)),key=lambda t:(-t[0],-t[1])):
            if o<.3: break
            if i not in ug and j not in used: ug.add(i); used.add(j); st[i]=X[j][0]
        Q+=[(x[0],k) for j,x in enumerate(X) if j not in used and truth(k,x[1])==0 and not any(iou(x[1],X[i][1])>.3 for i in range(j))]
        P+=[(k,q[1],v,q[2],q[0]) for q,v in zip(L,st) if q[0][0]>0 and q[0][2]<TW and q[0][1]>0 and q[0][3]<TH and q[1]<=130 and q[2]==0]
    return P,Q
B=[(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]; n=len(K); print('pictures',n,'recordings',len({k[:19] for k in K}),'people 60-100 m not hidden',sum(60<=q[1]<100 and q[2]==0 for k in K for q in PP[k])); keep={}
for name,X in dict(ours=['ours'],whole=['whole'],zoom=['zoom'],both=['whole','zoom']).items():
    P,Q=count(rare([SRC[s][m] for s in X for m in('old','rain')])); v=sorted((q for q,_ in Q),reverse=True); t=v[int(.1*n)]; keep[name]=(P,t); print(name.ljust(8),'found at 1 false in 10:',{f'{a}-{b}':round(100*float(np.mean([p[2]>t for p in P if a<=p[1]<b])),1) for a,b in B},'| found at any strength 60-100:',round(100*float(np.mean([p[2]>0 for p in P if 60<=p[1]<100])),1))
rec=sorted({k[:19] for k in K}); ix={r:i for i,r in enumerate(rec)}; d=[]
f=lambda nm: [(ix[p[0][:19]],p[2]>keep[nm][1]) for p in keep[nm][0] if 60<=p[1]<100]
a,b=f('whole'),f('both'); I=np.array([x for x,_ in a]); ya,yb=np.array([y for _,y in a]),np.array([y for _,y in b])
for _ in range(3000): w=np.bincount(g.integers(0,len(rec),len(rec)),minlength=len(rec))[I]; d.append(((yb*1.-ya)*w).sum()/max(w.sum(),1)*100)
print('second look minus first, 60-100 m, points',round((yb.mean()-ya.mean())*100,1),np.percentile(d,[2.5,97.5]).round(1))
# what is in the picture at the label's place? contrast against the surroundings, best place within the allowed side error; the same at places where nobody is
IM={}
def con(k,b):
    im=IM.setdefault(k,A.thermal(k).astype(np.float32)) if len(IM)<9999 else A.thermal(k).astype(np.float32); h=b[3]-b[1]; w=max(h*.35,3); y0,y1=int(round(b[1]+.08*h)),int(round(b[3]-.1*h)); best=0.
    for cx in np.arange((b[0]+b[2])/2-T,(b[0]+b[2])/2+T+1,2):
        x0,x1=int(round(cx-w/2)),int(round(cx+w/2)); p=im[max(y0,0):y1,max(x0,0):x1]; l,r=im[max(y0,0):y1,max(int(x0-w),0):max(x0-1,0)],im[max(y0,0):y1,x1+1:int(x1+w)]
        if p.size<6 or l.size<4 or r.size<4: continue
        s=min(p.mean()-l.mean(),p.mean()-r.mean())/np.sqrt((l.var()+r.var())/2+9); best=max(best,float(s))
    return best
C=[]; O=[]
for (k,r,v,o,b) in keep['both'][0]:
    if not 30<=r<130: continue
    C.append((r,con(k,b),v>keep['both'][1]))
    for _ in range(3):
        j=K[int(g.integers(len(K)))]
        if j[:19]==k[:19] or any(near(b,q[0],3*T)>.05 for q in PP[j]) or any(near(b,q,3*T)>.05 for q in NN[j]): continue
        O.append((r,con(j,b)))
C,O=np.array(C,float),np.array(O)
for a,b in((30,50),(60,80),(80,100),(100,130)):
    c,o=C[(C[:,0]>=a)&(C[:,0]<b)],O[(O[:,0]>=a)&(O[:,0]<b),1]; t=np.percentile(o,90); see=np.mean(c[:,1]>t); fr=(see-.1)/.9; print(f'{a}-{b} m: {len(c)} people; warmer than the surroundings than 90 % of empty places: {see*100:.0f} % (after taking luck off {fr*100:.0f} %); median contrast people {np.median(c[:,1]):.2f}, empty {np.median(o):.2f}; of these standing out, found {np.mean(c[c[:,1]>t,2])*100:.0f} %, of the others {np.mean(c[c[:,1]<=t,2])*100:.0f} %')
