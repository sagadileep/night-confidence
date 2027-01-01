
"""Heat camera against normal camera on the same night pictures, by RULES.md"""
import os,sys,json,math,zipfile,collections; import numpy as np
H=os.environ['HERE']; NR=H+'/../night_run'; FP=H+'/../far_people_run'; sys.path.insert(0,NR); import teach_night as T
src=open(NR+'/rides_count.py').read(); lo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99))); exec(src[src.index('def slim'):src.index('S={n:rd(')])
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n')); Z=zipfile.ZipFile(H+'/../lynred/LYNRED_multimodal_detection_V2.zip')
G={'heat':{},'normal':{}}; SEQ={}
for p in('test','train'):
    A,V=[json.load(Z.open(f'detection_dataset/metadata/{c}_{p}.json')) for c in('ir','vis')]; I={i['id']:i for i in A['images'] if i['time_of_day']=='night'}; vf={i['file_name']:i['id'] for i in V['images']}; v2={vf[i['visible_image']]:i['file_name'] for i in I.values()}
    for i in I.values(): SEQ[i['file_name']]=i['sequence_id']; G['heat'][i['file_name']]=[]; G['normal'][i['file_name']]=[]
    for J,c,nm in((A,'heat',{k:i['file_name'] for k,i in I.items()}),(V,'normal',v2)):
        for a in J['annotations']:
            if a['image_id'] in nm and a['category_id'] in(2,3,6): x,y,w,h=a['bbox']; G[c][nm[a['image_id']]].append((a['category_id'],[x,y,x+w,y+h]))
K=sorted(SEQ); ppl={c:{k:[b for q,b in G[c][k] if q==2] for k in K} for c in G}; print('pictures',len(K),'labelled people: heat',sum(map(len,ppl['heat'].values())),'normal',sum(map(len,ppl['normal'].values())))
def mix(D,names):
    global NAMES
    NAMES=names; return {k:join(D,k)[0] for k in K}
h={n:rd(f'{FP}/results/look_{n}_1280.jsonl') for n in('old','all2','med1')}; c={n:rd(f'{H}/results/cam_{n}.jsonl') for n in('l','x','night')}; assert all(len(v)==len(K) for v in c.values())
DET={'ours, heat':('heat',mix(h,('old','all2','med1'))),'normal l':('normal',c['l']),'normal x':('normal',c['x']),'normal night-taught':('normal',c['night']),'normal, three joined':('normal',mix(c,('l','x','night')))}
def nms(F):
    O=[]
    for q,*b in sorted(F,reverse=True):
        if not any(T.iou(b,a[1:])>.5 for a in O): O.append((q,*b))
    return O
def hit(b,g): return T.iou(b,g)>.1 or T.on(b,g)
R={}
for n,(cam,D) in DET.items():
    fa=[]; got={}
    for k in K:
        F=nms(D[k])
        for q,*b in F:
            if not any(hit(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G[cam][k]): fa.append((q,k))
        # every find may serve one person only, strongest first
        L=ppl[cam][k]; s=[0.]*len(L)
        for q,*b in F:
            o=[(T.iou(b,g),j) for j,g in enumerate(L) if s[j]==0 and hit(b,g)]
            if o: s[max(o)[1]]=q
        got[k]=s
    R[n]=dict(cam=cam,fa=sorted(fa,reverse=True),got=got)
def lim(n,r,F=None): f=F if F is not None else R[n]['fa']; i=int(r*len(K)); return f[i][0] if len(f)>i else 0.
# the same people in both pictures: way from one picture to the other for each drive, from the labels themselves
both={c:{k:[] for k in K} for c in G}; 
for s in sorted(set(SEQ.values())):
    P=np.array([[.494,0,10],[0,.494,2.]]); ks=[k for k in K if SEQ[k]==s]
    for it in range(25):
        X,Y=[],[]; tol=max(40-3*it,9)
        for k in ks:
            A_,B_=ppl['normal'][k],ppl['heat'][k]
            if not A_ or not B_: continue
            a=np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2,1] for b in A_]); b=np.array([[(q[0]+q[2])/2,(q[1]+q[3])/2] for q in B_]); d=np.linalg.norm((a@P.T)[:,None]-b[None],axis=2); i,j=np.unravel_index(d.argmin(),d.shape) if len(A_)==1 or len(B_)==1 else (None,None)
            m=[(i,d[i].argmin()) for i in range(len(A_)) if d[i].min()<tol and d[:,d[i].argmin()].argmin()==i]
            for i,j in m:
                if .6<(B_[j][3]-B_[j][1])/(.494*(A_[i][3]-A_[i][1]))<1.6: X.append(a[i]); Y.append(b[j])
        X,Y=np.array(X),np.array(Y); P=np.linalg.lstsq(X,Y,rcond=None)[0].T
    e=np.linalg.norm(X@P.T-Y,axis=1); nv=sum(len(ppl['normal'][k]) for k in ks); print('drive',s,'normal',nv,'heat',sum(len(ppl['heat'][k]) for k in ks),'same people',len(X),'middle error %.1f points'%np.median(e),np.round(P,3).tolist())
    for k in ks:
        A_,B_=ppl['normal'][k],ppl['heat'][k]
        if not A_ or not B_: continue
        a=np.array([[(b[0]+b[2])/2,(b[1]+b[3])/2,1] for b in A_]); b=np.array([[(q[0]+q[2])/2,(q[1]+q[3])/2] for q in B_]); d=np.linalg.norm((a@P.T)[:,None]-b[None],axis=2)
        for i in range(len(A_)):
            j=d[i].argmin()
            if d[i,j]<12 and d[:,j].argmin()==i: both['normal'][k].append(i); both['heat'][k].append(j)
def found(n,t,only=None,ks=K): c=R[n]['cam']; v=[R[n]['got'][k][i]>t for k in ks for i in(only[c][k] if only else range(len(R[n]['got'][k])))]; return sum(v),len(v)
OUT={}
for r in(.01,.1):
    print('\n== false finds',r,'a picture')
    for n in R: t=lim(n,r); a,b=found(n,t),found(n,t,both); OUT[f'{n}|{r}']=dict(limit=t,own=100*a[0]/a[1],same=100*b[0]/b[1]); print(f'{n:22s} limit {t:.3f} own labels {100*a[0]/a[1]:.1f} of {a[1]} | same people {100*b[0]/b[1]:.1f} of {b[1]}')
best={r:max([n for n in R if n!='ours, heat'],key=lambda n:OUT[f'{n}|{r}']['own']) for r in(.01,.1)}; print('best normal',best)
# by size in the heat picture, same people
for r in(.01,.1):
    for a,b in((0,16),(16,25),(25,40),(40,70),(70,999)):
        o=[]
        for n in('ours, heat',best[r]):
            t=lim(n,r); c_=R[n]['cam']; v=[R[n]['got'][k][both[c_][k][q]]>t for k in K for q in range(len(both['heat'][k])) if a<=ppl['heat'][k][both['heat'][k][q]][3]-ppl['heat'][k][both['heat'][k][q]][1]<b]; o.append((round(100*np.mean(v)) if v else None,len(v)))
        print('size',a,b,'limit',r,'ours',o[0],'normal',o[1])
# drawn again in pieces of 20 pictures
pc=[K[i:i+20] for i in range(0,len(K),20)]; g=np.random.default_rng(0); W={r:{'own':[],'same':[]} for r in(.01,.1)}
pf={n:[sorted((q for q,k in R[n]['fa'] if k in set(p)),reverse=True) for p in pc] for n in R}
for _ in range(1000):
    u=g.integers(len(pc),size=len(pc)); ks=[k for i in u for k in pc[i]]
    for r in W:
        o={}
        for n in('ours, heat',best[r]):
            f=sorted((q for i in u for q in pf[n][i]),reverse=True); i=int(r*len(ks)); t=f[i] if len(f)>i else 0.
            for w,only in(('own',None),('same',both)): a=found(n,t,only,ks); o[n,w]=100*a[0]/a[1]
        for w in W[r]: W[r][w].append(o['ours, heat',w]-o[best[r],w])
for r in W:
    for w in W[r]: OUT[f'gain|{r}|{w}']=np.percentile(W[r][w],[5,50,95]).tolist(); print('gain',r,w,'5,50,95 %',np.round(OUT[f'gain|{r}|{w}'],1))
json.dump(dict(out=OUT,best={str(k):v for k,v in best.items()}),open(H+'/results/camera_count.json','w'),indent=1)
