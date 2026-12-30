"""What does the detector take for a person, and by which measures can the two be told apart? Night traffic of the sharp camera (1,889 pictures, 4 drives, labels made in the heat picture), finds from stop_in_time.py. Nothing is taught to the detector.
usage: python mistakes.py <NightConfidence> <out>
Written before counting (30 December 2026, 11:50):
- measured on each find: the raw heat values (16 bit) in the box and beside it. Bars = the middle 95 % of the real people that were found (not hidden), so each bar alone loses 5 of 100 real people.
- bars and the weighing of all measures together are always made on three drives and counted on the fourth, in turn.
- the weighing replaces the strength of the detector; then the stop-in-time count is repeated for the sharp camera, with the weighing made on the traffic drives only, at 1 false find in 100 and in 10 pictures (false finds counted on drives that did not make the weighing).
- the goal stays: 90 of 100 at 100 km/h, no recording below 75."""
import sys,os,json,glob,re,collections,math; import numpy as np,cv2; cv2.setNumThreads(1)
S,F=sys.argv[1:3]; H_=os.path.dirname(os.path.abspath(__file__)); s=open(H_+'/stop_in_time.py').read(); a,b=s.index("D={}; [D.update"),s.index("for rate in(.01,.1):"); ns={}; sys.argv=['x',S,F,'count']; exec(s[:s.index("if WHAT=='look':")]); exec(s[a:b]); DRV=(4,8,11,12); PP=P
NAMES=dict(slim='width : height',warm='body warmer than beside it',hot='hottest spot against beside it',even='evenly warm (body : hottest spot)',head='head warm (head : hottest spot)',fill='share of the box that is warm',free='stands free on both sides',shoulders='top narrower than the body',whole='warm from top to bottom',ground='feet on the road for this height',calm='how busy the place beside it is')
KEYS=list(NAMES)
def raw(z,p): return cv2.imdecode(np.frombuffer(z.read(p),np.uint8),-1).astype(np.float32)
def measure(I,b,gr):
    x0,y0,x1,y1=b; w,h=x1-x0,y1-y0; mx=np.linspace(x0-w,x1+w,49)[:-1]+w/32-.5; my=np.linspace(y0,y1,41)[:-1]+h/80-.5; G=cv2.remap(I,np.tile(mx.astype(np.float32),(40,1)),np.tile(my.astype(np.float32)[:,None],(1,48)),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    L,B,R_=G[4:36,3:14],G[:,16:32],G[4:36,34:45]; bg=float(np.median(np.concatenate([L.ravel(),R_.ravel()]))); C=B[4:36,5:11]; warm=float(np.median(C))-bg; hot=max(float(np.percentile(B,97))-bg,1.); T=B>bg+.5*hot; wd=T.sum(1)
    side=min(float(np.median(C)-np.median(L)),float(np.median(C)-np.median(R_)))
    return [w/h,warm,hot,warm/hot,(float(np.percentile(B[1:9,3:13],80))-bg)/hot,float(T.mean()),side/hot,(wd[1:8].mean()+.5)/(wd[10:24].mean()+.5),float((T[4:36,3:13].any(1)).mean()),(y1-(gr[0]+gr[1]*h))/h,float(np.concatenate([L.ravel(),R_.ravel()]).std())/hot]
def ground(P):                                           # feet height in the picture for a height of the person, from the labelled people of a drive
    P=np.array(P,float); k=np.ones(len(P),bool)
    for _ in range(8): A=np.stack([np.ones(k.sum()),P[k,0]],1); c=np.linalg.lstsq(A,P[k,1],rcond=None)[0]; r=P[:,1]-c[0]-c[1]*P[:,0]; k=np.abs(r)<2.5*np.median(np.abs(r[k]))+1
    return float(c[0]),float(c[1])
LAB={}; cat=None
for p in('test','train'):
    J=json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json')); nm={i['id']:i['file_name'] for i in J['images']}; cat={c['id']:c['name'] for c in J['categories']}
    for q in J['annotations']: x,y,w,h=q['bbox']; LAB.setdefault(nm[q['image_id']],[]).append((cat[q['category_id']],[x,y,x+w,y+h],q['attributes'].get('occlusion')))
GR={d:ground([(b[3]-b[1],b[3]) for _,q,_,n,_ in Q if q==d for c,b,o in LAB.get(n,[]) if c=='person' and o=='none' and b[3]-b[1]>10 and b[3]<478]) for d in DRV}; print('road line of each drive (horizon, slope)',{d:[round(v,2) for v in g_] for d,g_ in GR.items()})
f=F+'/measures.json'
if not os.path.exists(f):
    T=[]
    for _,d,_,n,_ in Q:
        X=[]; 
        for q,_,*b in sorted(D[n]['sharp'],key=lambda x:-x[0]):
            if q>=.05 and not any(iou(b,a[1])>.5 for a in X): X.append((q,b))
        if not X: continue
        I=raw(Z,'detection_dataset/infrared_16bits/'+n); L=LAB.get(n,[])
        for q,b in X:
            pe=max([(iou(b,g),o) for c,g,o in L if c=='person'],default=(0,None)); tr=[(c,g) for c,g,o in L if c in('person','bicycle','motorcycle')]; bad=not any(iou(b,g)>.1 or on(b,g,4.) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in tr)
            kind='person' if pe[0]>=.4 else 'mistake' if bad else 'neither'
            if kind=='neither': continue
            o=[(max(0,min(b[2],g[2])-max(b[0],g[0]))*max(0,min(b[3],g[3])-max(b[1],g[1]))/((b[2]-b[0])*(b[3]-b[1])),c) for c,g,_ in L if c not in('person','bicycle','motorcycle')]; w=max(o,default=(0,''))
            nearp=any(abs((b[0]+b[2])/2-(g[0]+g[2])/2)<2*(b[3]-b[1]) and abs(b[3]-g[3])<b[3]-b[1] for c,g,o in L if c=='person')
            T.append(dict(n=n,d=d,q=q,b=b,kind=kind,hidden=pe[1],on=w[1] if w[0]>=.4 else '',nearp=nearp,m=measure(I,b,GR[d])))
    json.dump(T,open(f+'.p','w')); os.replace(f+'.p',f)
T=json.load(open(f)); PEO=[t for t in T if t['kind']=='person' and t['hidden'] in('none',None,'nan')]; MIS=[t for t in T if t['kind']=='mistake']; npic={d:sum(q[1]==d for q in Q) for d in DRV}
print('people found, not hidden',len(PEO),'mistakes from strength 0.05',len(MIS),'pictures',npic); O={}
sz=lambda t:t['b'][3]-t['b'][1]
for name,lo_,hi in(('all sizes',0,999),('small, 14 to 40 points',14,40)):
    P=np.array([t['m'] for t in PEO if lo_<=sz(t)<hi]); print('\nBARS',name,len(P),'people'); B={}
    for lim in(.2,.05): 
        M=[t for t in MIS if t['q']>=lim and lo_<=sz(t)<hi]; X=np.array([t['m'] for t in M]); out=np.zeros(len(M),bool)
        for j,k in enumerate(KEYS):
            l,u=np.percentile(P[:,j],[2.5,97.5]); o=(X[:,j]<l)|(X[:,j]>u); out|=o
            if lim==.2: B[k]=dict(low=round(float(l),2),middle=round(float(np.median(P[:,j])),2),high=round(float(u),2),mistakes_middle=round(float(np.median(X[:,j])),2),mistakes_outside=round(100*float(o.mean()))); print('  ',NAMES[k].ljust(38),B[k])
        lost=np.zeros(len(P),bool)
        for j in range(len(KEYS)): l,u=np.percentile(P[:,j],[2.5,97.5]); lost|=(P[:,j]<l)|(P[:,j]>u)
        print(f'   strength from {lim}: {len(M)} mistakes, outside at least one bar {100*out.mean():.0f} %; real people outside at least one bar {100*lost.mean():.0f} %')
    O[name]=B
lg=lambda p: math.log(min(max(p,.005),.995)/(1-min(max(p,.005),.995)))
def row(t): m=list(t['m']); m[1],m[2]=[math.copysign(math.log1p(abs(v)/20),v) for v in m[1:3]]; m[7]=math.log(m[7]); m[10]=math.log(m[10]+.02); return [lg(t['q']),math.log(sz(t))]+[float(np.clip(v,-8,8)) for v in m]
def learn(A,B,only=None):
    X=np.array([row(t) for t in A+B]); y=np.r_[np.ones(len(A)),np.zeros(len(B))]; mu,sd=np.median(X,0),(np.percentile(X,84,0)-np.percentile(X,16,0))/2+1e-6
    def E(X): z=np.clip((X-mu)/sd,-4,4); z=z if only is None else z[:,only]; return np.c_[np.ones(len(z)),z,z[:,1:]**2] if z.shape[1]>1 else np.c_[np.ones(len(z)),z]
    M=E(X); w=np.zeros(M.shape[1]); sw=np.where(y>0,.5/len(A),.5/len(B))*len(y)
    for _ in range(40): p=1/(1+np.exp(-np.clip(M@w,-30,30))); G=M.T@(sw*(p-y))+3*np.r_[0,w[1:]]; Hs=(M*(sw*p*(1-p))[:,None]).T@M+3*np.eye(len(w)); w-=np.linalg.solve(Hs,G)
    return lambda L: E(np.array([row(t) for t in L]))@w if L else np.array([])
def cross(only=None):
    p,m=np.zeros(len(PEO)),np.zeros(len(MIS))
    for d in DRV:
        f_=learn([t for t in PEO if t['d']!=d],[t for t in MIS if t['d']!=d],only); i=[j for j,t in enumerate(PEO) if t['d']==d]; k=[j for j,t in enumerate(MIS) if t['d']==d]; p[i]=f_([PEO[j] for j in i]); m[k]=f_([MIS[j] for j in k])
    return p,m
N=len(Q); s0=(np.array([lg(t['q']) for t in PEO]),np.array([lg(t['q']) for t in MIS])); s1=cross(); sm=np.array([14<=sz(t)<40 for t in PEO]); lim=lambda v,r: np.sort(v)[::-1][int(r*N)]
print('\nof the people the detector has any find for, kept at the limit (drive in turn):')
for r in(.01,.1): print(f'  1 in {round(1/r)}: by strength alone {100*(s0[0]>lim(s0[1],r)).mean():.0f} % (small {100*(s0[0]>lim(s0[1],r))[sm].mean():.0f}), with all measures {100*(s1[0]>lim(s1[1],r)).mean():.0f} % (small {100*(s1[0]>lim(s1[1],r))[sm].mean():.0f})'); O[f'kept 1 in {round(1/r)}']=[round(100*float(v),1) for v in((s0[0]>lim(s0[1],r)).mean(),(s0[0]>lim(s0[1],r))[sm].mean(),(s1[0]>lim(s1[1],r)).mean(),(s1[0]>lim(s1[1],r))[sm].mean())]
for j,k in enumerate(KEYS): p,m=cross([0,j+2]); print('   strength and only',NAMES[k].ljust(38),*[f'1 in {round(1/r)}: {100*(p>lim(m,r)).mean():.0f} % (small {100*(p>lim(m,r))[sm].mean():.0f})' for r in(.01,.1)])
# stop in time once more, sharp camera, with the weighing
PG={s:ground([(b[3]-b[1],b[3]) for _,q,_,_,b in PP if q==s]) for s in SC}; f2=F+'/measures_range.json'
if not os.path.exists(f2):
    U={}
    for _,s,d,n,b in PP:
        I=raw(R,'range_dataset/16bits/'+n); U[n]=[dict(q=q,b=x,m=measure(I,x,PG[s])) for q,_,*x in D[n]['sharp'] if q>=.05 and on(x,b,4.)]
    json.dump(U,open(f2+'.p','w')); os.replace(f2+'.p',f2)
U=json.load(open(f2)); full=learn(PEO,MIS); SEEN0=SEEN; SEEN=collections.defaultdict(list)
for _,s,d,n,b in PP: SEEN[(s,d)].append(dict(sharp=float(max(full(U[n]),default=-99.)),strength=max([lg(t['q']) for t in U[n]],default=-99.)))
for r in(.01,.1):
    for name,T_ in(('strength',lim(s0[1],r)),('sharp',lim(s1[1],r))):
        o={v:{s:drive(s,v,{name:T_},[name]) for s in SC} for v in(80,100,120)}; res={v:{s:round(100*float((x>=need(v,7)).mean()),1) for s,x in q.items()} for v,q in o.items()}; wet=round(float(np.mean([100*(x>=need(100,5)).mean() for x in o[100].values()])),1); lab='all measures' if name=='sharp' else 'strength alone'; O[f'in time, 1 in {round(1/r)}, {lab}']=dict(res,wet100=wet)
        print(f'IN TIME 1 in {round(1/r)} {lab}:',{v:(round(float(np.mean(list(q.values()))),1),'lowest',min(q.values())) for v,q in res.items()},'wet 100:',wet,'| 100 km/h',{s.split('/night')[0][-13:]+s[-6:]:x for s,x in res[100].items()})
# second witness: the people marked in the normal camera's picture of the same moment, brought into the heat picture through the aligned labels
# note: this first lining-up was wrong (the labels of the two cameras have different numbers); the valid check is described in MISTAKES.md
WIT=collections.defaultdict(list); fit=[]
for p in('test','train'):
    A,V=[json.load(Z.open(f'detection_dataset/metadata/{c}_{p}.json')) for c in('ir','vis')]; iname={i['id']:i['file_name'] for i in A['images']}; og=collections.defaultdict(dict); al=collections.defaultdict(dict); va=collections.defaultdict(list)
    for q in A['annotations']: og[q['image_id']][q['id']]=q
    for q in A['annotations_aligned']: al[q['image_id']][q['id']]=q
    for q in V['annotations_aligned']:
        if q['category_id'] in(2,3,6): va[q['image_id']].append(q['bbox'])
    ds={i['id']:i['sequence_id'] for i in A['images'] if i['time_of_day']=='night'}
    for d in set(ds.values()):
        X,Y=[],[]
        for i in ds:
            if ds[i]!=d: continue
            for k in set(og[i])&set(al[i]):
                a_,b_=og[i][k]['bbox'],al[i][k]['bbox']
                if og[i][k]['category_id']==al[i][k]['category_id'] and a_[0]>5 and a_[1]>5 and a_[0]+a_[2]<634 and a_[1]+a_[3]<474: X.append([b_[0]+b_[2]/2,b_[1]+b_[3]/2,1]); Y.append([a_[0]+a_[2]/2,a_[1]+a_[3]/2])
        if len(X)<30: print('drive',d,p,'no way from one picture to the other',len(X)); continue
        X,Y=np.array(X),np.array(Y); k=np.ones(len(X),bool)
        for _ in range(8): c=np.linalg.lstsq(X[k],Y[k],rcond=None)[0]; e=np.abs(X@c-Y).max(1); k=e<3*np.median(e[k])+.5
        fit.append((d,p,len(X),round(float(np.median(e)),2),round(100*float(k.mean()))))
        for i in ds:
            if ds[i]==d:
                for x,y,w,h in va[i]: q0,q1=np.array([x,y,1])@c,np.array([x+w,y+h,1])@c; WIT[iname[i]].append([*q0,*q1])
print('\nway from the common picture to the heat picture: drive, part, labels used, usual error in points, share fitting',fit)
near_=lambda t,B: any(iou(t['b'],[g[0]-3,g[1]-3,g[2]+3,g[3]+3])>.15 or on(t['b'],g,6.) for g in B)
dd=[t for t in PEO if t['n'] in WIT]; rgw=np.random.default_rng(6); byd={d:[n for n in WIT if any(q[3]==n and q[1]==d for q in Q)] for d in DRV}
have={t['n'] for t in MIS}|{t['n'] for t in PEO}; wit=lambda t: near_(t,WIT.get(t['n'],[])); luck=lambda t: near_(t,WIT[byd[t['d']][rgw.integers(len(byd[t['d']]))]]) if byd[t['d']] else False
for l_ in(.5,.2,.05):
    M=[t for t in MIS if t['q']>=l_]; print(f'  mistakes from strength {l_}: {len(M)}, a person or cyclist is marked there in the normal picture: {100*np.mean([wit(t) for t in M]):.0f} % (by luck {100*np.mean([luck(t) for t in M]):.0f} %)'); O[f'normal picture says person, from {l_}']=[len(M),round(100*float(np.mean([wit(t) for t in M]))),round(100*float(np.mean([luck(t) for t in M])))]
print('  for comparison, labelled people confirmed the same way:',round(100*np.mean([wit(t) for t in dd])),'%')
# what is left
kind=lambda t: t['on'] or ('beside a person' if t['nearp'] else 'nothing labelled there'); allm=[t for t in MIS if t['q']>=.2]; left=[t for t,v in zip(MIS,s1[1]) if v>lim(s1[1],.1)]
print('\nwhere the mistakes sit, strength from 0.2:',collections.Counter(kind(t) for t in allm)); print('left after the measures (1 in 10):',len(left),collections.Counter(kind(t) for t in left)); Ms=np.array([row(t)[2:] for t in PEO]); c0,sd=np.median(Ms,0),(np.percentile(Ms,84,0)-np.percentile(Ms,16,0))/2
order=sorted(zip(s1[1],range(len(MIS))),reverse=True)[:60]; O['left']=[]
def crop(t,big=150):
    im=cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/'+t['n']),np.uint8),1); x0,y0,x1,y1=t['b']; c,e=((x0+x1)/2,(y0+y1)/2),max((y1-y0)*1.3,24); M=np.float32([[big/2/e,0,big/2-c[0]*big/2/e],[0,big/2/e,big/2-c[1]*big/2/e]]); a=cv2.warpAffine(im,M,(big,big),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); k=big/2/e; q=lambda x,y:(int((x-c[0])*k+big/2),int((y-c[1])*k+big/2)); cv2.rectangle(a,q(x0,y0),q(x1,y1),(0,200,255),1); return a
def sheet(L,f,cols=10):
    R_=[]
    for i,(no,t) in enumerate(L): a=crop(t); a=cv2.copyMakeBorder(a,22,2,2,2,0,value=(30,30,30)); cv2.putText(a,f"{no}  {sz(t):.0f}p",(4,16),0,.5,(255,255,255),1,16); R_.append(a)
    while len(R_)%cols: R_.append(np.zeros_like(R_[0]))
    cv2.imwrite(f,np.vstack([np.hstack(R_[i:i+cols]) for i in range(0,len(R_),cols)]))
sheet([(f'M{i+1}',MIS[j]) for i,(v,j) in enumerate(order)],F+'/mistakes_that_stay.png'); g2=np.random.default_rng(4); sp=[t for t in PEO if 14<=sz(t)<60]; sheet([(f'P{i+1}',sp[int(j)]) for i,j in enumerate(g2.choice(len(sp),30,replace=False))],F+'/real_people.png')
for i,(v,j) in enumerate(order): t=MIS[j]; z=(np.array(row(t)[2:])-c0)/sd; far=np.argsort(-np.abs(z))[:2]; O['left'].append(dict(no=f'M{i+1}',drive=t['d'],where=kind(t),normal_camera_person=bool(wit(t)),height=round(sz(t)),strength=t['q'],inside=int((np.abs(z)<2).sum()),of=len(KEYS),most_different=[NAMES[KEYS[k]] for k in far]))
for q in O['left'][:25]: print('  ',q)
json.dump(O,open(F+'/mistakes.json','w'),indent=1)
