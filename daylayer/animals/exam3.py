"""the exam of RULES3.md. usage: python exam3.py animal16.onnx second.onnx live_detections_folder polish_repo out.json parts"""
import sys,os,glob,json,time; A=sys.argv[:]; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; SHARE,ONE=os.environ.get('SHARE','.35'),'.25'      # share of the second look
sys.argv=['exam2.py',A[1],A[2],SHARE,ONE,'/tmp/none.json','']; import exam2 as E; FLAT=os.environ.get('FLAT','')=='1'      # the rule of flat.py
import numpy as np,cv2; from brain import Drive,Joined,GROUND; from animals import Animals,Light; from way import Way; from compose import paste; from evidence import tracks
OUT,PARTS=A[5],A[6]; R=json.load(open(OUT)) if os.path.exists(OUT) else {}; save=lambda: json.dump(R,open(OUT,'w'),default=float)
DR=[Drive(d) for r in('/home/claude/lv/drives','/home/claude/et/drives') for d in sorted(glob.glob(r+'/*')) if os.path.isdir(d)]
def drive(d,DET,add=None,F=None):
    """one drive through the live program. F: what the system says about people without the animal, computed once"""
    J=Joined(d) if F is None else None; X=[] if F is None else F; An,W,L=Animals(d,float(ONE)),Way(),{}; out=[]
    for k in range(d.n):
        th=cv2.imread(d.file('thermal',k),0); b=None
        if add: f=th.astype(np.float32); b=add(k,f); th=np.clip(f,0,255).astype(np.uint8)
        if F is None: r=d.radar(k); X.append((r,J.step(k,th,{n:DET[n][f'{d.name}/{k}'] for n in DET},r),E.look(th,.05)))
        a=E.look(th,.05) if b is not None else X[k][2]; W.car(d.t[k],d.pose[k]); S=An.step(k,[(s,0,*bb) for s,*bb in a],*X[k][:2],DET['cam'][f'{d.name}/{k}'],th=th if FLAT else None); o=[]
        for p in S:
            l=L.setdefault(p['id'],Light()); on=l.step(W,np.array(p['X'][:2],float),True,p['stands'])
            if on: o.append((p['id'],float(np.linalg.norm(p['X'])),float(l.T),p['a']['b'] if p['a'] else None))
        out.append((k,b,o))
    return out,X
if '1' in PARTS:
    DET={n:json.load(open(f'{A[3]}/{n}.json')) for n in('old','rain','cam')}; base={}; R['false']=[]; sec=0
    for d in DR:
        o,base[d.name]=drive(d,DET); sec+=float(d.t[-1]); ids={}
        for k,_,l in o:
            for i,m,T,b in l: ids.setdefault(i,[]).append((k,round(m,1),b and [round(v) for v in b]))
        R['false'].append(dict(drive=d.name,seconds=float(d.t[-1]),lights=ids)); print(d.name,'false animal lights',len(ids),{i:(v[0],len(v)) for i,v in ids.items()},flush=True)
    print('PART 2, ten drives in the live program: false animal lights',sum(len(q['lights']) for q in R['false']),'in',round(sec),'s',flush=True); save()
    S_=sys.argv; sys.argv=['x',A[1],'.7','/x','/x','/x',A[4],'x','x','/tmp/none.json','']; import exam as E1; PL=[('polish '+k,h,m,None) for k,h,m in E1.polish()]; sys.argv=S_; from mix import Real,BIG,TALL; q=Real(E.P+'nz',parts=('exam',)); NZ=[(k,h,m,TALL[k]) for k,h,m,p in q.cut if k in BIG and p>=14]; g=np.random.default_rng(int(os.environ.get('SEED','66'))); import collections; print('animals: Polish',len(PL),'New Zealand exam places',collections.Counter(c[0] for c in NZ),flush=True); kinds=sorted({c[0] for c in NZ}); D=[]; n=0; save()
    while len(D)<60 and n<200:
        d=DR[n%len(DR)]; c=[PL[g.integers(len(PL))]] if n//len(DR)%2 else [z for z in NZ if z[0]==kinds[g.integers(len(kinds))]] or NZ; kind,h_,M,tr=c[g.integers(len(c))]; n+=1; P=np.array([p[:3,3] for p in d.pose]); a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1))]
        if a[-1]<8: continue
        s=g.uniform(min(35,a[-1]*.6),max(a[-1],36)); i=min(int(np.searchsorted(a,s)),d.n-1); h=P[min(i+3,d.n-1),:2]-P[max(i-3,0),:2]; h/=max(np.linalg.norm(h),1e-6); p=P[i,:2]+h*max(s-a[-1],0); e=g.uniform(2.5,8)*g.choice([-1,1]); up=(d.pose[i]@np.array([0,0,GROUND,1.]))[2]; X=np.array([p[0]-h[1]*e,p[1]+h[0]*e,up]); tall=g.uniform(*tr) if tr else g.uniform(.65,.95) if 'boar' in kind else g.uniform(.9,1.4); con=g.uniform(25,65); fl=g.random()<.5; gg=np.random.default_rng(n); seen={}
        def add(k,f):
            q=(np.linalg.inv(d.pose[k])@np.append(X,1))[:3]
            if q[0]<4 or q[0]>90: return None
            u,v,z=d.proj(q); b=paste(f,h_,M,u,v,d.Kt[1,1]*tall/z,con,gg,flip=fl,blur=.6)
            if b is not None: seen[k]=float(np.hypot(*q[:2]))
            return b
        o,_=drive(d,DET,add,base[d.name])
        if not seen: continue
        hit=[(seen[k],T) for k,b,l in o if b is not None for i_,m,T,bb in l if bb and E.near((0,*bb),b)]; v=float(np.median([d.speed(k) for k in seen])); r=dict(drive=d.name,kind=kind,beside=float(e),tall=float(tall),warm=float(con),speed=v,start=max(seen.values()),nearest=min(seen.values()),pictures=len(seen),first=hit[0][0] if hit else None,left=hit[0][1] if hit else None); D.append(r); R['animals']=D; save(); print(f"{len(D)} {d.name[-14:]} {kind} {e:+.1f} m beside, {v*3.6:.0f} km/h, in the picture from {r['start']:.0f} to {r['nearest']:.0f} m: light at",f"{r['first']:.0f} m, {r['left']:.1f} s left" if hit else 'NEVER',flush=True)
    c=[q for q in D if q['nearest']<30]; print('PART 1: came nearer than 30 m',len(c),'light for',sum(q['first'] is not None for q in c),f"= {np.mean([q['first'] is not None for q in c]):.3f}",'with 1.5 s or more left',f"{np.mean([(q['left'] or 0)>=1.5 for q in c]):.3f}",'median first light',np.median([q['first'] for q in c if q['first']]),flush=True)
if '2' in PARTS:
    K=R.get('kaist',{})
    for v in('set03/V000','set03/V001','set04/V000','set04/V001','set05'):
        if v in K: continue
        F=sorted(glob.glob(f'/home/claude/k2/img/{v}/lwir/*')); run=[[q for q in E.look(cv2.imread(f,0),.05) if q[4]>215] for f in F]; W=640/480; s=[[(q[0],*(float(z)/W for z in q[1:5])) for q in r] for r in run]; t=[t for t in tracks(s) if t['on']]; K[v]=dict(n=len(F),lights=[dict(file=F[u['on'][0]],n=len(u['on']),box=[float(z)*W for z in u['box'][max(b for b in u['box'] if b<=u['on'][0])]]) for u in t],run=[[list(map(float,q)) for q in r] for r in run]); R['kaist']=K; save(); print('PART 2, KAIST',v,len(F),'pictures, places with enough evidence',len(t),flush=True)
if '3' in PARTS:
    V=np.load(E.P+'w/vid.npy'); B=json.load(open(E.P+'w/vid.json')); X=[]
    for im,(i,bb) in zip(V,B):
        if bb: D_=E.look(im,.05); X+=[dict(i=i,h=b[3]-b[1],q=max([e[0] for e in D_ if E.iou(e[1:],b)>.25] or [0])) for b in bb]
    R['illinois']=X; save(); print('PART 3, deer from a moving car:',sum(x['q']>=float(ONE) for x in X),'of',len(X),f"= {np.mean([x['q']>=float(ONE) for x in X]):.3f}",flush=True)
