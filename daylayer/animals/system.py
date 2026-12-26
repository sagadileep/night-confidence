"""animals in the whole live system: ten recorded drives as they are (every animal light is false), then with one real Polish deer or boar set in beside the road, 40 times.
usage: python system.py model.onnx strength live_folder further_folder detections_folder polish_repo out.json"""
import sys,os; A=sys.argv[:]; sys.argv=['x','1' if 0 else 'm',*A[2:3],A[3],A[4],'x',A[6],'x','x','/tmp/none.json','']; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.join(H,'..','live'),H]
import json,numpy as np,cv2,onnxruntime as rt; sys.argv[1]=A[1]; import exam as E; from brain import Joined,GROUND; from animals import Animals,Light; from way import Way; from compose import paste
TH=float(A[2]); DET={n:json.load(open(f'{A[5]}/{n}.json')) for n in ('old','rain','cam')}; g=np.random.default_rng(21); PL=E.polish(); R=dict(model=os.path.basename(A[1]),strength=TH,false=[],deer=[])
def drive(d,add=None,k0=0,F=None):
    """add: function(picture number, heat picture) -> box or None"""
    J,An,W,L=Joined(d),Animals(d,TH),Way(),{}; out=[]
    for k in range(k0,d.n):
        th=cv2.imread(d.file('thermal',k),0); b=None
        if add: f=th.astype(np.float32); b=add(k,f); th=np.clip(f,0,255).astype(np.uint8)
        q={n:DET[n][f'{d.name}/{k}'] for n in DET}; r=RAD[d.name][k]; x=J.step(k,th,q,r) if FULL else F[k]; F is None or FULL and F.__setitem__(k,x); a=E.look(th,TH*.5) if b is not None or add is None else []; W.car(d.t[k],d.pose[k]); S=An.step(k,[(s,0,*bb) for s,*bb in a],r,x,q['cam']); o=[]
        for p in S: l=L.setdefault(p['id'],Light()); 
        for p in S:
            if p['a']: o.append((p['id'],L[p['id']].step(W,np.array(p['X'][:2],float),True),float(np.linalg.norm(p['X'])),p['a']['b'],L[p['id']].T))
        out.append((k,b,o))
    return out
RAD={}; FULL=True; sec=0; base={}
for d in E.DR:
    RAD[d.name]=[d.radar(k) for k in range(d.n)]; F={}; O=drive(d,None,0,F); base[d.name]=F; sec+=float(d.t[-1]); ids={}
    for k,_,o in O:
        for i,l,m,b,T in o:
            if l: ids.setdefault(i,[]).append((k,round(m,1),[round(v) for v in b]))
    R['false'].append(dict(drive=d.name,seconds=float(d.t[-1]),lights=ids)); print(d.name,'false animal lights',len(ids),{i:(v[0],len(v)) for i,v in ids.items()},flush=True)
print('all',sum(len(q['lights']) for q in R['false']),'in',round(sec),'s',flush=True); FULL=False
for n in range(40):
    d=E.DR[n%len(E.DR)]; kind,H_,M=PL[(n*17+3)%len(PL)]
    P=np.array([p[:3,3] for p in d.pose]); a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1))]
    if a[-1]<8: continue
    s=g.uniform(min(35,a[-1]*.6),max(a[-1],36)); i=min(int(np.searchsorted(a,s)),d.n-1); h=P[min(i+3,d.n-1),:2]-P[max(i-3,0),:2]; h/=max(np.linalg.norm(h),1e-6); c=P[i,:2]+h*max(s-a[-1],0); e=g.uniform(2.5,8)*g.choice([-1,1]); W0=np.append(np.array([c[0]-h[1]*e,c[1]+h[0]*e]),0); up=(d.pose[i]@np.array([0,0,GROUND,1.]))[2]; X=np.array([W0[0],W0[1],up]); tall=g.uniform(.65,.95) if kind=='boar' else g.uniform(.9,1.4); con=g.uniform(25,65); fl=g.random()<.5; gg=np.random.default_rng(n); seen=[]
    def add(k,f):
        q=(np.linalg.inv(d.pose[k])@np.append(X,1))[:3]
        if q[0]<4 or q[0]>90: return None
        u,v,z=d.proj(q); b=paste(f,H_,M,u,v,d.Kt[1,1]*tall/z,con,gg,flip=fl,blur=.6); 
        if b is not None: seen.append((k,float(np.hypot(*q[:2]))))
        return b
    O=drive(d,add,0,base[d.name]); hit=[(k,dict(seen)[k],T) for k,b,o in O if b is not None for i,l,m,bb,T in o if l and E.iou(bb,b)>.2]
    if not seen: continue
    near=[q for q in seen if q[1]<60]; far=max(q[1] for q in seen); low=min(q[1] for q in seen); v=float(np.median([d.speed(k) for k,_ in seen])); R['deer'].append(dict(drive=d.name,kind=kind,beside=e,tall=tall,warm=con,speed=v,start=far,nearest=low,first=hit[0][1] if hit else None,left=hit[0][2] if hit else None)); q=R['deer'][-1]; print(f"{d.name[-14:]} {kind} {e:+.1f} m beside, {v*3.6:.0f} km/h, in the picture from {far:.0f} to {low:.0f} m: light at",f"{q['first']:.0f} m, {q['left']:.1f} s left" if hit else 'NEVER',flush=True)
json.dump(R,open(A[7],'w')); D=R['deer']; close=[q for q in D if q['nearest']<30]; print('came nearer than 30 m:',len(close),'light:',sum(q['first'] is not None for q in close),'  all:',len(D),'light',sum(q['first'] is not None for q in D),'median first light',np.median([q['first'] for q in D if q['first']]))
