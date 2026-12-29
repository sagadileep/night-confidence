"""second try, on a graphics card. usage: python teach2.py out_folder data_folder input_folder steps [start.pt]"""
import sys,os,glob,json,math,time,copy,numpy as np,cv2,torch; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live',H+'/../../carla_sim']; from types import SimpleNamespace
from mix import *; from steady import steady
OUT,DATA,INP,T=sys.argv[1:4]+[int(sys.argv[4])]; START=sys.argv[5] if len(sys.argv)>5 else ''; BS=int(os.environ.get('BS','32')); LR=float(os.environ.get('LR','1.2e-3')); DEV='cuda' if torch.cuda.is_available() else 'cpu'; BF=os.environ.get('BF','')=='1'      # the calmer number format, no overflow
SAFE=os.environ.get('SAFE','')=='1'      # cards without it (Colab T4): looks run in full precision, and a bite whose numbers overflow is done again in full precision
def unpack(n):
    if n in('roads','kept') and os.path.exists(f'{INP}/{n}2.npz'): return un(n)+[q for k in('2','3') if os.path.exists(f'{INP}/{n}{k}.npz') for q in un(n+k)]
    return un(n)
def stands(q):
    """feet below the horizon and 0.25 to 2.6 m tall there, for the heat camera of the drives"""
    v=q[4]-197.6; return v>-.4 and (v<15 or .25<(q[4]-q[2])*1.6/v<2.6)
def un(n):
    z=np.load(f'{INP}/{n}.npz'); e=np.cumsum(z['n']); b=z['b']; J=json.loads(str(z['J'])); return [(cv2.imdecode(b[i-k:i],0),j[0],j[1]) for i,k,j in zip(e,z['n'],J)]
class Lazy:
    """road pictures, kept packed in memory and unpacked when needed: saves 1 GB for every helper"""
    def __init__(s,names,skip=(),only=None):
        s.b=[]
        for n in names:
            if os.path.exists(f'{INP}/{n}.npz'): z=np.load(f'{INP}/{n}.npz'); e=np.cumsum(z['n']); b=z['b']; s.b+=[b[i-k:i] for i,k in zip(e,z['n'])]
        s.i=[i for i in range(len(s.b)) if i not in set(skip)]
    def pick(s,i): q=Lazy(()); q.b=s.b; q.i=list(i); return q
    def __add__(s,o): q=Lazy(()); q.b=s.b+o.b; q.i=s.i+[len(s.b)+k for k in o.i]; return q
    def __len__(s): return len(s.i)
    def __getitem__(s,k): return cv2.imdecode(s.b[s.i[k]],0)
class Other:
    """the new roads with their line, kept packed"""
    def __init__(s,only=None,drop=()):
        z=np.load(f'{INP}/roads4.npz'); e=np.cumsum(z['n']); b=z['b']; J=json.loads(str(z['J'])); d=set(drop); s.i=[i for i in (range(len(J)) if only is None else only) if i not in d]; s.b,s.J=[b[i-k:i] for i,k in zip(e,z['n'])],J
    def pick(s,i): q=Other.__new__(Other); q.b,q.J,q.i=s.b,s.J,list(i); return q
    def __len__(s): return len(s.i)
    def __getitem__(s,k): i=s.i[k]; return cv2.imdecode(s.b[i],0),s.J[i][2]
class Named:
    """pictures with boxes, kept packed too"""
    def __init__(s,n): z=np.load(f'{INP}/{n}.npz'); e=np.cumsum(z['n']); b=z['b']; s.q=[(b[i-k:i],j[0]) for i,k,j in zip(e,z['n'],json.loads(str(z['J'])))]
    def __len__(s): return len(s.q)
    def __getitem__(s,i): return cv2.imdecode(s.q[i][0],0),s.q[i][1]
class Set(torch.utils.data.IterableDataset):
    def __iter__(s):
        cv2.setNumThreads(1); w=torch.utils.data.get_worker_info(); real=Real(DATA,clean=json.load(open(OUT+'/clean.json')) if os.path.exists(OUT+'/clean.json') else None); sort=json.load(open(OUT+'/sort.json')) if os.path.exists(OUT+'/sort.json') else dict(hard=[],drop=[]); r=Lazy(('roads','roads2','roads3')); f=Lazy(('flir_roads',),sort['drop']); m=Mix(real,dict(np.load(INP+'/shapes.npz',allow_pickle=True)),r.pick(r.i*2)+f,Named('drone_train'),[q[:2] for q in unpack('flir_dogs')],int(time.time()*1000)%2**31+7919*(w.id if w else 0),dict(np.load(INP+'/shapes3d.npz')) if os.path.exists(INP+'/shapes3d.npz') else None); m.hard=r.pick(sort['hard'])
        if FARRUN: o=Other(drop=sort['drop4']); m.new_=o; m.hard4=o.pick([i for i in sort['hard4'] if i not in set(sort['drop4'])])
        while True:
            X=np.zeros((BS,384,480,3),np.uint8); bi,bb=[],[]
            for i in range(BS):
                im,L=m.new(); X[i]=im
                for x0,y0,x1,y1 in L: bi.append(i); bb.append([(x0+x1)/960,(y0+y1)/768,(x1-x0)/480,(y1-y0)/384])
            yield torch.from_numpy(X),torch.tensor(bi,dtype=torch.float32),torch.tensor(bb,dtype=torch.float32).reshape(-1,4)
def big(x): return torch.nn.functional.interpolate(x.to(DEV,non_blocking=True).permute(0,3,1,2).flip(1).float()/255,size=(640,800),mode='bilinear',align_corners=False)      # first layer: the plain picture
def finds(o,th,sx=.6,sy=.6):
    o=o.float().cpu().numpy(); R=[]
    for p in o:
        q=p[4]; m=q>th; q=q[m]; b=p[:4,m]
        if not len(q): R.append([]); continue
        b=np.stack([(b[0]-b[2]/2)*sx,(b[1]-b[3]/2)*sy,b[2]*sx,b[3]*sy],1); R.append([(float(q[j]),b[j][0],b[j][1],b[j][0]+b[j][2],b[j][1]+b[j][3]) for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)])
    return R
def frame(a):
    """a New Zealand picture as our camera would show it: three times larger"""
    a=a[1:119,1:159].astype(np.float32); md=np.median(a); top=max(np.percentile(a,99.9)-md,25.); v=np.clip(90+(a-md)*min(90/top,1.6),0,255).astype(np.uint8); im=np.full((384,480),int(np.median(v)),np.uint8); q=cv2.resize(v,(474,354),interpolation=cv2.INTER_LINEAR); im[15:369,3:477]=q; return im
def nz(part):
    O=[]
    for f in sorted(glob.glob(DATA+'/nz*.npz')):
        F=np.load(f)['F']; J=json.load(open(f[:-3]+'json'))
        for a,j in zip(F,J):
            if j['part']!=part: continue
            B=[(g,[(b[0]-1)*3+3,(b[1]-1)*3+15,(b[2]-1)*3+3,(b[3]-1)*3+15],t[0][3]-t[0][1]) for g,*b in j['boxes'] if g in GOOD for t in [tight(a.astype(np.float32),b)] if t]; O.append((frame(a),B,j['label'],j['id']))
    return O
def near(d,b): x,y=(d[1]+d[3])/2,(d[2]+d[4])/2; return b[0]-4<x<b[2]+4 and b[1]-4<y<b[3]+4 and (d[3]-d[1])*(d[4]-d[2])<6*(b[2]-b[0])*(b[3]-b[1])
@torch.no_grad()
def run(net,I,th=.05):
    R=[]
    n=int(os.environ.get('EVB','32'))
    for i in range(0,len(I),n):
        x=torch.from_numpy(np.stack([three(q) for q in I[i:i+n]])); 
        with torch.autocast(DEV,torch.float16 if DEV=='cuda' and not BF else torch.bfloat16,enabled=not SAFE): y=net(big(x))
        R+=finds(y[0] if isinstance(y,(list,tuple)) else y,th)
    return R
def check(net,CH,KE):
    net=copy.deepcopy(net).eval(); D=run(net,[c[0] for c in CH]); K=run(net,[k[0] for k in KE]); dr={}
    for k,d in zip(KE,K): dr.setdefault(k[2],[]).append([q for q in d if stands(q)])
    for t in (.1,.12,.15,.17,.2,.22,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8):
        s=[(any(d[0]>t and near(d,b) for d in q),h,g) for c,q in zip(CH,D) for g,b,h in c[1]]; big_=[a for a,h,g in s if g in BIG and h>=5]; sm=[a for a,h,g in s if g in SMALL]; neg=[sum(d[0]>t for d in q) for c,q in zip(CH,D) if c[2] in('human','vehicle','false-positive')]; e=sum(len(steady([[d for d in q if d[0]>t] for q in r],15)) for r in dr.values()); print(f"   {t:.2f}: big animals {np.mean(big_):.3f} of {len(big_)}, small {np.mean(sm):.3f} of {len(sm)}, wrong on people/cars/empty {np.mean(neg):.3f} a picture, false lights in {sum(map(len,dr.values()))/10:.0f} s of road: {e}",flush=True)
def sift(net):
    """uses the first round to clean the teaching pictures: strong finds that nobody named are wiped (many are real animals without a label); roads that fool it are shown more often"""
    net=copy.deepcopy(net).eval(); C={}; n=0; S=[]
    for f in sorted(glob.glob(DATA+'/nz*.npz')):
        F=np.load(f)['F']; J=json.load(open(f[:-3]+'json')); K=[i for i,j in enumerate(J) if j['part']=='teach']; D=run(net,[frame(F[i]) for i in K],.3)
        for i,d in zip(K,D):
            j=J[i]; B=[(g,[(b[0]-1)*3+3,(b[1]-1)*3+15,(b[2]-1)*3+3,(b[3]-1)*3+15]) for g,*b in j['boxes']]
            for q in d:
                x,y=(q[1]+q[3])/2,(q[2]+q[4])/2; at={g for g,b in B if b[0]-8<x<b[2]+8 and b[1]-8<y<b[3]+8}
                if at&(GOOD|{'human','vehicle','false-positive'}) or q[0]<(.6 if j['label'] in('human','vehicle') else .45): continue
                C.setdefault(f"{j['id']}_{j['frame']}",[]).append([float(v) for v in ((q[1]-3)/3,(q[2]-15)/3,(q[3]-3)/3+1,(q[4]-15)/3+1)]); n+=1
                if n%17==0 and len(S)<60: c=cv2.cvtColor(frame(F[i]),cv2.COLOR_GRAY2BGR); cv2.rectangle(c,(int(q[1])-3,int(q[2])-3),(int(q[3])+3,int(q[4])+3),(0,200,255),1); cv2.putText(c,f"{q[0]:.2f} {j['label']}",(4,14),0,.5,(0,255,255),1); S.append(cv2.resize(c,(300,240)))
    json.dump(C,open(OUT+'/clean.json','w')); print('wiped finds without a name',n,'in',len(C),'pictures'); R=run(net,[q[0] for q in unpack('roads')],.1); Q=run(net,[q[0] for q in unpack('flir_roads')],.3); T_=[(max([d[0] for d in x] or [0]),k,i) for k,L in(('roads',R),('flir',Q)) for i,x in enumerate(L)]; hard=[i for q,k,i in T_ if k=='roads' and q>.12]; drop=[i for q,k,i in T_ if k=='flir' and q>.45]; json.dump(dict(hard=hard,drop=drop),open(OUT+'/sort.json','w')); print('hard roads',len(hard),'FLIR pictures left out',len(drop)); I=dict(roads=unpack('roads'),flir=unpack('flir_roads')); A=dict(roads=R,flir=Q)
    for q,k,i in [e for e in sorted(T_,reverse=True) if e[0]>0][:60]: c=cv2.cvtColor(I[k][i][0],cv2.COLOR_GRAY2BGR); d=max(A[k][i]); cv2.rectangle(c,(int(d[1])-3,int(d[2])-3),(int(d[3])+3,int(d[4])+3),(0,200,255),1); cv2.putText(c,f'{q:.2f} {k}',(4,14),0,.5,(0,255,255),1); S.append(cv2.resize(c,(300,240)))
    S=S[:len(S)//10*10]; cv2.imwrite(OUT+'/look.jpg',np.vstack([np.hstack(S[i:i+10]) for i in range(0,len(S),10)]),[1,80])
def small(m):
    """half precision to save space, except the spread values of BatchNorm: they can be over its limit and would become infinite"""
    n=copy.deepcopy(m).cpu().half()
    for q,o in zip(n.modules(),m.modules()):
        if isinstance(q,torch.nn.BatchNorm2d): q.running_var=o.running_var.detach().cpu().float().clone()
    return n
def main():
    from ultralytics.nn.tasks import DetectionModel; from ultralytics.utils.loss import v8DetectionLoss
    if not START: from ultralytics import YOLO
    micro=int(os.environ.get('MICRO',str(BS)))         # a small card takes the 32 pictures in several bites
    if micro<BS and DEV=='cuda': torch.cuda.set_per_process_memory_fraction(.9)
    torch.backends.cudnn.benchmark=True; torch.manual_seed(5); m=DetectionModel('yolov8s.yaml',ch=3,nc=1,verbose=False); w=(torch.load(START,map_location='cpu',weights_only=False)['model'] if START else YOLO('yolov8s.pt').model).float().state_dict(); o=m.state_dict(); k={a:b for a,b in w.items() if a in o and o[a].shape==b.shape}; bad=[q for q,v in k.items() if v.is_floating_point() and not torch.isfinite(v).all()]; assert not bad,f'the start file is damaged: {bad}'; m.load_state_dict(k,strict=False); print('taken over',len(k),'of',len(o),DEV,flush=True); m.names={0:'animal'}; m.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5,epochs=1); m.to(DEV).train()
    if micro<BS: [q.eval() for q in m.modules() if isinstance(q,torch.nn.BatchNorm2d)]
    CH,KE=(nz('check'),unpack('kept')) if os.environ.get('CHECK','1')=='1' else ([],[]); print('check pictures',len(CH),'road',len(KE),flush=True)
    if START and not os.path.exists(OUT+'/clean.json'): sift(m)
    crit=v8DetectionLoss(m); dec=[p for q,p in m.named_parameters() if p.ndim>1 and 'dfl' not in q]; no=[p for q,p in m.named_parameters() if p.ndim<=1]; opt=torch.optim.AdamW([dict(params=dec,weight_decay=5e-4),dict(params=no,weight_decay=0)],lr=LR); ema=copy.deepcopy(m).eval(); sc=torch.amp.GradScaler('cuda',enabled=DEV=='cuda' and not BF)
    for p in ema.parameters(): p.requires_grad_(False)
    dl=iter(torch.utils.data.DataLoader(Set(),batch_size=None,num_workers=int(os.environ.get('NW',str(os.cpu_count()))),pin_memory=DEV=='cuda',prefetch_factor=6)); t0=time.time(); avg=None; again=0; EV=int(os.environ.get('EV','800'))
    for s in range(T):
        x,bi,bb=next(dl); lr=LR*(min((s+1)/200,1) if s<200 else .03+.97*.5*(1+math.cos(math.pi*(s-200)/(T-200)))); [g.update(lr=lr) for g in opt.param_groups]; x=big(x)
        if s%3==1: q=[(576,704),(704,896)][s%2]; x=torch.nn.functional.interpolate(x,size=q,mode='bilinear',align_corners=False)
        fl=lambda v: v.float() if isinstance(v,torch.Tensor) else {a:fl(c) for a,c in v.items()} if isinstance(v,dict) else type(v)(fl(c) for c in v)
        while True:
            try:
                opt.zero_grad(set_to_none=True); it=0
                for c0 in range(0,BS,micro):
                    q=(bi>=c0)&(bi<c0+micro); xx=x[c0:c0+micro]
                    with torch.autocast(DEV,torch.float16 if DEV=='cuda' and not BF else torch.bfloat16): y=m(xx)
                    lab=lambda: dict(batch_idx=(bi[q]-c0).to(DEV),cls=torch.zeros(int(q.sum()),1,device=DEV),bboxes=bb[q].to(DEV),img=xx); ok=lambda v: bool(torch.isfinite(v).all()) if isinstance(v,torch.Tensor) else all(ok(c) for c in (v.values() if isinstance(v,dict) else v)); sound=not SAFE or ok(y)
                    if sound: loss,i1=crit(fl(y),lab())
                    if SAFE and not (sound and ok(loss)): again+=1; y=loss=i1=None; y=m(xx.float()); loss,i1=crit(fl(y),lab())
                    sc.scale(loss.sum()).backward(); it=it+np.array([float(v) for v in (i1.values() if isinstance(i1,dict) else i1)][:3])*len(xx)/BS
                break
            except torch.OutOfMemoryError:
                y=loss=i1=None; opt.zero_grad(set_to_none=True); torch.cuda.empty_cache(); micro//=2; print('card is full, smaller bites:',micro,flush=True)
                if micro<2: raise
        sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(),10.); sc.step(opt); sc.update(); d=.9995*(1-math.exp(-(s+1)/600))
        with torch.no_grad():
            for a,c in zip(ema.state_dict().values(),m.state_dict().values()):
                if a.dtype.is_floating_point: a.lerp_(c.to(a.dtype),1-d)
                else: a.copy_(c)
        if s%100==0 and not all(torch.isfinite(v).all() for v in ema.state_dict().values() if v.is_floating_point()): print('a broken number in the network at step',s+1,flush=True); sys.exit(3)
        if not np.isfinite(it).all(): print('the numbers ran away at step',s+1,flush=True); sys.exit(3)
        if s%20==19:
            avg=it if avg is None else .9*avg+.1*it
        if s%100==99: print(s+1,'/',T,'loss',avg.round(3).tolist(),f'{(s+1)*BS/(time.time()-t0):.0f} pictures/s',round(time.time()-t0),'s',*(['done again',again] if again else []),flush=True)
        if s%EV==EV-1 or s==T-1:
            torch.save(dict(model=copy.deepcopy(ema).cpu(),step=s+1,train_args={}),OUT+'/animal.pt.part'); os.replace(OUT+'/animal.pt.part',OUT+'/animal.pt'); os.environ.get('SNAP') and torch.save(dict(model=small(ema),step=s+1,train_args={}),f"{OUT}/snap_{int(os.environ['SNAP'])+s+1}.pt"); print('saved',s+1,flush=True); torch.cuda.is_available() and torch.cuda.empty_cache(); os.environ.get('CHECK','1')=='1' and check(ema,CH,KE)
if __name__=='__main__': main()
