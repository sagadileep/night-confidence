"""teaches the animal detector on a normal processor (bfloat16). usage: python teach.py start.pt set_folder out.pt rounds
The first ten layers stay as the heat detector for people learned them; the rest learns "animal"."""
import sys,glob,time,math,copy,numpy as np,cv2,torch; from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO; from ultralytics.nn.tasks import DetectionModel; from ultralytics.utils.loss import v8DetectionLoss
A,D,OUT,EP=sys.argv[1:4]+[int(sys.argv[4])]; LR=float(sys.argv[5]) if len(sys.argv)>5 else 1e-3; torch.manual_seed(3); g=np.random.default_rng(3); BS=16
src=YOLO(A).model; m=DetectionModel('yolov8s.yaml',ch=3,nc=1,verbose=False); w=src.float().state_dict(); o=m.state_dict(); k={a:b for a,b in w.items() if a in o and o[a].shape==b.shape}; m.load_state_dict(k,strict=False); print('taken over',len(k),'of',len(o)); m.names={0:'animal'}; m.args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5,epochs=EP)
for i,l in enumerate(m.model):
    for p in l.parameters(): p.requires_grad=i>=10
F=sorted(glob.glob(D+'/train/images/*.png')); n=len(F)//BS; T=EP*n; crit=v8DetectionLoss(m); dec=[p for q,p in m.named_parameters() if p.requires_grad and p.ndim>1 and 'bn' not in q]; ids={id(p) for p in dec}; no=[p for p in m.parameters() if p.requires_grad and id(p) not in ids]
opt=torch.optim.AdamW([dict(params=dec,weight_decay=5e-4),dict(params=no,weight_decay=0)],lr=1e-3); ema=copy.deepcopy(m).eval(); t0=time.time(); step=0; avg=None
def load(a):
    f,s,tx,ty,fl,ga=a; im=cv2.imread(f,0); h,w=im.shape; M=np.float32([[s,0,(1-s)*w/2+tx*w],[0,s,(1-s)*h/2+ty*h]]); im=cv2.warpAffine(im,M,(w,h),borderValue=114); L=[]
    for q in open(f.replace('/images/','/labels/').replace('.png','.txt')).read().split('\n'):
        if not q: continue
        _,x,y,a_,b=map(float,q.split()); x0,x1=[np.clip(v*s+(1-s)/2+tx,0,1) for v in(x-a_/2,x+a_/2)]; y0,y1=[np.clip(v*s+(1-s)/2+ty,0,1) for v in(y-b/2,y+b/2)]
        if (x1-x0)*w>3 and (y1-y0)*h>4: L.append([(x0+x1)/2,(y0+y1)/2,x1-x0,y1-y0])
    if fl: im=im[:,::-1]; L=[[1-q[0],*q[1:]] for q in L]
    return np.clip(im.astype(np.float32)*ga,0,255)/255,L
ex=ThreadPoolExecutor(2)
for e in range(EP):
    P=g.permutation(len(F)); m.train(); [l.eval() for l in m.model[:10]]
    job=lambda b:[ex.submit(load,(F[j],g.uniform(.75,1.3),g.uniform(-.08,.08),g.uniform(-.08,.08),g.random()<.5,g.uniform(.8,1.2))) for j in P[b*BS:(b+1)*BS]]; nxt=job(0)
    for b in range(n):
        R=[q.result() for q in nxt]; nxt=job(b+1) if b+1<n else None; x=torch.from_numpy(np.stack([r[0] for r in R]))[:,None].repeat(1,3,1,1); bi=[i for i,r in enumerate(R) for _ in r[1]]; bb=[q for r in R for q in r[1]]
        lr=LR*(min(step/60,1) if step<60 else .04+.96*.5*(1+math.cos(math.pi*(step-60)/(T-60)))); [q.update(lr=lr) for q in opt.param_groups]
        with torch.autocast('cpu',torch.bfloat16): y=m(x)
        fl=lambda v: v.float() if isinstance(v,torch.Tensor) else {a:fl(c) for a,c in v.items()} if isinstance(v,dict) else type(v)(fl(c) for c in v)
        loss,it=crit(fl(y),dict(batch_idx=torch.tensor(bi,dtype=torch.float32),cls=torch.zeros(len(bi),1),bboxes=torch.tensor(bb,dtype=torch.float32).reshape(-1,4),img=x)); opt.zero_grad(); loss.sum().backward(); torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],10.); opt.step(); step+=1; d=.999*(1-math.exp(-step/300))
        with torch.no_grad():
            for (q,a),c in zip(ema.state_dict().items(),m.state_dict().values()): a.copy_(a*d+c*(1-d) if a.dtype.is_floating_point else c)
        it=np.array([float(v) for v in (it.values() if isinstance(it,dict) else it)][:3]); avg=it if avg is None else .97*avg+.03*it
        if step%20==0: print(e+1,b+1,'/',n,'loss',avg.round(2).tolist(),round((time.time()-t0)/step/BS,3),'s each',round(time.time()-t0),'s',flush=True)
    torch.save(dict(model=copy.deepcopy(ema).half(),epoch=e,train_args={}),OUT.replace('.pt',f'_{e+1}.pt')); print('saved',e+1,flush=True)
