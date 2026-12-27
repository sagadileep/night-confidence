"""the second look: a small network that looks closely at every find of the detector, near and with its surroundings, and says animal or not.
Taught on the detector's own finds in the teaching pictures, so mostly on its mistakes. usage: python second.py out data in detector.pt minutes"""
import sys,os,json,glob,time,copy,math,numpy as np,cv2,torch,torch.nn as nn; from torchvision.ops import roi_align
if 'SECOND' not in os.environ: os.environ['SECOND']=json.dumps(sys.argv[1:6])       # Windows starts helpers that read this file again
OUT,DATA,INP,DET,MIN=json.loads(os.environ['SECOND']); MIN=float(MIN); sys.argv=['x',OUT,DATA,INP,'1']; import teach2 as T; from mix import *; from steady import steady; from compose import ground; DEV=T.DEV
N=64
def c(a,b,st=1): return nn.Sequential(nn.Conv2d(a,b,3,st,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Res(nn.Module):
    def __init__(s,a): super().__init__(); s.f=nn.Sequential(c(a,a),nn.Conv2d(a,a,3,1,1,bias=False),nn.BatchNorm2d(a)); s.a=nn.SiLU()
    def forward(s,x): return s.a(x+s.f(x))
class Net(nn.Module):
    """x: n x 6 x 64 x 64 (three pictures near, three from further away)"""
    def __init__(s): super().__init__(); f=lambda i:nn.Sequential(c(i,32),Res(32),c(32,64,2),Res(64),c(64,96,2),Res(96),Res(96),c(96,160,2),Res(160),Res(160)); s.n,s.w=f(4),f(4); s.o=nn.Sequential(nn.Dropout(.3),nn.Linear(640+2,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,1))
    def forward(s,x,e):
        n,w=s.n(torch.cat([x[:,:3],x[:,6:7]],1)),s.w(torch.cat([x[:,3:6],x[:,7:8]],1)); return s.o(torch.cat([n.mean((2,3)),n.amax((2,3)),w.mean((2,3)),w.amax((2,3)),e],1))[:,0]
def crops(im,bi,b):
    """im: n x 3 x 384 x 480, 0-1. bi: which picture. b: boxes. -> 8 x 64 x 64: near, far, and where the find is in both; size"""
    w,h=b[:,2]-b[:,0],b[:,3]-b[:,1]; m=torch.maximum(w,h).clamp(min=4.); x,y=(b[:,0]+b[:,2])/2,(b[:,1]+b[:,3])/2; R=[];Q=[]; g=(torch.arange(N,device=b.device,dtype=b.dtype)+.5)/N-.5
    for k,a in ((1.7,4.),(4.5,16.)):
        s=(m*k+a)/2; r=roi_align(im,torch.stack([bi.to(b.dtype),x-s,y-s,x+s,y+s],1),(N,N),1.,2,True); R.append((r-.35)*4); d=2*s
        ux=g[None]*d[:,None]; Q.append(((ux.abs()<=w[:,None]/2)[:,None,:]&(ux.abs()<=h[:,None]/2)[:,:,None])[:,None].to(b.dtype))
    return torch.cat(R+Q,1),torch.stack([torch.log(w.clamp(min=2.)/20),torch.log(h.clamp(min=2.)/20)],1)
class All(nn.Module):
    """for the live program: picture (1 x 3 x 384 x 480, 0-1) and boxes in, how sure out"""
    def __init__(s,net): super().__init__(); s.net=net
    def forward(s,im,b): x,e=crops(im,torch.zeros_like(b[:,0]),b); return torch.sigmoid(s.net(x,e))
def tens(x): return x.to(DEV,non_blocking=True).permute(0,3,1,2).float()/255
def export(net,f):
    m=All(copy.deepcopy(net).cpu().eval().float()); torch.onnx.export(m,(torch.rand(1,3,384,480),torch.tensor([[100.,100,130,140],[200,200,220,212]])),f,input_names=['images','boxes'],output_names=['p'],dynamic_axes={'boxes':{0:'n'},'p':{0:'n'}},opset_version=17,dynamo=False)
class Roads(torch.utils.data.IterableDataset):
    """half the pictures from the mixture, a quarter roads just as they are, where every find is a mistake"""
    def __iter__(s):
        A=iter(T.Set()); g=np.random.default_rng(torch.utils.data.get_worker_info().id+77 if torch.utils.data.get_worker_info() else 7); sort=json.load(open(OUT+'/sort.json')) if os.path.exists(OUT+'/sort.json') else dict(drop=[]); R=T.Lazy(('roads','roads2','roads3')); F_=T.Lazy(('flir_roads',),sort['drop'])
        while True:
            x,bi,bb=next(A); X=[]
            for _ in range(12):
                im=(R if g.random()<.6 else F_); im=im[g.integers(len(im))]; im=im[:,::-1] if g.random()<.5 else im; k=g.uniform(1.,1.4); tx,ty=g.uniform(480-480*k,0),g.uniform(384-384*k,0); v=cv2.warpAffine(np.ascontiguousarray(im),np.float32([[k,0,tx],[0,k,ty]]),(480,384)).astype(np.float32)*g.uniform(.5,1.25)+g.uniform(-8,25)+g.normal(0,g.uniform(0,2.5),(384,480)); X.append(three(np.clip(v,0,255).astype(np.uint8)))
            yield torch.cat([x,torch.from_numpy(np.stack(X))]),bi,bb
def iou(a,b):
    l=torch.maximum(a[:,None,:2],b[None,:,:2]); r=torch.minimum(a[:,None,2:],b[None,:,2:]); i=(r-l).clamp(min=0).prod(2); return i/((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None]-i+1e-6)
def look2(net,I,D):
    out=[]
    with torch.no_grad():
        for im,d in zip(I,D):
            if not d: out.append([]); continue
            x,e=crops(tens(torch.from_numpy(three(im)[None])),torch.zeros(len(d),device=DEV),torch.tensor([q[1:5] for q in d],device=DEV,dtype=torch.float32)); out.append(torch.sigmoid(net(x,e).float()).cpu().tolist())
    return out
def test(net,CH,KE,D,K,tag):
    net=net.eval(); P,Q=look2(net,[q[0] for q in CH],D),look2(net,[q[0] for q in KE],K); json.dump(dict(D=[[list(map(float,q)) for q in d] for d in D],P=P,K=[[list(map(float,q)) for q in d] for d in K],Q=Q),open(OUT+'/second_check.json','w')); hor=ground(60,0)-12
    for a in (0,.35,.5,.65):
        f=lambda D,P:[[(q[0]**(1-a)*p**a,*q[1:5]) for q,p in zip(d,r)] for d,r in zip(D,P)]; d_,k_=f(D,P),[[q for q in d if T.stands(q)] for d in f(K,Q)]; s=[(max([d[0] for d in q if T.near(d,b)] or [0]),h) for c_,q in zip(CH,d_) for g,b,h in c_[1] if g in BIG and h>=5]; dr={}
        for k,d in zip(KE,k_): dr.setdefault(k[2],[]).append(d)
        for r in (.85,.9,.93): t=sorted([q[0] for q in s],reverse=True)[int(r*len(s))]-1e-6; w=np.mean([sum(d[0]>t for d in q) for c_,q in zip(CH,d_) if c_[2] in('human','vehicle','false-positive')]); print(f'  {tag} share of second look {a}: to find {r:.2f} (strength {t:.3f}): false road lights {sum(len(steady([[d for d in q if d[0]>t] for q in x],15)) for x in dr.values())}, single ones a picture {np.mean([sum(d[0]>t for d in q) for q in k_]):.3f}, wrong in New Zealand {w:.3f}',flush=True)
    net.train()
def main():
    torch.manual_seed(3); det=torch.load(DET,map_location='cpu',weights_only=False)['model'].float().eval().to(DEV); CH=T.nz('check'); KE=T.unpack('kept'); D=T.run(det,[q[0] for q in CH]); K=T.run(det,[q[0] for q in KE]); print('check ready',len(CH),len(KE),flush=True)
    net=Net().to(DEV); ema=copy.deepcopy(net); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=.05); sc=torch.amp.GradScaler('cuda',enabled=DEV=='cuda'); dl=iter(torch.utils.data.DataLoader(Roads(),batch_size=None,num_workers=int(os.environ.get('NW',str(os.cpu_count()))),pin_memory=DEV=='cuda',prefetch_factor=4)); BUF=int(os.environ.get('BUF','60000')); X=torch.zeros(BUF,8,N,N,dtype=torch.half,device='cpu' if DEV=='cpu' or os.environ.get('XCPU') else DEV); E=torch.zeros(BUF,2,device=DEV); Y=torch.zeros(BUF,device=DEV); n=0; t0=time.time(); st=0; avg=0; ev=1; seen=[0,0]
    while True:
        x,bi,bb=next(dl); im=tens(x)
        with torch.no_grad(),torch.autocast(DEV,torch.float16 if DEV=='cuda' else torch.bfloat16): y=det(T.big(x))
        F_=T.finds(y[0] if isinstance(y,(list,tuple)) else y,.05); G=torch.stack([(bb[:,0]-bb[:,2]/2)*480,(bb[:,1]-bb[:,3]/2)*384,(bb[:,0]+bb[:,2]/2)*480,(bb[:,1]+bb[:,3]/2)*384],1); b_,i_,y_=[],[],[]
        for i,f in enumerate(F_):
            g=G[bi==i]
            if len(g): j=g.repeat(2,1); w=(j[:,2:]-j[:,:2]).repeat(1,2); j=j+w*torch.randn_like(j)*.06; b_+=[j]; i_+=[i]*len(j); y_+=[1.]*len(j)
            if f:
                f=torch.tensor([q[1:5] for q in f],dtype=torch.float32); v=iou(f,g).amax(1) if len(g) else torch.zeros(len(f)); cx=(f[:,:2]+f[:,2:])/2; ins=((cx[:,None]>g[None,:,:2]-3)&(cx[:,None]<g[None,:,2:]+3)).all(2).any(1) if len(g) else torch.zeros(len(f),dtype=torch.bool)
                for u,(q,a) in enumerate(zip(v,ins)):
                    l=1. if q>.4 else 0. if not a and q<.1 else None
                    if l is not None: w=(f[u:u+1,2:]-f[u:u+1,:2]).repeat(1,2); b_+=[f[u:u+1],f[u:u+1]+w*torch.randn(1,4)*.06]; i_+=[i,i]; y_+=[l,l]
        if not b_: continue
        B=torch.cat(b_).to(DEV); 
        with torch.no_grad(): cx_,ex=crops(im,torch.tensor(i_,device=DEV),B)
        k=len(B); p=torch.arange(n,n+k,device=X.device)%BUF; X[p]=cx_.half().to(X.device); E[p]=ex; Y[p]=torch.tensor(y_,device=DEV); n+=k; seen[0]+=int(sum(y_)); seen[1]+=k; m=min(n,BUF); frac=(time.time()-t0)/60/MIN
        if m<min(4000,BUF//2): continue
        pos,neg=torch.nonzero(Y[:m]>.5)[:,0],torch.nonzero(Y[:m]<.5)[:,0]
        for _ in range(3):
            BS=192; j=torch.cat([pos[torch.randint(len(pos),(BS//2,),device=DEV)],neg[torch.randint(len(neg),(BS//2,),device=DEV)]]); a=X[j.to(X.device)].to(DEV).float(); fl=torch.rand(BS,device=DEV)<.5; a=torch.where(fl[:,None,None,None],a.flip(3),a); a=torch.cat([(a[:,:6]*(1+.15*torch.randn(BS,6,1,1,device=DEV))+.12*torch.randn(BS,6,1,1,device=DEV)+torch.rand(BS,1,1,1,device=DEV)*.12*torch.randn_like(a[:,:6]))*(torch.rand(BS,6,1,1,device=DEV)>.07),a[:,6:]],1); ej=E[j]+.08*torch.randn(BS,2,device=DEV)
            lr=2e-3*min((st+1)/300,1)*(.02+.98*.5*(1+math.cos(math.pi*min(frac,1)))); [g.update(lr=lr) for g in opt.param_groups]
            with torch.autocast(DEV,torch.float16 if DEV=='cuda' else torch.bfloat16): o=net(a,ej)
            l=nn.functional.binary_cross_entropy_with_logits(o.float(),Y[j]*.95+.02); opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.step(opt); sc.update(); st+=1; avg=.99*avg+.01*float(l) if st>1 else float(l); d=.999*(1-math.exp(-st/500))
            with torch.no_grad():
                for u,v in zip(ema.state_dict().values(),net.state_dict().values()):
                    if u.dtype.is_floating_point: u.lerp_(v,1-d)
                    else: u.copy_(v)
        if st%300==0: print(st,'steps, loss',round(avg,4),'finds seen',seen,round((time.time()-t0)/60,1),'min',flush=True)
        if frac>ev*.125 or frac>=1: ev+=1; test(ema,CH,KE,D,K,f'{frac:.2f}'); torch.save(ema.state_dict(),OUT+'/second.pt.part'); os.replace(OUT+'/second.pt.part',OUT+'/second.pt')
        if frac>=1: break
    try: export(ema,OUT+'/second.onnx'); print('saved',os.path.getsize(OUT+'/second.onnx'),flush=True)
    except Exception as e: print('saved second.pt, the other format is made later:',repr(e)[:200],flush=True)
if __name__=='__main__': main()
