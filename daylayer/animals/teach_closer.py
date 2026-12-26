"""teaches the close look. usage: python teach_closer.py shapes.npz heat_drives drone_folder detector.onnx out.onnx n"""
import sys,os,glob,time; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); A=sys.argv[1:]; sys.argv=['make.py',A[0],A[1],A[2],'/tmp/none_set','0','901']
src=open(H+'/make.py').read(); src=src[:src.index("for s,n in(('train'")]; exec(src); sys.path.insert(0,H); from closer import cut; import torch,torch.nn as nn,onnxruntime as rt
N=int(A[5]); s=rt.InferenceSession(A[3],providers=['CPUExecutionProvider']); Pos,Neg=[],[]
def look(im,th=.12):
    o=s.run(None,{'images':np.repeat(cv2.resize(im,(800,640))[None,None].astype(np.float32)/255,3,1)})[0][0]; m=o[4]>th; q=o[4][m]; o=o[:4,m]*.6
    if not len(q): return []
    b=np.stack([o[0]-o[2]/2,o[1]-o[3]/2,o[2],o[3]],1); return [[b[j][0],b[j][1],b[j][0]+b[j][2],b[j][1]+b[j][3]] for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)]
iou=lambda a,b:(lambda i:i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9))(max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])))
def jit(b): w,h=b[2]-b[0],b[3]-b[1]; e=g.normal(0,.07,4); return [b[0]+e[0]*w-1,b[1]+e[1]*h-1,b[2]+e[2]*w+1,b[3]+e[3]*h+1]
def shade(im,poly,c,blur):
    x,y=poly.min(0)-6,poly.max(0)+6; x0,y0,x1,y1=[int(v) for v in(max(x[0],0),max(x[1],0),min(y[0],480),min(y[1],384))]
    if x1-x0<5 or y1-y0<5: return None
    m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(m,[np.round((poly-[x0,y0])*16).astype(np.int32)],255,16,4); m=cv2.GaussianBlur(m,(0,0),blur).astype(np.float32)/255; r=im[y0:y1,x0:x1]; r[:]=r+m*(c+g.normal(0,1.5,m.shape)); p=poly.clip([0,0],[480,384]); return [*p.min(0),*p.max(0)]
def stripe(im):
    """a painted stripe or arrow lying flat on the road"""
    z=float(np.exp(g.uniform(np.log(5),np.log(32)))); L=g.uniform(1.,6.); w=g.uniform(.15,.7); x=g.uniform(-.3,.3)*z*1.2; a=g.normal(0,.12); t=g.normal(0,7); k=g.integers(4); q=[(0,-w/2),(L,-w/2),(L,w/2),(0,w/2)]
    if k==0: q=[(0,-w/2),(L*.6,-w/2),(L*.6,-w*1.3),(L,0),(L*.6,w*1.3),(L*.6,w/2),(0,w/2)]
    if k==1: q=[(0,-w/2),(w*.5,0),(0,w/2),(L,w/2),(L,-w/2)]
    p=[]
    for l,o in q: Z=z+l*np.cos(a)-o*np.sin(a); X=x+l*np.sin(a)+o*np.cos(a); p.append([CX+F*X/Z,CY+t+F*CAM/Z])
    return shade(im,np.array(p),g.uniform(10,75)*g.choice([1,1,1,-1]),g.uniform(.5,1.))
def under(im):
    """the warm arch, wheel or lamp of a car"""
    z=float(np.exp(g.uniform(np.log(7),np.log(50)))); w=1.8*F/z; h=1.4*F/z; x,y=g.uniform(30,450),ground(z,g.normal(0,7)); c=g.uniform(15,110); shade(im,np.array([[x-w/2,y-h],[x+w/2,y-h],[x+w/2,y-.28*h],[x-w/2,y-.28*h]]),c*g.uniform(-.1,.8),.8); k=g.integers(3); u=x+g.uniform(-.4,.4)*w; r=g.uniform(.1,.24)*w
    if k==0: t=np.linspace(np.pi,0,12); o=np.stack([u+r*np.cos(t),y-.02*h-1.1*r*np.sin(t)],1); i=np.stack([u+.6*r*np.cos(t[::-1]),y-.02*h-.75*r*np.sin(t[::-1])],1); return shade(im,np.r_[o,i],c,g.uniform(.5,.9))
    if k==1: t=np.linspace(0,2*np.pi,14); return shade(im,np.stack([u+.6*r*np.cos(t),y-.6*r+.7*r*np.sin(t)],1),c,g.uniform(.5,.9))
    return shade(im,np.array([[u-r,y-.35*h],[u+r,y-.35*h],[u+r*.8,y],[u-r*.8,y]]),c,.7)
t0=time.time()
for j in range(N):
    im,L=one('train'); im=im.astype(np.float32); Q=[]; free=lambda b:all(iou(b,l)<.05 and not(b[0]<l[2] and l[0]<b[2] and b[1]<l[3] and l[1]<b[3]) for l in L)
    for f in (stripe,stripe,under):
        if g.random()<.75:
            keep=im.copy(); b=f(im)
            if b is None or not free(b): im=keep
            elif b[3]-b[1]>3 and b[2]-b[0]>2: Q.append(b)
    im=np.clip(im,0,255).astype(np.uint8); D=look(im) if j%2==0 else []
    for l in L:
        Pos+= [cut(im,jit(l)) for _ in range(2)]+[cut(im,d) for d in D if iou(d,l)>.45]
    Neg+=[cut(im,jit(q)) for q in Q]+[cut(im,d) for d in D if all(iou(d,l)<.1 for l in L)]; x,y,w=g.uniform(20,460),g.uniform(140,370),np.exp(g.uniform(1.6,4)); r=[x-w/2,y-w*.4,x+w/2,y+w*.4]
    if free(r): Neg.append(cut(im,r))
    if j%500==499: print(j+1,len(Pos),len(Neg),round(time.time()-t0),flush=True)
n0=len(Neg)
for f in B['train'][::1]:
    im=cv2.imread(f,0); D=look(im,.08); Neg+=[cut(im,jit(d)) for d in D for _ in range(4)]
print('from real drives',len(Neg)-n0,flush=True); n0=len(Pos)
for f in sorted(glob.glob(A[2]+'/train/images/*'))[::2]:
    im=cv2.imread(f,0); t=f.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
    if im is None or not os.path.exists(t): continue
    h,w=im.shape; Pos+=[cut(im,jit([(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h])) for _,x,y,a,b in [list(map(float,l.split()[:5])) for l in open(t) if len(l.split())>=5][:2]]
print('from drones',len(Pos)-n0,flush=True); X=np.concatenate([np.array(Pos,np.float32),np.array(Neg,np.float32)]); Y=np.r_[np.ones(len(Pos)),np.zeros(len(Neg))].astype(np.float32); print(X.shape,Y.mean()); torch.manual_seed(1)
c=lambda a,b,st=1:nn.Sequential(nn.Conv2d(a,b,3,st,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())
class Net(nn.Module):
    def __init__(s): super().__init__(); s.f=nn.Sequential(c(2,32),c(32,32),c(32,64,2),c(64,64),c(64,96,2),c(96,96),c(96,128,2),c(128,128)); s.o=nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(128*2,1))
    def forward(s,x): f=s.f(x); return s.o(torch.cat([f.mean((2,3)),f.amax((2,3))],1))[:,0]
m=Net(); E=10; BS=256; T=E*(len(X)//BS); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=T); pw=torch.tensor(float((1-Y.mean())/Y.mean())); X=torch.from_numpy(X); Y=torch.from_numpy(Y)
for e in range(E):
    p=torch.randperm(len(X)); a=0.
    for i in range(len(X)//BS):
        j=p[i*BS:(i+1)*BS]; x=X[j]; y=Y[j]; fl=torch.rand(len(j))<.5; x=torch.where(fl[:,None,None,None],x.flip(3),x); x=torch.cat([x[:,:1]*(1+.15*torch.randn(len(j),1,1,1))+.05*torch.randn(len(j),1,1,1)+.04*torch.randn_like(x[:,:1])*torch.rand(len(j),1,1,1),x[:,1:]],1)
        with torch.autocast('cpu',torch.bfloat16): o=m(x)
        l=nn.functional.binary_cross_entropy_with_logits(o.float(),y*.96+.02,pos_weight=pw); opt.zero_grad(); l.backward(); opt.step(); sc.step(); a+=float(l)
    print('round',e+1,round(a/(len(X)//BS),3),round(time.time()-t0),flush=True)
m.eval(); torch.save(m.state_dict(),A[4].replace('.onnx','.pt')); torch.onnx.export(nn.Sequential(m,nn.Sigmoid()),torch.zeros(2,2,48,48),A[4],input_names=['x'],output_names=['p'],dynamic_axes={'x':{0:'n'},'p':{0:'n'}},opset_version=17,dynamo=False); print('saved',os.path.getsize(A[4]))
