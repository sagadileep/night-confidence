"""Clean each daytime picture (that day's cars and people out) and give every pixel a depth: laser points + Depth Anything for the edges."""
import sys,os,json,numpy as np,cv2,onnxruntime as ort
from scipy.spatial.transform import Rotation as R
W,H=960,540
FIX={'012':{'front_camera':(-.554,-.128,.136),'front_left_camera':(-.38,0,0),'left_camera':(-.33,0,0),'front_right_camera':(-.5,0,0),'right_camera':(-.48,0,0)}}
SF=json.load(open('shift_f.json')) if os.path.exists('shift_f.json') else {}
def cam0(s,c,f):
    P=json.load(open(f'D/{s}/camera/{c}/poses.json'))[f];h=P['heading'];M=np.eye(4);M[:3,:3]=R.from_quat([h[k] for k in'xyzw']).as_matrix();M[:3,3]=[P['position'][k] for k in'xyz'];return M
def cam(s,c,f):
    M=cam0(s,c,f)
    if s in FIX:
        a,p,y=FIX[s][c];a=SF[c][f] if c in SF else a;M[:3,3]+=cam0(s,'front_camera',f)[:3,2]*a;M[:3,:3]=M[:3,:3]@R.from_euler('xy',[p,y],degrees=True).as_matrix()
    return M
def Kc(s,c):q=json.load(open(f'D/{s}/camera/{c}/intrinsics.json'));return np.array([q['fx'],q['fy'],q['cx'],q['cy']])
CAM=['front_camera','front_left_camera','front_right_camera','left_camera','right_camera']
def ground(p):
    """height of the ground on a 0.4 m grid"""
    o=np.array([-40.,-60.]);n=(240,700);i=((p[:,:2]-o)/.4).astype(int);k=(i>=0).all(1)&(i[:,0]<n[0])&(i[:,1]<n[1])&(p[:,2]<4);i=i[k];z=p[k,2];g=np.full(n,np.nan,np.float32);key=i[:,0]*n[1]+i[:,1];s=np.lexsort((z,key));key,z=key[s],z[s];u,a,c=np.unique(key,return_index=True,return_counts=True);g.flat[u]=z[a+(c*.15).astype(int)]
    m=np.isfinite(g);w=m.astype(np.float32);v=np.where(m,g,0);lo=cv2.GaussianBlur(v,(0,0),12)/np.maximum(cv2.GaussianBlur(w,(0,0),12),1e-5)
    bad=m&(abs(g-lo)>.45);w[bad]=0;v[bad]=0;h=np.where(w>0,v,0);a=cv2.GaussianBlur(h,(0,0),1.2);b=cv2.GaussianBlur(w,(0,0),1.2);a2=cv2.GaussianBlur(h,(0,0),10);b2=cv2.GaussianBlur(w,(0,0),10)
    return np.where(b>.15,a/np.maximum(b,1e-5),a2/np.maximum(b2,1e-5)).astype(np.float32),o
def gz(G,x,y):g,o=G;return cv2.remap(g,((y-o[1])/.4-.5).astype(np.float32),((x-o[0])/.4-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def rays(K):
    v,u=np.mgrid[0:H,0:W].astype(np.float32);return np.stack([((u+.5)*2-.5-K[2])/K[0],((v+.5)*2-.5-K[3])/K[1],np.ones_like(u)],-1)
def gdepth(G,M,ry):
    d=ry@M[:3,:3].T.astype(np.float32);o=M[:3,3];z=np.full((H,W),np.inf,np.float32);dn=d[...,2]<-.004;t=np.where(dn,(o[2]-0)/np.maximum(-d[...,2],1e-4),0).astype(np.float32)
    for _ in range(6):
        x=o[0]+d[...,0]*t;y=o[1]+d[...,1]*t;t=np.where(dn,(o[2]-gz(G,x,y))/np.maximum(-d[...,2],1e-4),0).clip(0,400).astype(np.float32)
    z[dn]=t[dn];return z
def sparse(p,M,K):
    I=np.linalg.inv(M);q=p[:,:3]@I[:3,:3].T+I[:3,3];q=q[q[:,2]>.8];u=((K[0]*q[:,0]/q[:,2]+K[2]+.5)/2).astype(int);v=((K[1]*q[:,1]/q[:,2]+K[3]+.5)/2).astype(int);k=(u>=0)&(u<W)&(v>=0)&(v<H);u,v,z=u[k],v[k],q[k,2]
    s=np.argsort(-z);S=np.full((H,W),1e4,np.float32);S[v[s],u[s]]=z[s];mn=cv2.erode(S,np.ones((13,13),np.uint8));return np.where((S<1e3)&(S<mn*1.06+.15)&(cv2.blur((S<1e3).astype(np.float32),(9,9))>.03),S,0)   # drop points seen "through" nearer things
def monod(im,dav):
    x=cv2.cvtColor(cv2.resize(im,(924,518),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)/255.;x=((x-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype(np.float32)
    return cv2.resize(dav.run(None,{'pixel_values':x})[0][0],(W,H),interpolation=cv2.INTER_LINEAR)
def dense(d,S,g,bad):
    from scipy.ndimage import gaussian_filter,map_coordinates
    ok=(S>0)&(S<240)&(bad==0);a,b=d[ok],1/S[ok];w=np.ones(len(a))
    for _ in range(12):
        A=np.c_[a,np.ones(len(a))]*w[:,None];c=np.linalg.lstsq(A,b*w,rcond=None)[0];r=abs(a*c[0]+c[1]-b);w=1/np.sqrt(1+(r/(1.5*np.median(r)+1e-6))**2)
    inv=np.clip(d*c[0]+c[1],1/500,1/.8).astype(np.float32);l=np.log(inv);lb=(l-l.min())/.22;yy,xx=np.nonzero(ok);lr=np.log(1/S[ok])-l[ok];k=abs(lr)<1.3;yy,xx,lr=yy[k],xx[k],lr[k]
    n=(H//20+3,W//20+3,int(lb.max())+4);co=(yy/20+1,xx/20+1,lb[yy,xx]+1);id=np.ravel_multi_index([np.rint(q).astype(int) for q in co],n);N=np.bincount(id,lr,np.prod(n)).reshape(n);Q=np.bincount(id,minlength=np.prod(n)).reshape(n).astype(float)
    cor=np.zeros(n);  # correction per place AND per depth, so a lamp post never borrows the depth of what is behind it
    for sg in((40,40,1.5),(9,9,.9),(3,3,.7),(1.1,1.1,.6)):
        x,y=gaussian_filter(N,sg,mode='constant'),gaussian_filter(Q,sg,mode='constant');t=np.clip(y/(.03 if sg[0]>1.2 else .4),0,1);sup=y if sg[0]==3 else (sup if sg[0]<3 else None);cor=cor*(1-t)+t*x/np.maximum(y,1e-9)
    v,u=np.mgrid[0:H,0:W];K_HZ=np.nonzero(np.isfinite(g).any(1))[0].min();z=1/np.clip(inv*np.exp(map_coordinates(cor,[v/20+1,u/20+1,lb+1],order=1).astype(np.float32)),1/600,1/.6);e=np.median(abs(z[ok]-S[ok])/S[ok])
    far=(d<np.percentile(d,1)+.035*(d.max()-d.min()))&(cv2.dilate(((S>0)&(S<90)).astype(np.uint8),np.ones((3,3),np.uint8))==0);z=np.where(z>130,np.maximum(z,130)**2/130,z).clip(0,400).astype(np.float32);z[far]=400;zb=(np.log(z)/.14).astype(int);Sb=np.where(S>0,(np.log(np.maximum(S,.1))/.14).astype(int),-9);nr=np.zeros((H,W),bool)
    for q in range(zb.min(),zb.max()+1):nr|=(zb==q)&(cv2.dilate((abs(Sb-q)<=1).astype(np.uint8),np.ones((61,9),np.uint8))>0)
    z[~nr&(z>30)&(v<K_HZ-6)]=400;gg=np.where(np.isfinite(g),g,1e6)
    t=np.clip((.16-abs(np.log(z/gg)))/.08,0,1)*(gg<90);z=1/((1-t)/z+t/np.maximum(gg,.5));z=z.astype(np.float32)
    for _ in range(2):   # no half-way depths at the edge of a post: near or far, nothing between
        a,b=cv2.erode(z,np.ones((5,5),np.uint8)),cv2.dilate(z,np.ones((5,5),np.uint8));z=np.where(b>a*1.3,np.where(z*z<a*b,a,b),z)
    return z,e
if __name__=='__main__':
    from ultralytics import YOLO;import torch;torch.set_num_threads(2)
    s=sys.argv[1];part=int(sys.argv[2]);os.makedirs(f'p{s}',exist_ok=True);so=ort.SessionOptions();so.intra_op_num_threads=2;so.enable_cpu_mem_arena=False;so.enable_mem_pattern=False
    dav=ort.InferenceSession('models/dav2s.onnx',so);lama=ort.InferenceSession('models/lama.onnx',so);seg=YOLO('../dayl/yolo11l-seg.pt');os.nice(5)
    J=[(c,f) for f in range(80) for c in CAM[:3+2*(f%3==0)]][part::2]
    for c,f in J:
        o=f'p{s}/{c}_{f:02d}'
        if os.path.exists(o+'.d.npy'):continue
        if os.path.exists(o+'.npz') and os.path.exists(o+'.jpg'):np.save(o+'.d.npy',monod(cv2.imread(o+'.jpg'),dav).astype(np.float32));continue
        im=cv2.imread(f'D/{s}/camera/{c}/{f:02d}.jpg');r=seg.predict(im,imgsz=1280,conf=.12,classes=[0,1,2,3,5,7],retina_masks=False,verbose=False)[0];m=np.zeros((H,W),np.uint8)
        if r.masks is not None:
            from ultralytics.utils.ops import scale_masks
            ms=scale_masks(r.masks.data[None].float(),(H,W))[0].cpu().numpy()
            for q,b in zip(ms,r.boxes.xyxy.cpu().numpy()):
                q=(q>.5).astype(np.uint8)*255;h=int(b[3]-b[1])//2;k=max(7,h//9)|1;q=cv2.dilate(q,np.ones((k,k),np.uint8));e=max(3,int(h*.2));m|=q|cv2.dilate(q,np.ones((e,1),np.uint8),anchor=(0,e-1))
        cl=im
        if m.any():
            x=cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255;l=lama.run(None,{'image':x,'mask':(cv2.resize(m,(512,512))>40).astype(np.float32)[None,None]})[0][0].transpose(1,2,0)[:,:,::-1]
            l=l*255 if l.max()<=1.5 else l;l=cv2.resize(np.clip(l,0,255).astype(np.uint8),(1920,1080),interpolation=cv2.INTER_CUBIC);a=cv2.GaussianBlur(cv2.resize(m,(1920,1080)),(0,0),2)[...,None]/255.;cl=(im*(1-a)+l*a).astype(np.uint8)
        cv2.imwrite(o+'.jpg',cl,[1,95]);np.savez(o+'.npz',m=m);np.save(o+'.d.npy',monod(cl,dav).astype(np.float32));print(c,f,flush=True)
