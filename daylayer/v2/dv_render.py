"""Day view v2, step 2: render. The street is the morning photo; every car and person is from tonight's camera.
usage: dv_render.py FIRST LAST out.mp4 | dv_render.py --stills a:s,a:s out.jpg"""
import sys, pickle, subprocess, os
from functools import lru_cache
import numpy as np, cv2, csv
from scipy.spatial.transform import Rotation as Rot, Slerp
cv2.setNumThreads(1)
ROOT='rc/mini/2015-09-01-21-44-08/keyframes.csv'
K=np.array([[491.522003,0,322.0734865],[0,491.522003,246.939499],[0,0,1]]); H,W=384,640; S2=2
rows=[x for x in csv.DictReader(open(ROOT)) if x['northing']]
def pose(i):
    x=rows[i];M=np.eye(4);M[:3,:3]=Rot.from_quat([float(x[k]) for k in('qx','qy','qz','qw')]).as_matrix();M[:3,3]=[float(x[k]) for k in 'xyz'];return M
est=pickle.load(open('prep/est.pkl','rb'))
acc={}
for i,l in est.items():
    for j,n,T in l:
        if n>=20: acc.setdefault(j,[]).append((n,pose(i)@np.linalg.inv(T)))
DP={}
for j,l in acc.items():
    P=np.array([M[:3,3] for _,M in l]); med=np.median(P,0); keep=[(n,M) for n,M in l if np.linalg.norm(M[:3,3]-med)<1.0] or l
    w=np.array([n for n,_ in keep],float); M=np.eye(4)
    M[:3,:3]=Rot.from_matrix([m[:3,:3] for _,m in keep]).mean(weights=w).as_matrix(); M[:3,3]=np.average([m[:3,3] for _,m in keep],0,weights=w); DP[j]=M
DJ=sorted(DP); up=lambda a,f=cv2.INTER_LANCZOS4: cv2.resize(a,(W*S2,H*S2),interpolation=f)
V,U=np.mgrid[0:H,0:W].astype(np.float32); RAY=np.stack([(U-K[0,2])/K[0,0],(V-K[1,2])/K[1,1],np.ones_like(U)],-1)
@lru_cache(8)
def day(j):
    a=np.load(f'prep/d{j}.npz'); return up(a['im']),a['z']
@lru_cache(6)
def night(i):
    a=dict(np.load(f'prep/n{i}.npz')); im=a['im']; f=im.astype(np.float32)
    # tonight's objects under daylight: take out the orange street light, lift the dark parts
    g=cv2.GaussianBlur(f,(0,0),14)+6; gray=g.mean(2,keepdims=True); G=cv2.GaussianBlur(f,(0,0),90)+6; wb=f*(G.mean(2,keepdims=True)/G)**.75
    lift=np.clip(wb*np.clip(105/gray,1,5.5)**.85,0,255); lift=255*(lift/255)**.92
    lift=cv2.bilateralFilter(lift.astype(np.uint8),5,18,3)
    s=lambda m: cv2.GaussianBlur(up(m,cv2.INTER_CUBIC),(0,0),1.6)
    return up(im),a['z'],up(lift),s(a['car']),s(a['ppl']),a['ppl'],a.get('ff') if 'ff' in a else None,a['fb'] if 'fb' in a else None
def flow(z,M):
    """backward map: for each pixel of the new camera, where to read in the source picture"""
    Y=(RAY*z[...,None])@M[:3,:3].T+M[:3,3]; zz=Y[...,2]; ok=zz>.4
    uu=K[0,0]*Y[...,0]/np.maximum(zz,.4)+K[0,2]; vv=K[1,1]*Y[...,1]/np.maximum(zz,.4)+K[1,2]
    o=np.argsort(-zz[ok]); u,v,q=uu[ok][o],vv[ok][o],zz[ok][o]; t=np.zeros((H,W),np.float32)
    for du in(-.5,.5):
        for dv in(-.5,.5):
            a=np.rint(u+du).astype(int); b=np.rint(v+dv).astype(int); k=(a>=0)&(a<W)&(b>=0)&(b<H); t[b[k],a[k]]=q[k]
    hole=t==0
    if hole.any():  # normalised blur, coarse to fine, fills holes with the depth around them
        inv=np.where(hole,0,1/np.maximum(t,.4)); wt=(~hole).astype(np.float32); out=np.zeros_like(inv); done=np.zeros((H,W),bool)
        for s in(1.5,4,12,40,120):
            a=cv2.GaussianBlur(inv,(0,0),s);b=cv2.GaussianBlur(wt,(0,0),s);k=hole&~done&(b>.05 if s<120 else b>=0)
            out[k]=(a/np.maximum(b,1e-6))[k];done|=k
        t=np.where(hole,1/np.maximum(out,1/300),t)
    t=cv2.medianBlur(t,5); I=np.linalg.inv(M); X=(RAY*t[...,None])@I[:3,:3].T+I[:3,3]; z2=np.maximum(X[...,2],.2)
    mx=(K[0,0]*X[...,0]/z2+K[0,2]).astype(np.float32); my=(K[1,1]*X[...,1]/z2+K[1,2]).astype(np.float32)
    f=lambda m:(cv2.resize(m,(W*S2,H*S2),interpolation=cv2.INTER_LINEAR)+.5)*S2-.5
    return f(mx),f(my)
rm=lambda im,m,b=cv2.BORDER_REPLICATE: cv2.remap(im,m[0],m[1],cv2.INTER_CUBIC,borderMode=b)
def move(i,fwd,q):
    """people and bikes move by themselves: slide them along their own motion between two camera frames, not with the street"""
    _,_,_,_,_,m,ff,fb=night(i); f=ff if fwd else fb
    f=cv2.resize(f.astype(np.float32),(W,H)); w=(m>0).astype(np.float32); d=cv2.GaussianBlur(w,(0,0),14)+1e-4
    f=np.dstack([cv2.GaussianBlur(f[...,k]*w,(0,0),14)/d for k in(0,1)]); f*=np.clip(d/.02,0,1)[...,None]*q
    # follow the motion backwards
    mx,my=U.copy(),V.copy()
    for _ in range(4):
        g=cv2.remap(f,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); mx,my=U-g[...,0],V-g[...,1]
    e=lambda z:(cv2.resize(z,(W*S2,H*S2),interpolation=cv2.INTER_LINEAR)+.5)*S2-.5
    return e(mx),e(my)
def frame(a,s):
    b=min(a+1,len(rows)-1);Ta,Tb=pose(a),pose(b);T=np.eye(4)
    T[:3,:3]=Slerp([0,1],Rot.from_matrix([Ta[:3,:3],Tb[:3,:3]]))([s]).as_matrix()[0];T[:3,3]=(1-s)*Ta[:3,3]+s*Tb[:3,3]; inv=np.linalg.inv(T)
    # morning pictures just behind and just ahead of the car
    f=[((inv@DP[j])[2,3],j) for j in DJ if np.linalg.norm((inv@DP[j])[:3,3])<14]
    bk=max([x for x in f if x[0]<=0],default=None); ah=min([x for x in f if x[0]>0],default=None)
    if bk and ah: w=-bk[0]/(ah[0]-bk[0]+1e-6); w=w*w*(3-2*w); use=[(bk[1],1-w),(ah[1],w)]
    else: use=[((bk or ah)[1],1.)]
    D=np.zeros((H*S2,W*S2,3),np.float32)
    for j,w in use:
        if w>.01:
            im,z=day(j); D+=w*rm(im,flow(z,inv@DP[j])).astype(np.float32)
    D/=sum(w for _,w in use if w>.01)
    N=np.zeros_like(D);L=np.zeros_like(D);C=np.zeros(D.shape[:2],np.float32);P=C.copy()
    w=s*s*(3-2*s)
    LP=np.zeros_like(D); wp=np.clip((s-.35)/.3,0,1)
    for i,q,qp in((a,1-w,1-wp),(b,w,wp)):
        im,z,lift,car,ppl=night(i)[:5]
        if q>.01:
            m=flow(z,inv@pose(i)); N+=q*rm(im,m); c=rm(car,m,0)/255.*q; L+=rm(lift,m)*c[...,None]; C+=c
        if qp>.01:
            m=move(i,i==a,s if i==a else 1-s) if 0<s<1 else (up(U,cv2.INTER_LINEAR)*S2+.5,up(V,cv2.INTER_LINEAR)*S2+.5)
            p=rm(ppl,m,0)/255.*qp; LP+=rm(lift,m)*p[...,None]; P+=p
    k_=lambda x:np.clip((np.clip(x,0,1)-.15)/.6,0,1)[...,None]
    out=D*(1-k_(C))+L/np.maximum(C,.05)[...,None]*k_(C)
    al=np.maximum(k_(C),k_(P))
    sh=np.roll(cv2.resize(cv2.GaussianBlur(cv2.resize(al[...,0],(W//2,H//2)),(0,0),3),(W*S2,H*S2)),10,0); sh[:10]=0  # soft contact shadow
    out=out*(1-.35*(sh*(1-al[...,0]))[...,None])
    out=out*(1-k_(P))+LP/np.maximum(P,.05)[...,None]*k_(P)
    pm=np.clip((P-.2)/.5,0,1).astype(np.float32); big=cv2.dilate(pm,np.ones((7,7))); ring=cv2.GaussianBlur(np.clip(big-pm,0,1),(0,0),1.1)
    glow=np.clip(cv2.GaussianBlur(big,(0,0),12)-pm,0,1)*.45; amber=np.array([20,165,255],np.float32)
    k=np.clip(np.maximum(ring*1.1,glow),0,1)[...,None]; out=out*(1-k)+amber*k
    return np.clip(N,0,255).astype(np.uint8),np.clip(out,0,255).astype(np.uint8)
if __name__=='__main__':
    if sys.argv[1]=='--stills':
        r=[np.hstack(frame(int(x.split(':')[0]),float(x.split(':')[1]))) for x in sys.argv[2].split(',')]
        cv2.imwrite(sys.argv[3],cv2.resize(np.vstack(r),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA));sys.exit()
    A,B,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {W*S2*2}x{H*S2} -r 30 -i - -c:v libx264 -preset veryfast -crf 14 -threads 1 -pix_fmt yuv420p {out}.tmp.mp4'.split(),stdin=subprocess.PIPE)
    for a in range(A,B):
        n=min(30,max(1,round((int(rows[a+1]['timestamp'])-int(rows[a]['timestamp']))/1e6*30)))
        for k in range(n): p.stdin.write(np.hstack(frame(a,k/n)).tobytes())
        print(a,flush=True)
    p.stdin.close();p.wait();os.replace(out+'.tmp.mp4',out)
