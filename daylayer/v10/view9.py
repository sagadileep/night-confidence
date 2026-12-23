from day2 import *
from functools import lru_cache
from scipy.spatial.transform import Rotation as Ro,Slerp
VS=1.5;VW,VH=1920,840;KV=np.array([KR[0]*VS,KR[1]*VS,KR[2]*VS+.25,KR[3]*VS+.25])
NI=sorted(NT);SL=Slerp(NI,Ro.from_matrix([NT[i][:3,:3] for i in NI]));NP=np.array([NT[i][:3,3] for i in NI])
def eye(n):
    n=float(np.clip(n,NI[0],NI[-1]));M=np.eye(4);M[:3,:3]=SL(n).as_matrix();M[:3,3]=[np.interp(n,NI,NP[:,k]) for k in range(3)];return M
DI=[i for i in sorted(DT) if 9218<=i<=9392 and (i<9340 or i%2==0) and os.path.exists(f'd/{i}.ok')];DY=np.array([DT[i][1,3] for i in DI])
@lru_cache(12)
def src(i):
    im=cv2.imread(f'd/{i}.x.jpg');im=cv2.resize(cv2.imread(f'd/{i}.jpg'),(2*W,2*H),interpolation=cv2.INTER_CUBIC) if im is None else im;z=np.load(f'd/{i}.y.npy').astype(np.float32);y,x=np.mgrid[0:H,0:W];e=np.clip(np.minimum(np.minimum(x,W-1-x),np.minimum(y,H-1-y))/50.,0,1).astype(np.float32);return im,z,e,RY*z[...,None]
def one(i,E):
    im,z,e,P=src(i);T=np.linalg.inv(E)@DT[i];Q=P@T[:3,:3].T.astype(np.float32)+T[:3,3].astype(np.float32);Z,U,V=warp(Q,z,KV,VW,VH);Z2,U2,V2=warp(Q,z,KV,VW,VH,1e9);h=Z>1e8;Z[h],U[h],V[h]=Z2[h],U2[h],V2[h]
    ok=(Z<1e8);w=cv2.remap(e,U,V,1)*ok;return cv2.remap(im,U*2+.5,V*2+.5,cv2.INTER_CUBIC,borderMode=1).astype(np.float32),Z,ok,w
def tone(i,E):return 0
def day(E):
    o=DY-E[1,3];bk=[k for k in range(len(DI)) if o[k]<=.02];k=bk[-1];f=float(np.clip(-o[k]/.1,0,1));f=f*f*(3-2*f);im,z,ok,w=one(DI[k],E);w=np.clip(w*3,0,1)
    S=[]
    if f<1 and k:S.append((1-f,k-1))
    if S:
        a,za,oa,wa=one(DI[k-1],E);m=(f+(1-f)*(~oa))[...,None].astype(np.float32);im=im*m+a*(1-m);z=np.where(f>.5,z,np.where(oa,za,z));w=np.maximum(w*m[...,0],np.clip(wa*3,0,1)*(1-m[...,0]));ok=ok|oa
    if (w<.98).any():       # edges the picture does not reach: an earlier picture, seen from further back
        for q in(k-3,k-7):
            if q<0:continue
            a,za,oa,wa=one(DI[q],E);wa=np.clip(wa*3,0,1);t=((1-w)*wa)[...,None];g=np.clip((im.mean((0,1))+5)/(a.mean((0,1))+5),.8,1.25);im=im*(1-t)+a*g*t;z=np.where((w<.3)&oa,za,z);w=np.maximum(w,wa)
    return np.clip(im,0,255),z.astype(np.float32),w>.05
if __name__=='__main__':
    R=[];t0=time.time()
    for n in(10285,10310.5,10335.4,10360,10372.5,10380):
        o,z,h=day(eye(n));print(n,round(1-h.mean(),4),round(time.time()-t0,1));R.append(cv2.resize(o,(960,420),interpolation=3))
    cv2.imwrite('v.jpg',np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
