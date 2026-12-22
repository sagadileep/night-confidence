"""the driver's eyes: a wide picture around the head. Front from the nearest daytime photos, sides from photos taken a little earlier,
which looked at the same wall and kerb. Every photo fades out towards its own border, so there are no hard edges."""
import numpy as np,cv2
from dv_view3 import *
HALFA=np.radians(78);D_=760;PW=int(2*HALFA*D_)//2*2;UP,DN=.46,.52;PH=int((UP+DN)*D_)//2*2
C4=2;pw,ph=PW//C4,PH//C4                        # geometry at 1/2 size
th=(np.arange(pw)+.5)*C4/D_-HALFA;yy=(np.arange(ph)+.5)*C4/D_-UP
TH_,YY=np.meshgrid(th,yy);PR=np.stack([np.sin(TH_),YY,np.cos(TH_)],-1).astype(np.float32)   # points at horizontal distance 1
def to_pano(X):
    r=np.hypot(X[...,0],X[...,2]);return (np.arctan2(X[...,0],X[...,2])+HALFA)*D_/C4-.5,(X[...,1]/np.maximum(r,1e-3)+UP)*D_/C4-.5,r
def pflow(z,M):
    """where in a photo (at camera-to-eye transform M) each direction of the eye looks; plus how far that spot is"""
    Y=(RAY*z[...,None])@M[:3,:3].T+M[:3,3];u,v,r=to_pano(Y);ok=(r>.5)&(u>-2)&(u<pw+2)&(v>-2)&(v<ph+2)
    s=np.argsort(-r[ok]);u,v,q=u[ok][s],v[ok][s],r[ok][s];t=np.zeros((ph,pw),np.float32)
    for du in(-.6,.6):
        for dv in(-.6,.6):
            a=np.rint(u+du).astype(int);b=np.rint(v+dv).astype(int);k=(a>=0)&(a<pw)&(b>=0)&(b<ph);t[b[k],a[k]]=q[k]
    hole=t==0;inv=np.where(hole,0,1/np.maximum(t,.4)).astype(np.float32);wt=(~hole).astype(np.float32);out=np.zeros_like(inv);done=np.zeros_like(hole)
    for s_ in(1.5,4,10,30,90):
        a=cv2.GaussianBlur(inv,(0,0),s_);b=cv2.GaussianBlur(wt,(0,0),s_);k=hole&~done&(b>(.06 if s_<90 else -1));out[k]=(a/np.maximum(b,1e-6))[k];done|=k
    t=np.where(hole,1/np.maximum(out,1/300),t).astype(np.float32);t=cv2.medianBlur(t,5);t=1/cv2.GaussianBlur(1/t,(0,0),1.2)
    I=np.linalg.inv(M);X=(PR*t[...,None])@I[:3,:3].T+I[:3,3];zz=X[...,2];z2=np.maximum(zz,.15);mx=(K[0,0]*X[...,0]/z2+K[0,2]).astype(np.float32);my=(K[1,1]*X[...,1]/z2+K[1,2]).astype(np.float32)
    e=np.minimum(np.minimum(mx-4,W-5-mx)/70,np.minimum(my-3,H-4-my)/40);e=np.where(zz>.4,np.clip(e,0,1),0).astype(np.float32);cover=np.clip(cv2.GaussianBlur(wt,(0,0),3)*1.6-.2,0,1)
    f=lambda m:(cv2.resize(m,(PW,PH),interpolation=cv2.INTER_LINEAR)+.5)*S2-.5
    return f(mx),f(my),cv2.resize(e*e*(3-2*e)*(.15+.85*cover),(PW,PH),interpolation=cv2.INTER_LINEAR),t
def plate(T):
    """the empty daytime street around the eye"""
    inv=np.linalg.inv(T);acc=np.zeros((PH,PW,3),np.float32);free=np.ones((PH,PW),np.float32);f=sorted(((inv@DP[j])[2,3],j) for j in DJ if np.linalg.norm((inv@DP[j])[:3,3])<26)
    dist=None
    for back in(0,3.2,6.5,10.5,16):
        L=np.zeros_like(acc);Wt=np.zeros_like(free);bk=[x for x in f if x[0]<=-back];ah=[x for x in f if x[0]>-back]
        if bk and ah:
            q=(-back-bk[-1][0])/(ah[0][0]-bk[-1][0]+1e-6);q=np.clip((q-.25)/.5,0,1);q=q*q*(3-2*q);use=[(bk[-1][1],1-q),(ah[0][1],q)]
        elif bk or ah:use=[((bk[-1] if bk else ah[0])[1],1.)]
        for j,q in use:
            if q<.01:continue
            im,z=day2(j)
            if back>0:z=cv2.morphologyEx(z,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8));z=1/cv2.GaussianBlur(1/z,(0,0),2.5)   # lamp posts lie flat on the wall in side views
            mx,my,e,t=pflow(z,inv@DP[j]);w=e*q;L+=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*w[...,None];Wt+=w
            if back==0 and (dist is None or q>.5):dist=t
        acc+=L*free[...,None];free*=1-np.clip(Wt,0,1)
        if free.max()<.01:break
    # whatever no photo ever saw: soft continuation, no streaks
    cov=1-free;x=acc.copy();w=cov.copy();S=cv2.resize(x,(PW//8,PH//8),interpolation=3);s=cv2.resize(w,(PW//8,PH//8),interpolation=3);fill=np.zeros_like(S);d=np.zeros_like(s)
    for g in(3,8,20,60):a=cv2.GaussianBlur(S,(0,0),g);b=cv2.GaussianBlur(s,(0,0),g);k=np.clip(b*4,0,1)*(1-d);fill+=a/np.maximum(b,1e-4)[...,None]*k[...,None];d+=k
    return acc+cv2.resize(fill/np.maximum(d,1e-3)[...,None],(PW,PH),interpolation=1)*free[...,None],free
if __name__=='__main__':
    import time;t=time.time();r=[]
    for a,s in((163,.4),(191,.3),(205,.3),(222,.6)):r.append(np.clip(plate(Tego(a,s))[0],0,255).astype(np.uint8))
    print(PW,PH,(time.time()-t)/4,'s/frame');cv2.imwrite('look/pano.jpg',cv2.resize(np.vstack(r),None,fx=.75,fy=.75,interpolation=3))
