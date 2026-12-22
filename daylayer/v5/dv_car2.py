"""cars as real pictures on a 3D shape: while a car is ahead we see tonight's picture; when it leaves the camera the same picture stays on it"""
import numpy as np,cv2,ctypes
from dv_eye import *
import dv_eye as E
from scipy import ndimage
PTR=lambda a,c=ctypes.c_float:a.ctypes.data_as(ctypes.POINTER(c))
def zpin(M,mesh,i):
    V,F,C,N=mesh;A=np.linalg.inv(pose(i))@M;v=np.ascontiguousarray((V@A[:3,:3].T+A[:3,3]).astype(np.float32));n=np.ascontiguousarray((N@A[:3,:3].T).astype(np.float32));rgb=np.zeros((H,W,3),np.float32);z=np.full((H,W),1e9,np.float32)
    car3d.lib.draw(len(F),PTR(F,ctypes.c_int),PTR(v),PTR(n),PTR(C),PTR(np.array([K[0,0],K[0,2],K[1,2]],np.float32)),PTR((-A[:3,1]).astype(np.float32)),W,H,PTR(rgb),PTR(z));return z
@lru_cache(400)
def zcar(c,i): return zpin(CARS[c][2],CARS[c][1],i)
@lru_cache(8)
def night3(i):
    """tonight's picture with the measured car shapes as depth, so cars move rigidly between two camera pictures"""
    im,z,lift,car,ppl=night(i)[:5];zz=np.full((H,W),1e9,np.float32)
    for c,(q,m,M) in enumerate(CARS):
        d=np.linalg.inv(pose(i))@M[:,3]
        if 1<d[2]<45 and abs(d[0])<d[2]*1.2+3 and q['first']<=ts[i]+.01:zz=np.minimum(zz,zcar(c,i))
    ok=zz<1e8;m=cv2.resize(car,(W,H))>60
    if ok.any():
        d,(a,b)=ndimage.distance_transform_edt(~ok,return_indices=True);near=zz[a,b];use=m&(d<14);z=z.copy();z[use]=near[use]
    return im,z,lift,car,ppl
def inside(c,i):
    p=proj(CARS[c][2],i);return p is not None and p[0]>5 and p[2]<W-6 and p[3]<H-4
@lru_cache(4000)
def best(c,i):
    """last picture in which the whole car was still in the frame"""
    for j in range(i,max(139,i-40),-1):
        if ts[j]>=CARS[c][0]['first'] and inside(c,j) and proj(CARS[c][2],j)[4]<25:return j
    return None
def texcars(T,t,a,ss=1):
    inv=np.linalg.inv(T);w,h=PW,PH;out=np.zeros((h,w,3),np.float32);Z=np.full((h,w),1e9,np.float32);Wt=np.zeros((h,w),np.float32);cut=np.zeros((h,w),np.float32);sh=np.zeros((h,w),np.float32);n=0
    for ci,(c,(V,F,C,N),M) in enumerate(CARS):
        if t<c['first']:continue
        A=inv@M;d=A[:3,3];r=np.hypot(d[0],d[2]);tc=np.arctan2(d[0],d[2])
        if r>17 or abs(tc)>np.radians(128):continue
        v=V@A[:3,:3].T+A[:3,3];rr=np.hypot(v[:,0],v[:,2]);an=(np.arctan2(v[:,0],v[:,2])-tc+np.pi)%(2*np.pi)-np.pi
        if rr.min()<.55 or np.abs(an).max()>2.2:continue
        o=np.abs(an+tc).max();we=float(np.clip((o-.40)/.17,0,1));we=we*we*we*(we*(6*we-15)+10)
        if we<=0:continue
        ca,sa=np.cos(tc),np.sin(tc);Rm=np.array([[ca,0,-sa],[0,1,0],[sa,0,ca]]);nn=np.ascontiguousarray((N@A[:3,:3].T@Rm.T).astype(np.float32));up_=(Rm@(-A[:3,1])).astype(np.float32);vv=np.ascontiguousarray(np.stack([an*rr,v[:,1],rr],1).astype(np.float32))
        k=2;rgb=np.zeros((h*k,w*k,3),np.float32);z=np.full((h*k,w*k),1e9,np.float32);car3d.lib.draw(len(F),PTR(F,ctypes.c_int),PTR(vv),PTR(nn),PTR(C),PTR(np.array([D_*k,(tc+HALFA)*D_*k-.5,UP*D_*k-.5],np.float32)),PTR(up_),w*k,h*k,PTR(rgb),PTR(z))
        al=cv2.resize((z<1e8).astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)
        if al.max()<.1:continue
        col=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)/np.maximum(al,1e-3)[...,None];zf=z[::k,::k].copy();ok=zf<1e8
        j=best(ci,a)
        if j is not None and ok.any():       # put tonight's last full picture of this car on its shape
            ys,xs=np.nonzero(ok);th_=(xs+.5)/D_-HALFA;e_=(ys+.5)/D_-UP;q=zf[ys,xs];X=np.stack([np.sin(th_)*q,e_*q,np.cos(th_)*q,np.ones_like(q)],0);Y=np.linalg.inv(pose(j))@T@X;zz=np.maximum(Y[2],.3)
            mu=(K[0,0]*Y[0]/zz+K[0,2]).astype(np.float32);mv=(K[1,1]*Y[1]/zz+K[1,2]).astype(np.float32);im=night(j);g=lambda s,f=1:cv2.remap(s,((mu+.5)*S2-.5).reshape(-1,1)[:32000] if 0 else ((mu+.5)*S2-.5)[None],((mv+.5)*S2-.5)[None],cv2.INTER_LINEAR,borderMode=0)[0] if mu.size<32000 else np.concatenate([cv2.remap(s,((mu[b:b+32000]+.5)*S2-.5)[None],((mv[b:b+32000]+.5)*S2-.5)[None],cv2.INTER_LINEAR,borderMode=0)[0] for b in range(0,mu.size,32000)])
            ph=g(im[2]).astype(np.float32);ms=g(im[3]).astype(np.float32)/255.;zs=zcar(ci,j);ui=np.clip(np.rint(mu),0,W-1).astype(int);vi=np.clip(np.rint(mv),0,H-1).astype(int);vis=(np.abs(zs[vi,ui]-Y[2])<.35+.02*Y[2]).astype(np.float32)*np.clip(ms*1.4-.2,0,1)
            wm=np.zeros((h,w),np.float32);wm[ys,xs]=vis;wm=cv2.GaussianBlur(cv2.erode(wm,np.ones((3,3))),(0,0),3)*ok;pi=np.zeros((h,w,3),np.float32);pi[ys,xs]=ph*vis[:,None];ps=cv2.GaussianBlur(pi,(0,0),1.);wv=np.zeros((h,w),np.float32);wv[ys,xs]=vis;ps/=np.maximum(cv2.GaussianBlur(wv,(0,0),1.),.05)[...,None]
            col=col*(1-.86*wm)[...,None]+ps*(.86*wm)[...,None]
        front=(zf<Z)|(~ok&(al>.05)&(Z>1e8));m=al*front;out=out*(1-m)[...,None]+col*m[...,None];Wt=Wt*(1-m)+we*m;Z=np.where(ok&(zf<Z),zf,Z);n+=1
        # the live picture of this same car leaves at the same pace
        x0,x1=(an.min()+tc+HALFA)*D_,(an.max()+tc+HALFA)*D_;y0,y1=(v[:,1]/rr).min(),(v[:,1]/rr).max();px=(x1-x0)*.1+10;b=np.zeros((h,w),np.float32);cv2.rectangle(b,(int(x0-px),int((y0+UP)*D_-24)),(int(x1+px),int((y1+UP)*D_+24)),we,-1);cut=np.maximum(cut,b)
        gq=np.array([[sx*.98,0,sz*2.2] for sx,sz in((-1,-1),(-1,0),(-1,1),(1,1),(1,0),(1,-1))])@A[:3,:3].T+A[:3,3];gr=np.maximum(np.hypot(gq[:,0],gq[:,2]),.8);ga=np.arctan2(gq[:,0],gq[:,2])
        if np.ptp(ga)<2.5:cv2.fillPoly(sh,[np.int32(np.stack([(ga+HALFA)*D_,(gq[:,1]/gr+UP)*D_],1)*8)],we,cv2.LINE_AA,3)
    return (out,Wt,cv2.GaussianBlur(sh,(0,0),6),cv2.GaussianBlur(cut,(0,0),5)) if n else None
