"""Day view v3: a virtual camera above and behind our own car, in daylight, made from a night drive.
Street: daytime photos. Parked cars: tonight's camera a moment earlier (memory). People and bikes: tonight's camera now."""
import sys,numpy as np,cv2
import dv_render as R
from dv_render import *
def Tego(a,s):
    b=min(a+1,len(rows)-1);A,B=pose(a),pose(b);T=np.eye(4)
    T[:3,:3]=Slerp([0,1],Rot.from_matrix([A[:3,:3],B[:3,:3]]))([s]).as_matrix()[0];T[:3,3]=(1-s)*A[:3,3]+s*B[:3,3];return T
def virt(T,back,up_,pitch):
    O=np.eye(4);c,s=np.cos(np.radians(-pitch)),np.sin(np.radians(-pitch));O[:3,:3]=[[1,0,0],[0,c,-s],[0,s,c]];O[:3,3]=[0,-up_,-back];return T@O
def bracket(inv,poses,rng):
    f=[((inv@poses[j])[2,3],j) for j in rng if np.linalg.norm((inv@poses[j])[:3,3])<16]
    bk=max([x for x in f if x[0]<=0],default=None);ah=min([x for x in f if x[0]>0],default=None)
    if bk and ah: w=-bk[0]/(ah[0]-bk[0]+1e-6);w=np.clip((w-.3)/.4,0,1);w=w*w*(3-2*w);return [(bk[1],1-w),(ah[1],w)]
    return [((bk or ah)[1],1.)]
NP={i:pose(i) for i in range(140,237)}
k_=lambda x:np.clip((np.clip(x,0,1)-.15)/.6,0,1)[...,None]
def chase(a,s,back=6.5,up_=2.3,pitch=9,day_only=False):
    T=Tego(a,s);Vw=virt(T,back,up_,pitch);inv=np.linalg.inv(Vw);flat=np.linalg.inv(virt(T,back,0,0))
    D=np.zeros((H*S2,W*S2,3),np.float32);t=0
    for j,w in bracket(flat,DP,DJ):
        if w>.01: im,z=day(j);D+=w*rm(im,flow(z,inv@DP[j])).astype(np.float32);t+=w
    D/=t
    if day_only:return D.astype(np.uint8)
    L=np.zeros_like(D);C=np.zeros(D.shape[:2],np.float32)
    for i,q in bracket(flat,NP,[i for i in NP if i<=a]):   # only pictures already taken
        if q<.01:continue
        im,z,lift,car,ppl=night(i)[:5];m=flow(z,inv@NP[i]);c=rm(car,m,0)/255.*q;L+=rm(lift,m)*c[...,None];C+=c
    # people and bikes, now, in our own camera's picture first
    LP=np.zeros_like(D);P=np.zeros(D.shape[:2],np.float32);Z=P.copy();wp=np.clip((s-.35)/.3,0,1)
    for i,qp in((a,1-wp),(a+1,wp)):
        if qp<.01:continue
        im,z,lift,car,ppl=night(i)[:5];m=move(i,i==a,s if i==a else 1-s) if 0<s<1 else (up(U,1)*S2+.5,up(V,1)*S2+.5)
        p=rm(ppl,m,0)/255.*qp;LP+=rm(lift,m)*p[...,None];Z+=cv2.remap(up(z,1),m[0],m[1],1,borderMode=1)*p;P+=p
    obj=LP/np.maximum(P,.05)[...,None];Z/=np.maximum(P,.05)
    n,l,st,_=cv2.connectedComponentsWithStats((P>.3).astype(np.uint8));K2=K.copy();K2[:2]*=S2;ppl=[]
    M=inv@T
    for q in range(1,n):
        if st[q,4]<250:continue
        z=float(np.median(Z[l==q]))
        # flat cut-out standing at distance z
        G=K2@np.c_[M[:3,:2],(M[:3,2]*z+M[:3,3])/z]@np.linalg.inv(K2)
        mk=(cv2.dilate((l==q).astype(np.uint8),np.ones((5,5)))*P).astype(np.float32)
        ppl.append((z,cv2.warpPerspective(obj,G,(W*S2,H*S2)),cv2.warpPerspective(mk,G,(W*S2,H*S2))))
    out=D
    Lc=L/np.maximum(C,.05)[...,None];al=k_(C)
    sh=np.roll(cv2.GaussianBlur(al[...,0],(0,0),7),10,0);sh[:10]=0
    out=out*(1-.4*(sh*(1-al[...,0]))[...,None]);out=out*(1-al)+Lc*al
    amber=np.array([20,165,255],np.float32)
    for z,o,p in sorted(ppl,key=lambda x:-x[0]):
        a_=k_(p);out=out*(1-a_)+o*a_;pm=a_[...,0].astype(np.float32);big=cv2.dilate(pm,np.ones((7,7)));ring=cv2.GaussianBlur(np.clip(big-pm,0,1),(0,0),1.1)
        glow=np.clip(cv2.GaussianBlur(big,(0,0),12)-pm,0,1)*.45;k=np.clip(np.maximum(ring*1.1,glow),0,1)[...,None];out=out*(1-k)+amber*k
    return np.clip(out,0,255).astype(np.uint8)
if __name__=='__main__':
    r=[]
    for a,s in((156,.4),(180,.5),(191,.3),(205,.3),(222,.6),(229,.2)): r.append(chase(a,s))
    r+= [chase(191,.3,9,4.5,18),chase(205,.3,9,4.5,18)]
    cv2.imwrite('look/chase.jpg',cv2.resize(np.vstack([np.hstack(r[i:i+2]) for i in range(0,8,2)]),None,fx=.6,fy=.6,interpolation=3))
