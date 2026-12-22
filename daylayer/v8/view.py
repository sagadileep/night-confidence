import ctypes,numpy as np,cv2,os,glob
from functools import lru_cache
from prep import cam,Kc,rays,CAM,R,W as SW,H as SH
L=ctypes.CDLL('./warp.so');fp=lambda a:a.ctypes.data_as(ctypes.c_void_p)
PW,PH,F=1920,720,1920/np.radians(120);PX,PY=PW/2,300.;Q=1   # view: 120 degrees wide; geometry at half size
def warp(P,z,use,thr=1.12):
    w,h=PW//Q,PH//Q;Z=np.full((h,w),1e9,np.float32);U=np.zeros_like(Z);V=np.zeros_like(Z);P=np.ascontiguousarray(P,np.float32)
    L.warp(SW,SH,fp(P),fp(np.ascontiguousarray(z)),None if use is None else fp(np.ascontiguousarray(use)),ctypes.c_float(thr),w,h,ctypes.c_float(F/Q),ctypes.c_float((PX-.5)/Q),ctypes.c_float((PY-.5)/Q),fp(Z),fp(U),fp(V));return Z,U,V
up=lambda m,i=cv2.INTER_LINEAR:m if m.shape[:2]==(PH,PW) else cv2.resize(m,(PW,PH),interpolation=i)
def rd(im,U,V):return cv2.remap(im,up(U)*2+.5,up(V)*2+.5,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def boxes(s,c,f):
    """where that day's cars and people were, from the dataset's boxes: never show them"""
    from safe import load
    d=load(f'D/{s}/annotations/cuboids/{f:02d}.pkl.gz');d=d[~d.label.str.contains('Sign|Cone|Barrier|Pylon|Container|Building|Pole')];M=cam(s,c,f);K=Kc(s,c);m=np.zeros((SH,SW),np.uint8)
    for x,y,z,w,h,e,yw in d[['position.x','position.y','position.z','dimensions.x','dimensions.y','dimensions.z','yaw']].values.astype(float):
        if np.hypot(x-M[0,3],y-M[1,3])>(26 if e>1.2 and max(w,h)>2.5 else 40):continue
        w,h,e=w+.12,h+.12,e*.97;q=[]
        for a in np.linspace(-.5,.5,7):
            for b in np.linspace(-.5,.5,5):
                for g in(-.5,.5):q.append([a*w,b*h,g*e])
        q=np.array(q);cs,sn=np.cos(yw),np.sin(yw);p=np.c_[q[:,0]*cs-q[:,1]*sn+x,q[:,0]*sn+q[:,1]*cs+y,q[:,2]+z];p=(p-M[:3,3])@M[:3,:3];p=p[p[:,2]>.35]
        if len(p)<4:continue
        u=np.c_[(K[0]*p[:,0]/p[:,2]+K[2])/2,(K[1]*p[:,1]/p[:,2]+K[3])/2].clip(-3000,3000);cv2.fillConvexPoly(m,cv2.convexHull(np.int32(u)),255)
    return cv2.dilate(m,np.ones((9,9),np.uint8))
@lru_cache(44)
def src(s,c,f):
    a=np.load(f'p{s}/{c}_{f:02d}.npz');im=cv2.imread(f'p{s}/{c}_{f:02d}.jpg');m=a['m'];y,x=np.mgrid[0:SH,0:SW];e=np.minimum(np.minimum(x,SW-1-x),np.minimum(y,SH-1-y))/60.;fe=np.clip(e,0,1).astype(np.float32)
    z_=a['z'];nr=(z_<35).astype(np.uint8);nr[int(SH*.52):]=0;gd=(cv2.dilate(nr,np.ones((13,17),np.uint8))>0)&(z_>60);w=fe*np.where(gd,.01,1).astype(np.float32)*np.where(cv2.dilate(m,np.ones((5,5),np.uint8))>0,.004,1).astype(np.float32);K=Kc(s,c);w=w*np.where((boxes(s,c,f)>0)&(m==0),.0005,1).astype(np.float32);return im,a['z'],cv2.GaussianBlur(w,(0,0),1)*(fe>0),rays(K)*a['z'][...,None],cam(s,c,f),K
GAIN={}
def day(s,E,pick,sharp=3,gains=True):
    """E: camera-to-world of the eye (axes like the front camera) in the day drive's world"""
    I=np.linalg.inv(E);S=[]
    for c,f in pick:
        im,z,w,P,M,K=src(s,c,f);T=I@M;Z,U,V=warp(P@T[:3,:3].T.astype(np.float32)+T[:3,3].astype(np.float32),z,None);g=Z<1e8
        ww=cv2.remap(w,U,V,cv2.INTER_LINEAR)*g;sz=cv2.remap(z,U,V,cv2.INTER_LINEAR);res=K[0]*Z/np.maximum(sz,.5)/F    # how sharp the source is here
        d=np.linalg.norm(T[:3,3]);ww=ww*np.clip(res,.05,1.6)**1.5*np.exp(-d/9)
        S.append((Z,ww.astype(np.float32),rd(im,U,V).astype(np.float32)*GAIN.get((s,c),np.ones(3,np.float32))))
    # agree on the surface: weighted nearest cluster
    Zs=np.stack([a[0] for a in S]);Ws=np.stack([a[1] for a in S]);strong=Ws>.02*Ws.max(0);zn=np.where(strong,Zs,1e9).min(0);Ws=Ws*np.where(Zs<zn*1.12+.3,1,1e-3)
    Ws=Ws/np.maximum(Ws.max(0),1e-9);Ws=Ws**sharp;tot=np.zeros((PH,PW),np.float32);out=np.zeros((PH,PW,3),np.float32)
    for k,(Z,_,im) in enumerate(S):
        w=up(cv2.GaussianBlur(Ws[k],(0,0),1.2));out+=im*w[...,None];tot+=w
    has=tot>1e-4;out/=np.maximum(tot,1e-4)[...,None];z=np.where(strong.any(0),(Zs*(Ws+1e-9)).sum(0)/(Ws+1e-9).sum(0),1e9).astype(np.float32);return out,has,z
def fill(im,has):
    if has.all():return im
    h=(~has).astype(np.uint8);sm=cv2.resize(im,(PW//8,PH//8),interpolation=cv2.INTER_AREA);hs=cv2.resize(has.astype(np.float32),(PW//8,PH//8),interpolation=cv2.INTER_AREA);out=np.zeros_like(sm);dn=np.zeros(hs.shape,np.float32);v=sm*(hs>.99)[...,None];w=(hs>.99).astype(np.float32)
    for s in(1.5,4,10,30,90):
        a=cv2.GaussianBlur(v,(0,0),s);b=cv2.GaussianBlur(w,(0,0),s);t=np.clip(b/.15,0,1)*(1-dn);out+=a/np.maximum(b,1e-6)[...,None]*t[...,None];dn+=t
    out/=np.maximum(dn,1e-6)[...,None];a=cv2.GaussianBlur(cv2.dilate(h,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)[...,None];return im*(1-a)+up(out)*a
G0=None
def gains(s,fr):
    """one brightness/colour factor per picture, from the ground spots that several pictures share"""
    from prep import gz
    g=np.load(f'ground_{s}.npz');A=[];B=[];rows=[];ks=[]
    for c,f in fr:
        im,z,w,P,M,K=src(s,c,f);X=P[::3,::3]@M[:3,:3].T.astype(np.float32)+M[:3,3].astype(np.float32);small=cv2.GaussianBlur(cv2.resize(im,(SW,SH),interpolation=cv2.INTER_AREA),(0,0),2)[::3,::3];ww=w[::3,::3]
        k=(abs(X[...,2]-gz((g['g'],g['o']),X[...,0],X[...,1]))<.12)&(ww>.5)&(z[::3,::3]<25);q=np.floor(X[k][:,:2]/.6).astype(int);rows.append((q[:,0]*100003+q[:,1],np.log(small[k].astype(float)+4)));ks.append((s,c,f))
    al=np.concatenate([r[0] for r in rows]);u,inv=np.unique(al,return_inverse=True);si=np.concatenate([np.full(len(r[0]),i) for i,r in enumerate(rows)]);v=np.concatenate([r[1] for r in rows]);gn=np.zeros((len(ks),3))
    for _ in range(60):
        for ch in range(3):
            r=v[:,ch]-gn[si,ch];a=np.bincount(inv,r)/np.maximum(np.bincount(inv),1);e=v[:,ch]-a[inv];gn[:,ch]=np.bincount(si,e*(abs(e)<1),len(ks))/np.maximum(np.bincount(si,abs(e)<1,len(ks)),1)*.98
        gn-=np.mean([gn[i] for i,k in enumerate(ks) if k[1]=='front_camera'],0)
    for k,q in zip(ks,gn):GAIN[k]=np.exp(-q).astype(np.float32)
    return {k:np.round(GAIN[k],2) for k in ks}
PRI=dict(front_camera=1.,front_left_camera=.25,front_right_camera=.25,left_camera=.05,right_camera=.05)
def day2(s,E,pick):
    """two-band blend: colours change slowly between pictures, details come from the best picture only"""
    I=np.linalg.inv(E);S=[]
    for c,f in pick:
        im,z,w,P,M,K=src(s,c,f);T=I@M;Z,U,V=warp(P@T[:3,:3].T.astype(np.float32)+T[:3,3].astype(np.float32),z,None);g=Z<1e8;sz=cv2.remap(z,U,V,cv2.INTER_LINEAR);res=K[0]*Z/np.maximum(sz,.5)/F;al=(M[:3,3]-E[:3,3])@E[:3,2]
        g=cv2.erode(g.astype(np.uint8),np.ones((5,5),np.uint8));q=cv2.remap(w,U,V,cv2.INTER_LINEAR)*g;best=q.copy() if not S else np.maximum(best,q)
        S.append((Z,(q*PRI[c]*np.clip(res,.1,1.2)**1.2*np.exp(-abs(al)/1.1)).astype(np.float32),rd(im,U,V)))
    Zs=np.stack([a[0] for a in S]);Ws=np.stack([a[1] for a in S]);mx=Ws.max(0);zn=np.where(Ws>.35*mx,Zs,1e9).min(0);gate=np.where(Zs<zn*1.15+.4,1,1e-3)
    sm=np.stack([cv2.GaussianBlur(np.sqrt(w),(0,0),3) for w in Ws])*(Ws>0)+1e-3*np.sqrt(Ws);W1=(sm*gate);W1=(W1/np.maximum(W1.max(0),1e-12))**6*(mx>1e-9)
    hi=np.zeros((PH,PW,3),np.float32);t1=np.zeros((PH,PW),np.float32);lw=(PW//8,PH//8);lo=np.zeros((PH//8,PW//8,3),np.float32);t2=np.zeros(lo.shape[:2],np.float32)
    for k,(Z,_,im) in enumerate(S):
        if W1[k].max()<1e-3:continue
        gk=GAIN.get((s,)+tuple(pick[k]),1);im=np.clip(im*gk,0,255).astype(np.float32);v=(Zs[k]<1e8).astype(np.float32);vb=cv2.resize(v,lw,interpolation=cv2.INTER_AREA);sml=cv2.resize(im*up(v)[...,None],lw,interpolation=cv2.INTER_AREA)
        b=cv2.GaussianBlur(sml,(0,0),5)/np.maximum(cv2.GaussianBlur(vb,(0,0),5),.05)[...,None];w2=cv2.GaussianBlur(cv2.resize(W1[k].astype(np.float32),lw,interpolation=cv2.INTER_AREA),(0,0),7)*np.clip(cv2.GaussianBlur(vb,(0,0),5)*2-1,.02,1);lo+=b*w2[...,None];t2+=w2
        w=up(cv2.GaussianBlur(W1[k].astype(np.float32),(0,0),1.));hi+=(im-up(b))*w[...,None];t1+=w
    lo/=np.maximum(t2,1e-5)[...,None];has=(t1>.12)&~((best<.0012)&(np.where(mx>1e-9,(Zs*W1).sum(0)/np.maximum(W1.sum(0),1e-9),1e9)<22));out=hi/np.maximum(t1,.05)[...,None]+up(lo);return out,has,np.where(mx>1e-9,(Zs*W1).sum(0)/np.maximum(W1.sum(0),1e-9),1e9).astype(np.float32)
def fill(im,has,z):
    """small gaps: colour of the farther things around them, never of the thing in front"""
    if has.all():return im
    sz=(PW//4,PH//4);h=has.astype(np.float32)*np.clip(up(np.minimum(z,400))/60,.03,1)**1.5;h[int(PY)+60:]=has[int(PY)+60:];v=cv2.resize(im*h[...,None],sz,interpolation=cv2.INTER_AREA);w=cv2.resize(h,sz,interpolation=cv2.INTER_AREA);out=np.zeros_like(v);dn=np.zeros(w.shape,np.float32)
    for s in(1.5,4,10,30,90):
        a=cv2.GaussianBlur(v,(0,0),s);b=cv2.GaussianBlur(w,(0,0),s);t=np.clip(b/.12,0,1)*(1-dn);out+=a/np.maximum(b,1e-6)[...,None]*t[...,None];dn+=t
    out/=np.maximum(dn,1e-6)[...,None];a=cv2.GaussianBlur(cv2.dilate((~has).astype(np.uint8),np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)[...,None];return im*(1-a)+up(out)*a
