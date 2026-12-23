"""after the cleaning: believable distances behind removed vehicles, and no dark blot where the car ahead was"""
from day3 import *
for i in sorted(DT):
    if not os.path.exists(f'd/{i}.ok') or os.path.exists(f'd/{i}.p'):continue
    im=cv2.imread(f'd/{i}.jpg').astype(np.float32);z=np.load(f'd/{i}.y.npy').astype(np.float32);_,z0,m=raw(i);b=cv2.dilate((m>40).astype(np.uint8),np.ones((7,7),np.uint8));b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0
    road=np.where(b[:,380:920]|~np.isfinite(z0[:,380:920]),np.nan,z0[:,380:920])
    with np.errstate(all='ignore'):
        import warnings;warnings.simplefilter('ignore');r=np.nanpercentile(road,40,axis=1)
    ok=np.isfinite(r)&(r<90)&(np.arange(H)>250);rows=np.nonzero(ok)[0]
    if len(rows):r=np.where(np.arange(H)>=rows[0],np.interp(np.arange(H),rows,r[rows]),400.);Z=np.broadcast_to(r[:,None],z.shape)
    n,lb,st,_=cv2.connectedComponentsWithStats(b.astype(np.uint8))
    for k in range(1,n):
        x,y,w,h,a=st[k];c=lb==k;lead=abs(x+w/2-650)<190
        if w>.7*h and (lead or 300<x+w/2<1000):z[c]=Z[c]
        else:z[c&((z<2)|~np.isfinite(z))]=400
        if lead and a>400:
            y0=max(y,int(y+h-max(60,.55*h)));L=cv2.GaussianBlur(im,(0,0),11);A=np.zeros((H,W),np.float32);T=im.copy()
            for v in range(y0,min(H,y+h)):
                xs=np.nonzero(c[v])[0]
                if len(xs)<4:continue
                a0,a1=max(0,xs[0]-14),min(W-1,xs[-1]+14);t=np.linspace(0,1,len(xs))[:,None];lo=L[v,a0]*(1-t)+L[v,a1]*t;hi=im[v,xs]-L[v,xs];T[v,xs]=np.maximum(lo+hi,im[v,xs]*.0+lo+np.clip(hi,-14,90));A[v,xs]=min(1,(v-y0)/18)
            A=cv2.GaussianBlur(A,(0,0),4)[...,None];im=im*(1-A)+T*A
    z=np.where(z<1.,400,z);cv2.imwrite(f'd/{i}.jpg',np.clip(im,0,255).astype(np.uint8),[1,96]);np.save(f'd/{i}.y.npy',np.minimum(z,400).astype(np.float16));open(f'd/{i}.p','w').close()
