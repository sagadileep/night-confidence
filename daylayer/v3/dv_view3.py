import sys,os,pickle,subprocess
import dv_chase as Q
from dv_chase import *
import dv_render as R, car3d
@lru_cache(8)
def day2(j): a=np.load(f'prep2/d{j}.npz');return up(a['im']),a['z']
Q.day=day2
CT=pickle.load(open('prep/cars.pkl','rb'));HC=CT['h'];INST=pickle.load(open('prep/inst.pkl','rb'))
ts=[int(r['timestamp'])/1e6 for r in rows]
def place(p,f):
    T=np.eye(4);z=f/np.linalg.norm(f);y=pose(180)[:3,1];y=y-(y@z)*z;y/=np.linalg.norm(y);x=np.cross(y,z);T[:3,:3]=np.stack([x,y,z],1);T[:3,3]=p;return T
CARS=[]
for c in CT['cars']:
    col=np.clip(c['col']*1.45+14,30,225);col=col.mean()+(col-col.mean())*1.05
    y=pose(c['i1'])[:3,1]
    CARS.append((c,car3d.car(np.clip(col,22,232),Hh=float(np.clip(c['h'],1.38,1.62))),place(c['p'],c['f'])))
def boxes(i): return [(b,cf) for c,cf,b,_ in INST[i][0] if c in(2,5,7)]
def proj(M,i):
    v=np.array([[x,-y,z,1] for x in(-.89,.89) for y in(0,1.45) for z in(-2.1,2.1)])@M.T;v=v@np.linalg.inv(pose(i)).T
    if v[:,2].min()<.6:return None
    u=v[:,0]/v[:,2]*K[0,0]+K[0,2];w=v[:,1]/v[:,2]*K[1,1]+K[1,2];return u.min(),w.min(),u.max(),w.max(),v[:,2].mean()
def hit(p,b):
    ix=min(p[2],b[2])-max(p[0],b[0]);iy=min(p[3],b[3])-max(p[1],b[1]);return ix>0 and iy>0 and ix*iy>.3*min((p[2]-p[0])*(p[3]-p[1]),(b[2]-b[0])*(b[3]-b[1]))
for c,_,M in CARS:   # shown from the first frame in which the detector really saw it, however far away
    for i in range(max(140,c['i0']-14),c['i0']+1):
        p=proj(M,i)
        if p and p[4]<60 and any(hit(p,b) for b,cf in boxes(i)): c['first']=min(c['first'],ts[i]);break
EGO=car3d.car((92,60,28),L=4.4,Wd=1.84,Hh=1.5,lamps=.6)
@lru_cache(8)
def pmask(i):
    a=np.load(f'prep/n{i}.npz');m=a['ppl'].copy();car=np.zeros((H,W),bool);per=car.copy()
    for c,cf,b,q in INST[i][0]:
        q=np.unpackbits(q)[:H*W].reshape(H,W)>0
        if c in(2,5,7) and cf>.35:car|=q
        if c in(0,1,3) and cf>.25:per|=q
    per|=np.load('prep/raw_masks.npz')[f'p{i}']>0;whole=m.copy()
    m[car&~cv2.dilate(per.astype(np.uint8),np.ones((5,5))).astype(bool)]=0;m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    n,l,st,_=cv2.connectedComponentsWithStats(whole)
    for q in range(1,n):                      # a car may trim a person's outline, never erase the person
        z=l==q
        if (m[z]>0).mean()<.7 and st[q,4]<9000 and st[q,3]>.8*st[q,2]:m[z]=255
    return cv2.GaussianBlur(up(m,cv2.INTER_CUBIC),(0,0),1.6)
K2=K.copy();K2[:2]*=S2;amber=np.array([20,165,255],np.float32)
def people(a,s,T,inv):
    LP=np.zeros((H*S2,W*S2,3),np.float32);P=np.zeros((H*S2,W*S2),np.float32);Z=P.copy();wp=np.clip((s-.35)/.3,0,1)
    for i,qp in((a,1-wp),(a+1,wp)):
        if qp<.01:continue
        im,z,lift=night(i)[:3];m=move(i,i==a,s if i==a else 1-s) if 0<s<1 else (up(U,1)*S2+.5,up(V,1)*S2+.5)
        p=rm(pmask(i),m,0)/255.*qp;LP+=rm(lift,m)*p[...,None];Z+=cv2.remap(up(z,1),m[0],m[1],1,borderMode=1)*p;P+=p
    obj=LP/np.maximum(P,.05)[...,None];Z/=np.maximum(P,.05);n,l,st,_=cv2.connectedComponentsWithStats((P>.3).astype(np.uint8));M=inv@T;o=[]
    for q in range(1,n):
        if st[q,4]<220:continue
        z=float(np.median(Z[l==q]));yb=(st[q,1]+st[q,3])/S2
        if yb>K[1,2]+12:zg=HC*K[1,1]/(yb-K[1,2]);z=zg if .75<zg/z<1.3 else z   # feet stand on the road
        G=K2@np.c_[M[:3,:2],(M[:3,2]*z+M[:3,3])/z]@np.linalg.inv(K2);mk=(cv2.dilate((l==q).astype(np.uint8),np.ones((5,5)))*P).astype(np.float32)
        zc=(M@np.array([0,0,z,1]))[2];o.append((zc,cv2.warpPerspective(obj,G,(W*S2,H*S2)),cv2.warpPerspective(mk,G,(W*S2,H*S2))))
    return sorted(o,key=lambda x:-x[0])
def view(a,s,back,up_,pitch,ego=1.,sketch=1.):
    T=Tego(a,s);inv=np.linalg.inv(virt(T,back,up_,pitch));D=chase(a,s,back,up_,pitch,day_only=True).astype(np.float32);t=ts[a]*(1-s)+ts[a+1]*s
    it=[]
    for c,m,M in CARS:
        age=t-c['first']
        if age<0:continue                      # only cars the camera has already seen
        d=(inv@M)[:3,3]
        if -3<d[2]<60:it.append((m,M,min(1,age/.35)))
    if ego>0:E=T.copy();E[:3,3]=T[:3,3]+T[:3,1]*HC-T[:3,2]*.35
    im,al,z,sh=car3d.draw([(m,M) for m,M,_ in it]+([(EGO,E)] if ego>0 else []),inv,K2,W*S2,H*S2)
    out=D*(1-.55*cv2.GaussianBlur(sh,(0,0),7)*1.)[...,None];out=out*(1-al[...,None])+im*al[...,None]
    for zc,o,p in people(a,s,T,inv):   # drawn last: people are never hidden behind a sketched car
        a_=k_(p);out=out*(1-a_)+o*a_;pm=a_[...,0].astype(np.float32);big=cv2.dilate(pm,np.ones((9,9)));ring=cv2.GaussianBlur(np.clip(big-pm,0,1),(0,0),1.1)
        glow=np.clip(cv2.GaussianBlur(big,(0,0),14)-pm,0,1)*.5;k=np.clip(np.maximum(ring*1.1,glow),0,1)[...,None];out=out*(1-k)+amber*k
    return np.clip(out,0,255).astype(np.uint8)
if __name__=='__main__':
    r=[view(a,s,10.3,2.7,13) for a,s in((163,.4),(180,.5),(191,.3),(205,.3),(222,.6),(194,.5))]
    cv2.imwrite('look/v3.jpg',cv2.resize(np.vstack([np.hstack(r[i:i+2]) for i in range(0,6,2)]),None,fx=.6,fy=.6,interpolation=3))
