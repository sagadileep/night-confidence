"""heat pictures of 3D animals from every side, 160 px high. usage: python render.py out_folder"""
import json,sys,numpy as np,cv2,concurrent.futures as cf; from model import *
O=json.load(open('order.json')); P=json.load(open('pick.json')); PER=dict(deer=22,cow=16,horse=12,sheep=28,goat=22,boar=30,dog=10,cat=16,rabbit=16)
def crop(*A):
    m=A[0]; y,x=np.where(m); s=np.s_[y.min():y.max()+1,x.min():x.max()+1]; return [a[s] for a in A]
def heat(m,o,g):
    """m: outline 0-1. Warm where the body is thin (legs, ears, muzzle) and below, cool where fur looks up to the cold sky, with patches of fur"""
    d=cv2.distanceTransform(m.astype(np.uint8),cv2.DIST_L2,5); d=np.clip(d/max(np.percentile(d[m>0],97),1),0,1); h,w=m.shape
    n=sum(cv2.resize(g.normal(0,1,(k,max(int(k*w/h),2))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*a for k,a in((5,.6),(14,.4),(45,.3)))
    up,gr=o[...,1],1-np.clip(abs(o[...,2]),0,1); t=g.uniform(0,.8)*(1-d)-g.uniform(0,.55)*np.clip(up,0,1)+g.uniform(0,.35)*np.clip(-up,0,1)-g.uniform(0,.45)*gr**2+g.uniform(.02,.22)*n
    if g.random()<.6:                                  # the head end or the rump is warmer
        x=np.linspace(-1,1,w)[None]*g.choice([-1,1]); t=t+g.uniform(0,.35)*np.clip(x-.45,0,1)*2
    v=t[m>0]; a,b=np.percentile(v,[2,98]); return (np.clip((t-a)/max(b-a,1e-3),0,1)*255).astype(np.uint8)
def one(a):
    kind,i=a; u=O[i]; g=np.random.default_rng(i*7+1); R=[]
    try: V,N=load(f'glb/{u}.glb')
    except BaseException as e: return kind,i,repr(e)[:60]
    n=PER[kind]
    for j in range(n):
        r=view(V,N,360*(j+g.random())/n,g.uniform(-4,14),g.normal(0,3),px=300 if kind in('deer','goat') else 230,most=900)
        if r is None: continue
        o,z=r; m=(z>-1e29).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); k=kind; l=cv2.connectedComponentsWithStats(m)
        if l[0]<2: continue
        m=(l[1]==1+l[2][1:,4].argmax()).astype(np.uint8)
        if kind=='deer' and g.random()<.65:              # does, and stags in winter: no antlers
            q=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17))); ys=np.where(q.any(1))[0]
            if len(ys)<20: continue
            c=ys.min()+int(.45*(m.shape[0]-ys.min())); q=cv2.dilate(q,np.ones((9,9),np.uint8)); m[:c]&=q[:c]; l=cv2.connectedComponentsWithStats(m); m=(l[1]==1+l[2][1:,4].argmax()).astype(np.uint8)
        elif kind=='deer': k='deer_a'
        m,o=crop(m,o); h,w=m.shape
        if h<60 or not .3<w/h<3.2 or m.mean()<.12: continue
        G=heat(m,o,g); s=160/h; W=max(int(w*s),8); M=cv2.resize(m*255,(W,160),interpolation=cv2.INTER_AREA); G=cv2.inpaint(G,(m==0).astype(np.uint8),3,cv2.INPAINT_TELEA) if h*w<40000 else np.where(m>0,G,cv2.dilate(G,np.ones((7,7),np.uint8))); G=cv2.resize(G,(W,160),interpolation=cv2.INTER_AREA); R.append((cv2.imencode('.png',(M//17*17),[16,9])[1],cv2.imencode('.jpg',G,[1,80])[1],'3d_'+k,i))
    return kind,i,R
if __name__=='__main__':
    J=[(k,i) for k,L in P.items() for i in L]; print(len(J),'animals')
    with cf.ProcessPoolExecutor(2,max_tasks_per_child=40) as x: A=list(x.map(one,J,chunksize=3))
    bad=[a for a in A if isinstance(a[2],str)]; print('bad',bad); R=[r for a in A if not isinstance(a[2],str) for r in a[2]]; B=np.concatenate([np.r_[r[0].ravel(),r[1].ravel()] for r in R]); np.savez(sys.argv[1]+'/shapes3d.npz',b=B,n=np.array([[r[0].size,r[1].size] for r in R]),K=np.array([r[2] for r in R]),who=np.array([r[3] for r in R])); import collections; print(len(R),collections.Counter(r[2] for r in R),B.size/1e6,'MB')
    T=[]; g=np.random.default_rng(4)
    for r in [R[i] for i in g.choice(len(R),70,replace=False)]:
        M=cv2.imdecode(r[0],0)/255.; G=cv2.imdecode(r[1],0); c=np.full((166,260),60,np.float32); w=min(M.shape[1],256); c[3:163,2:2+w]=60+M[:,:w]*(40+120*G[:,:w]/255.); T.append(c)
    cv2.imwrite('r3d.jpg',np.vstack([np.hstack(T[i:i+10]) for i in range(0,70,10)]).astype(np.uint8),[1,85])
