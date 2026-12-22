import json,numpy as np,sys
from safe import load
from scipy.spatial import cKDTree as T
from scipy.spatial.transform import Rotation as R
def cloud(s,mv=1.0):
    B=f'D/{s}/';pts=[];col=[]
    for f in range(80):
        l=load(B+f'lidar/{f:02d}.pkl.gz');a=l[['x','y','z','i','d']].values.astype(np.float32);a=a[a[:,4]==0]
        c=load(B+f'annotations/cuboids/{f:02d}.pkl.gz');q=c[['position.x','position.y','position.z','dimensions.x','dimensions.y','dimensions.z','yaw']].values.astype(float)
        k=np.ones(len(a),bool)
        for x,y,z,w,h,d,yw in q[~c.label.isin(['Signs','Cones','Temporary Construction Barriers','Construction Signs','Pylons','Road Barriers','Rolling Containers']).values]:
            dx,dy=a[:,0]-x,a[:,1]-y;cs,sn=np.cos(yw),np.sin(yw);u=dx*cs+dy*sn;v=-dx*sn+dy*cs
            k&=~((abs(u)<w/2+.25)&(abs(v)<h/2+.25)&(abs(a[:,2]-z)<d/2+.25)&(a[:,2]>z-d/2+.12))
        pts.append(a[k,:4])
    p=np.concatenate(pts);_,i=np.unique(np.floor(p[:,:3]/.05).astype(np.int32),axis=0,return_index=True);return p[i]
if __name__=='__main__':
    n,d=sys.argv[1:]
    for s in(n,d):
        c=cloud(s);np.save(f'cl_{s}.npy',c);print(s,c.shape,flush=True)
    a,b=np.load(f'cl_{n}.npy')[:,:3].astype(float),np.load(f'cl_{d}.npy')[:,:3].astype(float)
    g=[json.load(open(f'D/{s}/meta/gps.json'))[0] for s in(n,d)];t=np.array([(g[0]['long']-g[1]['long'])*111320*np.cos(np.radians(g[0]['lat'])),(g[0]['lat']-g[1]['lat'])*110990,0]);print('gps',t.round(2))
    sel=lambda p,o:p[(abs(p[:,0]-o[0])<60)&(p[:,2]>.4)&(p[:,2]<20)]
    A=a[(a[:,2]>.4)&(abs(a[:,0])<60)&(a[:,1]>-10)&(a[:,1]<170)];rg=np.random.default_rng(0);A=A[rg.choice(len(A),min(len(A),60000),False)];kt=T(b[b[:,2]>.2])
    B=b[b[:,2]>.2];best=None
    for yaw0 in np.radians([-4,-2,0,2,4]):
        Q=R.from_euler('z',yaw0).as_matrix();t0=t.copy()
        for it,th in enumerate([5]*12+[2]*12+[.8]*12+[.3]*15):
            q=A@Q.T+t0;e,i=kt.query(q,distance_upper_bound=th);m=np.isfinite(e);P,W=q[m],B[i[m]];pc,wc=P.mean(0),W.mean(0);U,S,V=np.linalg.svd((P-pc).T@(W-wc));r=V.T@np.diag([1,1,np.linalg.det(V.T@U.T)])@U.T;Q=r@Q;t0=r@t0+wc-r@pc
        q=A@Q.T+t0;e,_=kt.query(q);f=(e<.15).mean();print('yaw0',round(np.degrees(yaw0)),'inlier<15cm',f.round(3),t0.round(2),np.degrees(R.from_matrix(Q).as_euler('xyz')).round(2),flush=True)
        if best is None or f>best[0]:best=(f,Q,t0)
    M=np.eye(4);M[:3,:3]=best[1];M[:3,3]=best[2];np.save(f'M_{n}_{d}.npy',M)
