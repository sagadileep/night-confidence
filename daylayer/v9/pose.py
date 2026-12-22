import numpy as np,cv2,torch,time
from scipy.spatial import cKDTree
from base import th8
from lightglue import LightGlue,SuperPoint
from lightglue.utils import rbd
torch.set_num_threads(2)
KR=np.array([[779.6667,0,649.583],[0,792.2111,229.94],[0,0,1]]);KT=np.array([[318.4824,0,305.],[0,363.6036,105.6748],[0,0,1]])
SP=SuperPoint(max_num_keypoints=1500,detection_threshold=.001).eval();LG=LightGlue(features='superpoint').eval()
def ft(im):
    with torch.no_grad():return SP.extract(torch.from_numpy(im)[None].float()/255,resize=None)
def mt(a,b):
    with torch.no_grad():m=rbd(LG({'image0':a,'image1':b}))['matches'].numpy()
    return a['keypoints'][0].numpy()[m[:,0]],b['keypoints'][0].numpy()[m[:,1]]
def dep(s,k,i):return np.load(f'{s}/{k}/{i:06d}.npz')['arr_0']
def cloud(d,K,mx=70):
    v,u=np.nonzero((d>1.5)&(d<mx));z=d[v,u];return np.c_[(u-K[0,2])/K[0,0]*z,(v-K[1,2])/K[1,1]*z,z]
def pnp(pa,pb,db,K,r=8,near=2.5):
    # pa pixels in A, pb pixels in B with sparse depth db: pose T_BA (A->B)
    v,u=np.nonzero(db>0);t=cKDTree(np.c_[u,v]);d,j=t.query(pb,k=4,distance_upper_bound=r);X=[];x=[]
    for i in range(len(pb)):
        o=np.isfinite(d[i])
        if o.sum()<2:continue
        z=db[v[j[i][o]],u[j[i][o]]]
        if np.ptp(z)>.08*z.min():continue
        z=np.median(z);X.append([(pb[i,0]-K[0,2])/K[0,0]*z,(pb[i,1]-K[1,2])/K[1,1]*z,z]);x.append(pa[i])
    if len(X)<8:return None,0,0
    X,x=np.array(X),np.array(x,np.float64);ok,R,t_,n=cv2.solvePnPRansac(X,x,K,None,reprojectionError=near,iterationsCount=5000,confidence=.9999,flags=cv2.SOLVEPNP_SQPNP)
    if not ok:return None,0,len(X)
    R,t_=cv2.solvePnPRefineLM(X[n[:,0]],x[n[:,0]],K,None,R,t_);T=np.eye(4);T[:3,:3]=cv2.Rodrigues(R)[0];T[:3,3]=t_[:,0];return np.linalg.inv(T),len(n),len(X)
def vox(P,s):
    k=np.floor(P/s).astype(np.int64);_,i=np.unique(k[:,0]*73856093^k[:,1]*19349663^k[:,2]*83492791,return_index=True);return P[i]
def normals(P,k=10):
    t=cKDTree(P);_,j=t.query(P,k=k,workers=2);Q=P[j]-P[j].mean(1,keepdims=True);w,v=np.linalg.eigh(np.einsum('nki,nkj->nij',Q,Q));return t,v[...,0],w[:,0]/(w.sum(1)+1e-9)
def icp(P,M,T,rs=(1.5,.8,.4,.25),it=12):
    tr,N,c=M;X=tr.data;ok=c<.08
    for r in rs:
        for _ in range(it):
            Q=P@T[:3,:3].T+T[:3,3];d,j=tr.query(Q,distance_upper_bound=r,workers=2);o=np.isfinite(d);o[o]&=ok[j[o]]
            q,n=Q[o],N[j[o]];e=((q-X[j[o]])*n).sum(1);w=1/(1+(e/.08)**2)
            A=np.c_[np.cross(q,n),n];H=(A*w[:,None]).T@A;b=-(A*w[:,None]).T@e;x=np.linalg.solve(H+1e-6*np.eye(6),b)
            D=np.eye(4);D[:3,:3]=cv2.Rodrigues(x[:3])[0];D[:3,3]=x[3:];T=D@T
            if np.abs(x).max()<1e-4:break
    return T,float(np.median(np.abs(e))),float(o.mean()),np.linalg.eigvalsh(H)[0]
