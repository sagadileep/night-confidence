import sys,os;sys.path[:0]=['/home/claude/st','/home/claude/sf']
import numpy as np,cv2,prep
W,H=1280,560;prep.W,prep.H=W,H
KR=np.array([779.6667,792.2111,649.583,229.94]);KT=np.array([318.4824,363.6036,305.,105.6748])
DS='/home/claude/st/snu_afternoon';NS='/home/claude/st/snu_evening'
A=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])      # camera axes -> world with z up
z=np.load('/home/claude/st/dayT2.npz');DT={int(i):A@T for i,T in zip(z['i'],z['T'])}
DT={i:T for i,T in DT.items() if 9218<=i<=9384}
z=np.load('/home/claude/st/nightT2.npz');NT={int(i):A@T for i,T in zip(z['i'],z['T'])}
TR=np.eye(4);TR[:3,3]=(-.0554,-.0031,.0069)                   # thermal camera -> colour camera
def rays(K,w=W,h=H):v,u=np.mgrid[0:h,0:w].astype(np.float32);return np.stack([(u-K[2])/K[0],(v-K[3])/K[1],np.ones_like(u)],-1)
prep.rays=rays
def pts(d,K,mx=70):
    v,u=np.nonzero((d>1.5)&(d<mx));q=d[v,u];return np.c_[(u-K[2])/K[0]*q,(v-K[3])/K[1]*q,q],u,v
def dep(s,k,i):return np.load(f'{s}/{k}/{i:06d}.npz')['arr_0']
def sparse(p,M,K,r=7):
    I=np.linalg.inv(M);q=p@I[:3,:3].T+I[:3,3];q=q[(q[:,2]>1.2)];u=np.rint(K[0]*q[:,0]/q[:,2]+K[2]).astype(int);v=np.rint(K[1]*q[:,1]/q[:,2]+K[3]).astype(int);k=(u>=0)&(u<W)&(v>=0)&(v<H);u,v,z=u[k],v[k],q[k,2];s=np.argsort(-z)
    S=np.full((H,W),1e4,np.float32);S[v[s],u[s]]=z[s];m=cv2.erode(S,np.ones((r,r),np.uint8));return np.where((S<1e3)&(S<m*1.05+.12),S,0)
def th8(t):
    t=t.astype(np.float32);lo,hi=np.percentile(t,[1,99.7]);t=np.clip((t-lo)/max(hi-lo,60),0,1);return cv2.createCLAHE(2,(8,4)).apply((t*255).astype(np.uint8))
TR[:3,:3]=cv2.Rodrigues(np.radians(np.array([-2.91,-2.60,-.22])))[0]   # tilt thermal against colour camera on this night (cal2.py); on the day drive it was -3.52,-2.59,.12 (cal.py)
