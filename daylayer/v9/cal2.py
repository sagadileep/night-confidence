from base import *;sys.path.insert(0,'/home/claude/st');from pose import ft,mt
from scipy.optimize import least_squares
def th_(s,n):t=cv2.imread(f'{s}/Thermal/{n:06d}.png',-1);t=(t if t.ndim==2 else t[...,0]).astype(np.float32);return ft(cv2.resize(th8(cv2.GaussianBlur(t,(0,0),.7)),(1280,516),interpolation=2))
X=[];x=[]
for n in range(10296,10386,8):
    i=min(range(8486,8612),key=lambda k:abs(DT[k][1,3]-NT[n][1,3]));p,q=mt(th_(NS,n),th_(DS,i));p,q=p/2,q/2
    z=np.load(f'd/{i}.y.npy').astype(np.float32);r=np.c_[(q-KT[2:])/KT[:2],np.ones(len(q))]@TR[:3,:3].T;u=r[:,0]/r[:,2]*KR[0]+KR[2];v=r[:,1]/r[:,2]*KR[1]+KR[3];k=(u>0)&(u<W-1)&(v>0)&(v<H-1);d=cv2.remap(z,u[k].astype(np.float32)[None],v[k].astype(np.float32)[None],0)[0];r=r[k]/r[k][:,2:]*d[:,None];o=(d<120);P=r[o]@DT[i][:3,:3].T+DT[i][:3,3];P=(P-NT[n][:3,3])@NT[n][:3,:3];X.append(P);x.append(p[k][o]);print(n,i,len(p),o.sum())
X,x=np.vstack(X),np.vstack(x)
def f(a):R=cv2.Rodrigues(np.asarray(a,float))[0];q=(X-TR[:3,3])@R;return ((q[:,:2]/q[:,2:])*KT[:2]+KT[2:]-x).ravel()
a0=np.radians([-3.52,-2.59,.12]);r=least_squares(f,a0,loss='cauchy',f_scale=1.);e=np.hypot(*f(r.x).reshape(-1,2).T);print('night rot',np.degrees(r.x).round(2),'inliers<2.5px',(e<2.5).sum(),'of',len(e),'med',np.median(e[e<4]));e=np.hypot(*f(a0).reshape(-1,2).T);print('with day tilt',(e<2.5).sum())
