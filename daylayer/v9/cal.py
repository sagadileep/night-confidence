from base import *;sys.path.insert(0,'/home/claude/st');import pose
from pose import ft,mt
P=[];Q=[]
for i in range(8482,8618,5):
    a=cv2.imread(f'{DS}/RGB/{i:06d}.png',0);t=cv2.imread(f'{DS}/Thermal/{i:06d}.png',-1);t=(t if t.ndim==2 else t[...,0]).astype(np.float32);t=cv2.GaussianBlur(t,(0,0),.7);t=cv2.resize(th8(t),(1280,516),interpolation=2);n=0
    for v in(t,255-t):
        for w in(cv2.createCLAHE(3,(8,4)).apply(a),):
            p,q=mt(ft(v),ft(w));k=np.hypot(*(p*[1,560/516]-q).T)<170;P.append(p[k]/2);Q.append(q[k]);n+=k.sum()
P,Q=np.vstack(P),np.vstack(Q);print(len(P))
A_=np.c_[(P-KT[2:])/KT[:2],np.ones(len(P))];B_=(Q-KR[2:])/KR[:2]
Hm,m=cv2.findHomography(P.astype(np.float32),Q.astype(np.float32),cv2.USAC_MAGSAC,4,maxIters=20000,confidence=.9999);m=m[:,0]>0;print('homography inliers',m.sum());print(np.round(Hm,4))
from scipy.optimize import least_squares
def f(x,full=False):
    R=cv2.Rodrigues(x[:3])[0];v=np.c_[A_[m][:,0]*x[3],A_[m][:,1]*x[4],np.ones(m.sum())]@R.T;return ((v[:,:2]/v[:,2:]-B_[m])*KR[:2]).ravel()
r=least_squares(f,[0,0,0,1,1],loss='soft_l1',f_scale=2);print('rot deg',np.degrees(r.x[:3]).round(2),'scale',r.x[3:].round(3),'rms px',np.sqrt(np.median(r.fun**2)));np.save('cal.npy',r.x);print('before',np.median(np.abs(f([0,0,0,1,1]))))
