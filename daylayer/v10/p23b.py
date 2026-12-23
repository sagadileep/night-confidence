from pose import *
import os
DS='snu_afternoon';NS='snu_evening';z=np.load('dayT2.npz');T=dict(zip(z['i'].tolist(),z['T']));S=np.eye(4);S[:3,3]=(-.0554,-.0031,.0069)
def th(s,i):t=cv2.imread(f'{s}/Thermal/{i:06d}.png',-1);return ft(th8(t if t.ndim==2 else t[...,0]))
FD={i:th(DS,i) for i in range(9216,9372,8)}
M=np.vstack([vox(cloud(dep(DS,'Depth_RGB',i),KR,60),.25)@T[i][:3,:3].T+T[i][:3,3] for i in range(9205,9396,2)]);M=normals(vox(M,.15));print(len(M[1]),flush=True)
C=lambda n:vox(cloud(dep(NS,'Depth_T',n),KT)+S[:3,3],.25)
best=[]
for n in(11164,11200,11240):
    f=th(NS,n)
    for i in FD:
        p,q=mt(f,FD[i])
        if len(p)<12:continue
        R,k,m=pnp(p,q,dep(DS,'Depth_T',i),KT,r=5,near=2)
        if R is not None:best.append((k,n,i,T[i]@S@R@np.linalg.inv(S)))
best.sort(key=lambda b:-b[0]);ok=[]
for k,n,i,G in best[:10]:
    H,e,o,h=icp(C(n),M,G);ok.append((o,-e,n,H));print(k,n,i,G[:3,3].round(1),H[:3,3].round(2),round(e,3),round(o,2),flush=True)
o,e,n0,G=max(ok,key=lambda t:t[0]);N={n0:G};L=[]
for d,r in((1,range(n0+1,11312)),(-1,range(n0-1,11119,-1))):
    V=np.eye(4);V[2,3]=d*.75
    for n in r:N[n],e,o,h=icp(C(n),M,N[n-d]@V,(.8,.3) if abs(n-n0)<4 else (.6,.3));V=np.linalg.inv(N[n-d])@N[n];L.append((n,round(e,3),round(o,2),round(float(V[2,3])*d,2)))
L.sort();print(L[::8]);K=sorted(N);np.savez('nightT2.npz',i=np.array(K),T=np.array([N[k] for k in K]));print(N[K[0]][:3,3],N[K[-1]][:3,3]);p=np.array([N[k][:3,3] for k in K]);print('jerk',np.abs(np.diff(p,3,axis=0)).max(0).round(3))
