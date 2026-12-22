from pose import *
DS='snu_afternoon';NS='snu_evening';z=np.load('dayT.npz');T=dict(zip(z['i'].tolist(),z['T']));t0=time.time()
S=np.eye(4);S[:3,3]=(-.0554,-.0031,.0069)
def th(s,i):
    t=cv2.imread(f'{s}/Thermal/{i:06d}.png',-1);return ft(th8(t if t.ndim==2 else t[...,0]))
FD={i:th(DS,i) for i in range(8480,8620,4)}
M=np.vstack([vox(cloud(dep(DS,'Depth_RGB',i),KR,60),.25)@T[i][:3,:3].T+T[i][:3,3] for i in range(8480,8620,2)]);M=normals(vox(M,.15));print(len(M[1]),flush=True)
N={}
# anchor
best=[]
for n in(10300,10340,10370):
    f=th(NS,n)
    for i in FD:
        p,q=mt(f,FD[i]);
        if len(p)<15:continue
        R,k,m=pnp(p,q,dep(DS,'Depth_T',i),KT,r=5,near=2)
        if R is not None:best.append((k,n,i,T[i]@S@R@np.linalg.inv(S)))
best.sort(key=lambda b:-b[0])
for k,n,i,G in best[:8]:
    H,e,o,h=icp(vox(cloud(dep(NS,'Depth_RGB',n),KR),.25),M,G);print(k,n,i,G[:3,3].round(2),H[:3,3].round(2),round(e,3),round(o,2),flush=True)
np.save('best.npy',np.array([(b[1],*b[3].ravel()) for b in best[:8]]))
print(round(time.time()-t0))
