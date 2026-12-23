from pose import *
DS='snu_afternoon';NS='snu_evening';a,b=9205,9396;T={a:np.eye(4)};V=None;t0=time.time()
F={}
def f(s,i):
    im=cv2.imread(f'{s}/RGB/{i:06d}.png',0);return ft(cv2.resize(im,(1280,560)))
C={i:vox(cloud(dep(DS,'Depth_RGB',i),KR),.25) for i in range(a,b)}
fa=f(DS,a);lg=[]
for i in range(a+1,b):
    fb=f(DS,i);p,q=mt(fb,fa);R,n,m=pnp(p,q,dep(DS,'Depth_RGB',i-1),KR)
    I=T[i-1]@(R if R is not None and n>25 else V)
    M=np.vstack([C[k]@T[k][:3,:3].T+T[k][:3,3] for k in range(max(a,i-12),i,2 if i-a>4 else 1)]);G,e,o,h=icp(C[i],normals(vox(M,.2)),I,(.6,.3))
    T[i]=G;V=np.linalg.inv(T[i-1])@T[i];lg.append((i,n,round(e,3),round(o,2),round(np.linalg.norm(V[:3,3]),2),round(np.linalg.norm(np.linalg.inv(I)@G,ord='fro')*0+np.linalg.norm((np.linalg.inv(I)@G)[:3,3]),2)));fa=fb
    if i%10==0:print(lg[-1],round(time.time()-t0),flush=True)
np.savez('dayT2.npz',i=np.array(sorted(T)),T=np.array([T[k] for k in sorted(T)]));print(T[b-1][:3,3])
