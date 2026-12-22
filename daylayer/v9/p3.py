from pose import *
DS='snu_afternoon';NS='snu_evening';z=np.load('dayT.npz');T=dict(zip(z['i'].tolist(),z['T']))
M=np.vstack([vox(cloud(dep(DS,'Depth_RGB',i),KR,60),.25)@T[i][:3,:3].T+T[i][:3,3] for i in range(8480,8620,2)]);M=normals(vox(M,.15))
b=np.load('best.npy');N={};G=b[b[:,0]==10300][0][1:].reshape(4,4)
C=lambda n:vox(cloud(dep(NS,'Depth_RGB',n),KR),.25)
N[10300]=icp(C(10300),M,G)[0];V=np.eye(4);V[2,3]=.75;L=[]
for n in range(10301,10400):
    N[n],e,o,h=icp(C(n),M,N[n-1]@V,(.6,.3));V=np.linalg.inv(N[n-1])@N[n];L.append((n,round(e,3),round(o,2),round(float(V[2,3]),2)))
V=np.eye(4);V[2,3]=-.75
for n in range(10299,10274,-1):
    N[n],e,o,h=icp(C(n),M,N[n+1]@V,(.6,.3));V=np.linalg.inv(N[n+1])@N[n];L.append((n,round(e,3),round(o,2),round(float(V[2,3]),2)))
L.sort();print(L[::6]);K=sorted(N);np.savez('nightT.npz',i=np.array(K),T=np.array([N[k] for k in K]))
print(N[K[0]][:3,3],N[K[-1]][:3,3]);p=np.array([N[k][:3,3] for k in K]);print('jerk',np.abs(np.diff(p,3,axis=0)).max(0).round(3))
