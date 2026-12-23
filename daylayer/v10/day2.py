from base import *;import ctypes,time,onnxruntime as ort
L=ctypes.CDLL('./warp.so');fp=lambda a:a.ctypes.data_as(ctypes.c_void_p);RY=rays(KR)
def warp(P,z,K=KR,w=W,h=H,thr=1.12):
    Z=np.full((h,w),1e9,np.float32);U=np.zeros_like(Z);V=np.zeros_like(Z);P=np.ascontiguousarray(P,np.float32);z=np.ascontiguousarray(z,np.float32);c=ctypes.c_float;L.flat(W,H,fp(P),fp(z),c(thr),w,h,c(K[0]),c(K[1]),c(K[2]),c(K[3]),fp(Z),fp(U),fp(V));return Z,U,V
rgb=lambda i:cv2.imread(f'{DS}/RGB/{i:06d}.png')
if __name__=='__main__':
    t0=time.time();J=sorted(DT);C=[]
    for i in J:
        m=np.load(f'd/{i}.npz')['m'];d=dep(DS,'Depth_RGB',i);p,u,v=pts(d,KR);k=cv2.dilate(m,np.ones((9,9),np.uint8))[v,u]==0;p=p[k];M=DT[i];C.append(p@M[:3,:3].T+M[:3,3])
    P=np.vstack(C);k=np.floor(P/.06).astype(np.int64);_,ix=np.unique(k[:,0]*73856093^k[:,1]*19349663^k[:,2]*83492791,return_index=True);P=P[ix];np.save('cl.npy',P.astype(np.float32));print(len(P),round(time.time()-t0),flush=True)
    G=prep.ground(P);np.savez('ground.npz',g=G[0],o=G[1]);E=[]
    for i in J:
        if os.path.exists(f'd/{i}.z.npy'):continue
        q=np.load(f'd/{i}.npz');M=DT[i];S=sparse(P[np.abs(P[:,1]-M[1,3]-30)<45],M,KR);g=prep.gdepth(G,M,RY);z,e=prep.dense(q['d'],S,g,q['m']);np.save(f'd/{i}.z.npy',z.astype(np.float16));np.savez(f'd/{i}.npz',m=q['m'],d=q['d'][:1]);E.append(e)
        if i%20==0:print(i,round(e,3),round(time.time()-t0),flush=True)
    print('depth error',np.median(E))
