import numpy as np,trimesh,ctypes,os,cv2; H_=os.path.dirname(os.path.abspath(__file__)); R=ctypes.CDLL(H_+'/ras.so').ras; f=np.ctypeslib.ndpointer(np.float32,flags='C'); R.argtypes=[f,f,f,ctypes.c_int,ctypes.c_int,ctypes.c_int,f,f]
def load(p,most=150000):
    """-> corners n x 3 x 3 (x, y up, z), normals; feet at 0, one unit high"""
    s=trimesh.load(p,force='scene',process=False,skip_materials=True); V=[];N=[]
    for n in s.graph.nodes_geometry:
        T,g=s.graph[n]; g=s.geometry[g]
        if not hasattr(g,'faces') or len(g.faces)==0: continue
        v=trimesh.transform_points(g.vertices,T); t=v[g.faces]; c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]); vn=np.zeros_like(v); [np.add.at(vn,g.faces[:,i],c) for i in range(3)]; vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12; V.append(t); N.append(vn[g.faces])
    V,N=np.concatenate(V).astype(np.float32),np.concatenate(N).astype(np.float32); assert len(V)<3e6
    lo,hi=V.reshape(-1,3).min(0),V.reshape(-1,3).max(0); V-=np.float32([(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2]); V/=max(hi[1]-lo[1],1e-9); return V,N
def view(V,N,yaw,el=0.,roll=0.,px=160,most=520):
    """seen from the side by a camera el degrees above. -> normal x,y,z and height above the feet, depth; None if nothing"""
    a,b,c=np.radians([yaw,el,roll]); Y=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); X=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]); Z=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]]); M=(Z@X@Y).astype(np.float32); t=V@M.T; n=N@M.T; p=t.reshape(-1,3); lo,hi=p.min(0),p.max(0); k=px/max(hi[1]-lo[1],1e-6); W=int((hi[0]-lo[0])*k)+3
    if W>most or W<12: return None
    t=t.copy(); t[...,0]=(t[...,0]-lo[0])*k+1; t[...,1]=(hi[1]-t[...,1])*k+1; t[...,2]*=k; H=px+3; z=np.empty((H,W),np.float32); o=np.empty((H,W,4),np.float32); R(np.ascontiguousarray(t,np.float32),np.ascontiguousarray(n,np.float32),np.ascontiguousarray(V[...,1],np.float32),len(t),W,H,z,o); return o,z
