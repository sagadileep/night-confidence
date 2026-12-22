"""the empty daytime street for every moment of the night film (30 per second)"""
import sys,json;from pick import *;from scipy.spatial.transform import Slerp
T=np.array(json.load(open('D/063/camera/front_camera/timestamps.json')));T=T-T[0];A=np.stack([cam('063','front_camera',f) for f in range(80)]);SL=Slerp(T,R.from_matrix(A[:,:3,:3]))
F0=11;N=int((T[79]-T[F0])*30)+1;TT=T[F0]+np.arange(N)/30
def eye(t):
    M_=np.eye(4);t=np.clip(t,T[0],T[-1]);M_[:3,:3]=SL(t).as_matrix();M_[:3,3]=[np.interp(t,T,A[:,k,3]) for k in range(3)];return M_
if __name__=='__main__':
    os.makedirs('stf',exist_ok=True);gains('012',[(c,f) for c in CAM for f in range(3,79,6)]);import json as j
    # gains for all pictures: nearest computed one
    for c in CAM:
        k=[f for f in range(3,79,6)]
        for f in HV[c]:GAIN[('012',c,f)]=np.stack([np.interp(f,k,[GAIN[('012',c,g)][q] for g in k]) for q in range(3)]).astype(np.float32) if ('012',c,f) not in GAIN else GAIN[('012',c,f)]
    for n in range(int(sys.argv[1]),N,int(sys.argv[2])):
        o=f'stf/{n:03d}.jpg'
        if os.path.exists(o):continue
        E=M@eye(TT[n]);im,has,z=day2('012',E,pick(E));cv2.imwrite(o,fill(im,has,z).clip(0,255).astype(np.uint8),[1,96]);np.save(f'stf/{n:03d}.npy',cv2.resize(np.minimum(z,400),(480,180),interpolation=0).astype(np.float16))
