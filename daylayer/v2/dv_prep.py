"""Day view v2, step 1: clean every keyframe. Day: remove the parked/moving road users of that morning (they are not there tonight)
and compute a hole-free depth. Night: cut out tonight's cars and people."""
import sys, os
from daylayer import *
import onnxruntime as ort
from ultralytics import YOLO
S,E=int(sys.argv[1]),int(sys.argv[2]); os.makedirs('prep',exist_ok=True)
so=ort.SessionOptions(); so.intra_op_num_threads=2
dav=ort.InferenceSession('models/dav2s.onnx',so); lama=ort.InferenceSession('models/lama.onnx',so)
seg=YOLO('yolov8s-seg.pt'); H,W=384,640
def mono(im):
    x=cv2.cvtColor(cv2.resize(im,(700,420),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)/255.
    x=((x-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype(np.float32)
    return cv2.resize(dav.run(None,{'pixel_values':x})[0][0],(W,H),interpolation=cv2.INTER_LINEAR)
def metric(im,st,bad):
    """mono inverse depth -> metres, fitted robustly to the stereo depth"""
    d=mono(im); ok=(st>2)&(st<45)&(bad==0); a,b=d[ok],1/st[ok]; w=np.ones(len(a))
    for _ in range(12):
        A=np.c_[a,np.ones(len(a))]*w[:,None]; c=np.linalg.lstsq(A,b*w,rcond=None)[0]
        r=np.abs(a*c[0]+c[1]-b); w=1/np.sqrt(1+(r/(1.5*np.median(r)+1e-6))**2)
    inv=d*c[0]+c[1]; err=np.median(np.abs(1/np.clip(inv[ok],1/300,1)-st[ok])/st[ok])
    return (1/np.clip(inv,1/300,1/0.8)).astype(np.float32),d,err
def objs(im,conf):
    r=seg.predict(im,imgsz=960,conf=conf,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0]
    car=np.zeros((H,W),np.uint8); ppl=car.copy()
    if r.masks is not None:
        for m,c in zip(r.masks.data.cpu().numpy(),r.boxes.cls):
            t=ppl if int(c) in(0,1,3) else car; t[m>.5]=255
    return car,ppl
def fill(im,m):
    x=cv2.resize(im,(512,512),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255
    mm=(cv2.resize(m,(512,512))>40).astype(np.float32)[None,None]
    o=lama.run(None,{'image':x,'mask':mm})[0][0].transpose(1,2,0)[:,:,::-1]
    if o.max()<=1.5:o=o*255
    o=cv2.resize(np.clip(o,0,255).astype(np.uint8),(W,H),interpolation=cv2.INTER_CUBIC)
    a=cv2.GaussianBlur((m>0).astype(np.float32),(0,0),1.5)[:,:,None]
    return (im*(1-a)+o*a).astype(np.uint8)
N,D=load(NIGHT),load(DAY); Dn=np.array([[d['n'],d['e']] for d in D]); near={}
for i in range(S,E+1):
    near[i]=np.argsort(np.hypot(Dn[:,0]-N[i]['n'],Dn[:,1]-N[i]['e']))[:3]
errs=[]; F={}
for j in sorted({int(j) for v in near.values() for j in v}):
    im,st=img(DAY,D[j]['ts']),depth(DAY,D[j]['ts']); F[j]=(feats(im),im,st)
    if os.path.exists(f'prep/d{j}.npz'): continue
    car,ppl=objs(im,.15); m=np.maximum(car,ppl)
    m=cv2.dilate(m,np.ones((13,13),np.uint8)); m=cv2.dilate(m,np.ones((13,1),np.uint8),anchor=(0,0))  # + shadow under it
    cl=fill(im,m) if m.any() else im
    z,rel,e=metric(cl,st,m); errs.append(e)
    np.savez(f'prep/d{j}.npz',im=cl,z=z,rel=rel)
print('day frames',len(F),'median depth error vs stereo %.1f%%'%(100*np.median(errs or [0])),flush=True)
est={}; from scipy.spatial.transform import Rotation as Rot
inl=[]
for i in range(S,E+1):
    im,st=img(NIGHT,N[i]['ts']),depth(NIGHT,N[i]['ts']); car,ppl=objs(im,.3)
    z,rel,e=metric(im,st,np.zeros((H,W),np.uint8)); np.savez(f'prep/n{i}.npz',im=im,z=z,car=car,ppl=ppl)
    M=np.eye(4); M[:3,:3]=Rot.from_quat(N[i]['q']).as_matrix(); M[:3,3]=N[i]['p']; fn=feats(im)
    for j in near[i]:
        fd,di,ds=F[int(j)]; r=pose_day_to_night(di,ds,im,fd,fn)
        if r is None: continue
        T=np.eye(4); T[:3,:3],T[:3,3]=r[0],r[1]; est.setdefault(i,[]).append((int(j),r[2],T)); inl.append(r[2])
print('matches per pair median',np.median(inl),'min',min(inl),'nights with no match',[i for i in range(S,E+1) if i not in est])
import pickle; pickle.dump(est,open('prep/est.pkl','wb'))
