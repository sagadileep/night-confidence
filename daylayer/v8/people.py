"""Tonight's people and vehicles, found by a detector in the FRONT camera only. Distance from the laser scanner points inside each outline."""
import sys,json,pickle,numpy as np,cv2
from prep import cam,Kc
from safe import load
s='063';lut=(255*(np.arange(256)/255.)**.55).astype(np.uint8)
def lift(im):
    f=im.astype(np.float32);g=cv2.GaussianBlur(cv2.resize(f,(480,270),interpolation=cv2.INTER_AREA),(0,0),10);G=cv2.GaussianBlur(cv2.resize(f,(120,68),interpolation=cv2.INTER_AREA),(0,0),16);g=cv2.resize(g,(1920,1080));G=cv2.resize(G,(1920,1080));f=f*(G.mean(2,keepdims=True)+4)/(G+4);k=np.clip(78/(g.mean(2,keepdims=True)+6),1,4.);return np.clip(f*k,0,255).astype(np.uint8)
if __name__=='__main__':
    from ultralytics import YOLO;from ultralytics.utils.ops import scale_masks;import torch;torch.set_num_threads(2)
    seg=YOLO('../dayl/yolo11l-seg.pt');C=sys.argv[1:] or ['front_camera'];
    for c in C:
        K=Kc(s,c);import os;out=pickle.load(open(f'n_{c}.pkl','rb')) if os.path.exists(f'n_{c}.pkl') else []
        for f in range(len(out),80):
            im=cv2.imread(f'D/{s}/camera/{c}/{f:02d}.jpg');den=cv2.bilateralFilter(im,7,22,5);r=seg.predict(cv2.LUT(den,lut),imgsz=1920,conf=.12,classes=[0,1,2,3,5,7],verbose=False)[0];o=[]
            M=cam(s,c,f);l=load(f'D/{s}/lidar/{f:02d}.pkl.gz')[['x','y','z']].values;q=(l-M[:3,3])@M[:3,:3];k=q[:,2]>1;l,q=l[k],q[k];u=K[0]*q[:,0]/q[:,2]+K[2];v=K[1]*q[:,1]/q[:,2]+K[3];k=(u>=0)&(u<1920)&(v>=0)&(v<1080);l,q,u,v=l[k],q[k],u[k].astype(int),v[k].astype(int)
            if r.masks is not None:
                ms=scale_masks(r.masks.data[None].float(),(1080,1920))[0].cpu().numpy()>.5
                for m,k_,cf,b in zip(ms,r.boxes.cls.tolist(),r.boxes.conf.tolist(),r.boxes.xyxy.tolist()):
                    x0,y0,x1,y1=[int(z) for z in(max(0,b[0]-6),max(0,b[1]-6),min(1920,b[2]+6),min(1080,b[3]+6))];e=cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8)) if b[2]-b[0]>25 else m;i=e[v,u]>0;p=None
                    if i.sum()>=3:
                        d=q[i,2];h=np.percentile(d,30);j=abs(d-h)<max(.8,.04*h) if k_<2 else abs(d-h)<3;w=l[i][j];p=np.r_[np.median(w,0),h,j.sum()]
                    o.append(dict(c=int(k_),cf=cf,b=b,x=(x0,y0),m=m[y0:y1,x0:x1],p=p))
            out.append(o);
            if f%8==7:pickle.dump(out,open(f'n_{c}.pkl','wb'))
            print(c,f,sum(a['c']==0 for a in o),len(o),flush=True)
        pickle.dump(out,open(f'n_{c}.pkl','wb'))
