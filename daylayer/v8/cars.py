import sys;sys.argv=['x'];from comp import *;from ultralytics import YOLO;from ultralytics.utils.ops import scale_masks;import torch;torch.set_num_threads(2)
m=YOLO('../dayl/yolo11l-seg.pt')
for c in('front_left_camera','front_right_camera'):
    o=[]
    for f in range(80):
        im=cv2.imread(f'D/063/camera/{c}/{f:02d}.jpg');r=m.predict(im,imgsz=480,conf=.4,classes=[2,5,7],retina_masks=True,verbose=False)[0];l=[]
        if r.masks is not None:
            for k,b,cf in zip(r.masks.data.cpu().numpy(),r.boxes.xyxy.tolist(),r.boxes.conf.tolist()):
                if b[3]-b[1]<130:continue
                x0,y0,x1,y1=[int(v) for v in b];x0,y0=max(0,x0),max(0,y0);l.append(dict(c=2,cf=cf,b=b,x=(x0,y0),m=k[y0:y1,x0:x1]>.5,p=None))
        o.append(l)
    pickle.dump(o,open(f'car_{c}.pkl','wb'));print(c,[len(l) for l in o])
