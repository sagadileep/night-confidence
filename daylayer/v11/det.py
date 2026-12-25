import json,numpy as np,cv2,torch,pickle,sys;torch.set_num_threads(2)
from ultralytics import YOLO
n='night_rain_1';O=json.load(open(n+'/o.json'));c=np.array(O['cam']);i=np.array(O['ir']);t0=c[0];S=[(114.5,128.),(143.,161.6)]
F=[t for t in c if any(a<=(t-t0)/1e9<=b for a,b in S)];R={}
C=YOLO('yolo11l-seg.pt');A=YOLO('/home/claude/night-confidence/daylayer/thermal_rain/start.pt');B=YOLO('/home/claude/night-confidence/daylayer/thermal_rain/results/rain1/B.pt')
for t in F:
    im=cv2.imread(f'{n}/cam/{t}.jpg');r=C.predict(im,imgsz=1280,conf=.25,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0];o=[]
    if r.masks is not None:
        for q,k,b,p in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy.numpy(),r.masks.xy):o.append((float(q),int(k),b,p.astype(np.float32)))
    ti=int(i[np.argmin(abs(i-t))]);T=cv2.imread(f'{n}/ir/{ti}.jpg',0);v=cv2.cvtColor(T,8);h=[]
    for m,cl in((A,[0,1]),(B,[0,1])):
        r=m.predict(v,imgsz=960,conf=.05,classes=cl,verbose=False)[0];h.append([(float(q),int(k),b) for q,k,b in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy.numpy())])
    R[int(t)]=dict(cam=o,ir=ti,old=h[0],rain=h[1])
pickle.dump(R,open('det.pkl','wb'));print(len(R))
