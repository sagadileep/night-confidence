from base import *;import json,torch;torch.set_num_threads(1)
from ultralytics import YOLO
C=YOLO('/home/claude/dayl/yolo11l-seg.pt');R={}
def br(i):f=i.astype(np.float32)/255;f=np.clip(f-np.percentile(f,5),0,1);s=np.clip(.55/max(np.percentile(f.max(2),97),.03),1,12);return (np.clip(f*s,0,1)**.6*255).astype(np.uint8)
for n in range(10300,10383):
    i=cv2.imread(f'{NS}/RGB/{n:06d}.png');o=[]
    for v in(i,br(i)):
        r=C.predict(v,imgsz=1280,conf=.2,classes=[0],verbose=False)[0];o.append([[round(float(q),2),*[int(v) for v in b]] for q,b in zip(r.boxes.conf,r.boxes.xyxy)])
    R[n]=o
    if n in(10340,10360,10372):cv2.imwrite(f'b{n}.jpg',np.vstack([i,br(i)]))
json.dump(R,open('cam.json','w'));print('raw',[(n,o[0]) for n,o in R.items() if o[0]]);print('bright',[(n,o[1]) for n,o in R.items() if o[1]])
