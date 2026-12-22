import sys,json,cv2,numpy as np,urllib.request as u,time,concurrent.futures as cf,os;sys.path.insert(0,'/home/claude/th')
from lb import load
from ultralytics import YOLO;import torch;torch.set_num_threads(2)
B='https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/resolve/main/';S=[k for k in json.load(open('sel.json')) if '_16_13_18' not in k and '_16_15_41' not in k]
C=YOLO('/home/claude/dayl/yolo11l-seg.pt');T=YOLO('/home/claude/mc/multicam_results/yolov8s_multicam.pt');R=json.load(open('det.json')) if os.path.exists('det.json') else {}
def g(p):
    for k in range(7):
        try:return cv2.imdecode(np.frombuffer(u.urlopen(B+p,timeout=60).read(),np.uint8),-1)
        except Exception:time.sleep(3*(k+1))
def br(i):f=i.astype(np.float32)/255;s=np.clip(.55/max(np.percentile(f.max(2),97),.03),1,12);return (np.clip(f*s,0,1)**.6*255).astype(np.uint8)
def d(m,i,sz,cls):
    r=m.predict(i,imgsz=sz,conf=.03,classes=cls,verbose=False)[0];return [[round(float(q),3),int(c),*[round(float(v),1) for v in b]] for q,c,b in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy)]
t0=time.time()
for s in S:
    L=load(f'/home/claude/th/raw/{s}/label.pkl')['info'];J=[k for k in range(0,len(L),3) if f'{s}/{k}' not in R]
    with cf.ThreadPoolExecutor(6) as x:
        for a in range(0,len(J),8):
            P=list(x.map(lambda k:(k,g(L[k]['sensor']['rgb_left_path']),g(L[k]['sensor']['thermal_left_path'])),J[a:a+8]))
            for k,i,t in P:
                if i is None or t is None:print('miss',s,k);continue
                t=cv2.cvtColor(t,8) if t.ndim==2 else t[...,:3];R[f'{s}/{k}']=dict(c=d(C,i,1280,[0,1,3]),b=d(C,br(i),1280,[0,1,3]),t=d(T,cv2.resize(t,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC),960,[0,1,3]))
    json.dump(R,open('det.json','w'));print(s,len(R),round(time.time()-t0),flush=True)
