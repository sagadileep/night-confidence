import json,urllib.request as u,cv2,numpy as np,concurrent.futures as cf,time,torch;torch.set_num_threads(2)
from s import B
from ultralytics import YOLO
I=json.load(open('idx.json'));Y=YOLO('/home/claude/mc/multicam_results/yolov8s_multicam.pt')
def g(p):
    for k in range(6):
        try:return p,cv2.imdecode(np.frombuffer(u.urlopen(B+p,timeout=60).read(),np.uint8),-1)
        except Exception:time.sleep(4*(k+1))
    return p,None
have={int(f[:6]) for f,_ in I['snu_evening/RGB']};N=sorted(int(f[:6]) for f,_ in I['snu_evening/Thermal']);N=[n for n in N if n in have][::10];R={int(k):v for k,v in json.load(open('scan2.json')).items()};N=[n for n in N if n not in R];print(len(N),flush=True)
with cf.ThreadPoolExecutor(12) as x:
    for k in range(0,len(N),40):
        for p,t in x.map(g,[f'snu_evening/Thermal/{n:06d}.png' for n in N[k:k+40]]):
            if t is None:continue
            t=(t if t.ndim==2 else t[...,0]).astype(np.float32);v=cv2.GaussianBlur(t,(0,0),.7);v=(np.clip((v-np.median(v)+90)/350,0,1)*255).astype(np.uint8);r=Y.predict(cv2.cvtColor(cv2.resize(v,None,fx=2,fy=2,interpolation=2),8),imgsz=(544,1280),conf=.35,classes=[0,1,2,3,5,7],verbose=False)[0];R[int(p[-10:-4])]=[(int(c),round(float(q),2),[round(float(z)/2) for z in b]) for c,q,b in zip(r.boxes.cls,r.boxes.conf,r.boxes.xyxy)]
        json.dump(R,open('scan2.json','w'))
print('done',len(R),flush=True)
