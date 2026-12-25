import json,cv2,numpy as np,torch;torch.set_num_threads(2)
from ultralytics import YOLO
B='/home/claude/night-confidence/daylayer/thermal_rain/';TH=dict(old=.165,B=.046,C=.034);M=dict(old=YOLO(B+'start.pt'),B=YOLO(B+'results/rain1/B.pt'),C=YOLO(B+'results/rain2/C.pt'));P=[];FA={k:0 for k in TH}
for n in('night_rain_0','night_rain_1','night_rain_2'):
    O=json.load(open(n+'/o.json'));ir=np.array(O['ir'])
    for t,l in O['lt']:
        for x in l:
            if x[1] in('Pedestrian','BicycleRider'):P.append((n,int(ir[np.argmin(abs(ir-t))]),x))
print(len(P),'labels',len({x[0] for _,_,x in P}),'people');H={k:[] for k in TH}
for n,t,x in P:
    im=cv2.cvtColor(cv2.imread(f'{n}/ir/{t}.jpg',0),8);b=[x[2]-x[4]/2,x[3]-x[5]/2,x[2]+x[4]/2,x[3]+x[5]/2];m=.25*x[4]+6
    for k,mo in M.items():
        r=mo.predict(im,imgsz=960,conf=TH[k],classes=[0,1],verbose=False)[0].boxes.xyxy.numpy();H[k].append(any(b[0]-m<(q[0]+q[2])/2<b[2]+m and b[1]-m<(q[1]+q[3])/2<b[3]+m and .4<(q[3]-q[1])/x[5]<2.2 for q in r))
print({k:sum(v) for k,v in H.items()},'pair',sum(a or b for a,b in zip(H['old'],H['B'])));I=[x[0] for _,_,x in P]
for i in sorted(set(I)):print(i,I.count(i),{k:sum(h for h,j in zip(v,I) if j==i) for k,v in H.items()},[round(x[5]) for _,_,x in P if x[0]==i][:3])
R=[]
for n,t,x in P[::3][:12]:im=cv2.imread(f'{n}/ir/{t}.jpg');cv2.rectangle(im,(int(x[2]-x[4]/2),int(x[3]-x[5]/2)),(int(x[2]+x[4]/2),int(x[3]+x[5]/2)),(0,255,255),2);R.append(cv2.resize(im,(400,320)))
while len(R)%4:R.append(R[0]*0)
cv2.imwrite('/tmp/ham.jpg',np.vstack([np.hstack(R[i:i+4]) for i in range(0,len(R),4)]))
