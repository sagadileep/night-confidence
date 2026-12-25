"""finds of one detector on every picture. usage: python detect.py old|rain|cam <data> <out folder> <yolo11l.pt> [drives.json]"""
import sys, os; H0=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(H0,'..','thermal_rain'));import rain,cv2,json,torch
from ultralytics import YOLO
torch.set_num_threads(2);R,OUT,CAM=sys.argv[2:5];DR=[s for v in json.load(open(sys.argv[5])).values() for s in v] if len(sys.argv)>5 else rain.CFG['test'];H=rain.HERE;what=sys.argv[1]
W={'old':(H+'/start.pt',960,'thermal_left_path'),'rain':(H+'/results/rain1/B.pt',960,'thermal_left_path'),'cam':(CAM,1280,'rgb_left_path')}[what]
f=W[0]
try:
    import openvino;m=YOLO(f);d=m.export(format='openvino',imgsz=(768,960) if what!='cam' else (800,1280));m=YOLO(d,task='detect');sz=(768,960) if what!='cam' else (800,1280)
except Exception as e:print('no openvino',e);m=YOLO(f);sz=W[1]
O={}
for s in DR:
    rain.many([f['sensor'][q] for f in rain.frames(s,R) for q in('radar_path','rgb_left_path','thermal_left_path')],R,8)
    for k,x in enumerate(rain.frames(s,R)):
        if not os.path.exists(R+'/'+x['sensor'][W[2]]):O[f'{s}/{k}']=[];print('missing',s,k);continue
        im=cv2.imread(R+'/'+x['sensor'][W[2]],0 if what!='cam' else 1);im=cv2.cvtColor(im,8) if what!='cam' else im
        r=m.predict(im,imgsz=sz,conf=.02,classes=[0,1] if what!='cam' else [0,1,2,3,5,7],verbose=False)[0]
        O[f'{s}/{k}']=[[round(float(q),3),int(c),*[round(float(v),1) for v in b]] for q,c,b in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy)]
    print(what,s,flush=True)
json.dump(O,open(f'{OUT}/{what}.json','w'))
