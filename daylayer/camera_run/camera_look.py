"""One normal-camera detector looks at the 1,889 night pictures. usage: python camera_look.py <l|x|night>. Rules: RULES.md"""
import os,sys,json,time,zipfile; import numpy as np,cv2
H=os.environ['HERE']; RES=os.environ['RES']; B=os.environ['NC_HOME']; n=sys.argv[1]; STEP=int(os.environ.get('STEP','1')); M={'l':B+'/camera/yolo11l.pt','x':B+'/camera/yolo11x.pt','night':H+'/../daynight_results/daynight_results/yolov8s_daynight.pt'}[n]; f=f'{RES}/cam_{n}.jsonl'; have=set()
if os.path.exists(f):
    b=open(f,'rb').read(); k=b.rfind(b'\n')+1
    if k<len(b): open(f,'wb').write(b[:k])
    have={json.loads(l)[0] for l in open(f)}
Z=zipfile.ZipFile(H+'/../lynred/LYNRED_multimodal_detection_V2.zip'); Q=[]
for p in('test','train'): Q+=[(i['file_name'],i['visible_image']) for i in json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json'))['images'] if i['time_of_day']=='night']
L=[q for q in Q[::STEP] if q[0] not in have]
if L:
    import torch; from ultralytics import YOLO; m=YOLO(M); names={int(k):v for k,v in m.names.items()}; c=[k for k,v in names.items() if v.lower() in('person','pedestrian','people')]; assert c,names; d=0 if torch.cuda.is_available() else 'cpu'; t=time.time(); print(' ',n,'looks for',[names[k] for k in c],flush=True)
    with open(f,'a') as o:
        for j,(k,v) in enumerate(L):
            im=cv2.imdecode(np.frombuffer(Z.read('detection_dataset/visible/'+v),np.uint8),1); assert im.shape==(960,1280,3)
            r=m.predict(im,imgsz=(960,1280),conf=.01,iou=.7,classes=c,device=d,verbose=False)[0]; o.write(json.dumps([k,[[round(float(q),4),*[round(float(x),1) for x in y]] for q,y in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
            if j%300==299: o.flush(); print(f"  {time.strftime('%H:%M')} {n}: {j+1} of {len(L)} pictures, about {(time.time()-t)/(j+1)*(len(L)-j-1)/60:.0f} min left",flush=True)
print(n,'has looked at all pictures',flush=True)
