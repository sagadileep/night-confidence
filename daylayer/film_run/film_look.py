"""One detector looks at every picture of the three night films. usage: python film_look.py <old|all2|med1>. Rules: RULES.md"""
import os,sys,json,time,zipfile; import numpy as np,cv2
H=os.environ['HERE']; RES=os.environ['RES']; n=sys.argv[1]; STEP=int(os.environ.get('STEP','1')); M={'old':H+'/../big_run/start.pt','all2':H+'/../night_run/results/private/all2.pt','med1':H+'/../night_run/results/private/med1.pt'}[n]; f=f'{RES}/film_{n}.jsonl'; have=set()
if os.path.exists(f):                                    # a half written last line would spoil the next one
    b=open(f,'rb').read(); k=b.rfind(b'\n')+1
    if k<len(b): open(f,'wb').write(b[:k])
    have={json.loads(l)[0] for l in open(f)}
Z=zipfile.ZipFile(H+'/../lynred/LYNRED_stereovision_V2.zip'); ALL=[(s,c,i) for s in(59,129,213) for c in(1,2) for i in range(1,1801,STEP)]; L=[x for x in ALL if '%d/%d/%04d'%x not in have]
if L:
    import torch; from ultralytics import YOLO; m=YOLO(M); d=0 if torch.cuda.is_available() else 'cpu'; t=time.time()
    with open(f,'a') as o:
        for j,(s,c,i) in enumerate(L):
            im=cv2.imdecode(np.frombuffer(Z.read(f'stereo_dataset/sequence_{s}/sequence_ir_{c}/8bits/image_{i:07d}.png'),np.uint8),0); assert im.shape==(480,640)
            r=m.predict(cv2.cvtColor(im,8),imgsz=(1024,1280),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps(['%d/%d/%04d'%(s,c,i),[[round(float(q),4),*[round(float(v),1) for v in x]] for q,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
            if j%500==499: o.flush(); print(f"  {time.strftime('%H:%M')} {n}: {j+1} of {len(L)} film pictures, about {(time.time()-t)/(j+1)*(len(L)-j-1)/60:.0f} min left",flush=True)
print(n,'has looked at the films',flush=True)
