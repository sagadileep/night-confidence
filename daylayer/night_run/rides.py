"""usage: python rides.py look. Finds of the four detectors on every third picture of the 8 night rides. Rules: RULES_NIGHT_RIDES.md"""
import sys,os,json,time,zipfile; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import numpy as np; import teach_night as T; RES=os.environ['RES']; F=RES+'/rides'; NAMES=('old','all1','all2','med1')
def rides():
    Z=zipfile.ZipFile(T.S+'/lynred/LYNRED_range_estimation_V2.zip'); N=sorted(n for n in Z.namelist() if n.startswith('range_dataset/8bits/vga/') and '/night/' in n and 'bike_no' in n and 'no_bike' not in n and n.endswith('.png')); return Z,[n for n in N if int(n[-12:-4])%3==0]
def look():
    import cv2,torch; from ultralytics import YOLO; os.makedirs(F,exist_ok=True); Z,N=rides(); T.say(len(N),'pictures of',len({n.split('/')[-3] + n.split('/')[-5] for n in N}),'night rides')
    for q in NAMES:
        f=f'{F}/look_{q}.jsonl'; have={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); todo=[n for n in N if n not in have]
        if todo:
            m=YOLO(T.OLD['old'] if q=='old' else f'{RES}/private/{q}.pt'); d=0 if torch.cuda.is_available() else 'cpu'; t=time.time()
            with open(f,'a') as o:
                for i,n in enumerate(todo):
                    im=cv2.imdecode(np.frombuffer(Z.read(n),np.uint8),0); assert im.shape==(480,640)
                    r=m.predict(cv2.cvtColor(im,8),imgsz=(768,960),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([n,[[round(float(a),4),*[round(float(v),1) for v in x]] for a,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
                    if i%1000==999: T.say(f'  {q}: {i+1} of {len(todo)}, about {(time.time()-t)/(i+1)*(len(todo)-i-1)/60:.0f} min left for this one')
        T.say(q,'has looked at all pictures')
if __name__=='__main__': globals()[sys.argv[1]]()
