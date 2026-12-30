import sys,re,os,glob,json,numpy as np,cv2
from ultralytics import YOLO; import torch; torch.set_num_threads(4)
def part(f): d,t=re.search(r'_(\d{8})_(\d{6})_',os.path.basename(f)).groups(); return 'teach' if d=='20250601' else 'exam'
F=sorted((f for f in glob.glob('/tmp/dv/*/images/bw_*.jpg') if part(f)=='exam'),key=lambda f:(re.search(r'_(\d{8})_',f)[1],int(re.search(r'frame_(\d+)',f)[1])))[::5]
iou=lambda a,b:(lambda i:i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9))(max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])))
m=YOLO('/home/claude/all1/daylayer/all_in_one/results/all1/all.pt'); X=[];W=[];P=[]
for n,f in enumerate(F):
    im=cv2.imread(f,0); h,w=im.shape; B=[]
    for l in open(f.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'):
        q=[float(v) for v in l.split()[1:]]
        if len(q)==4: x,y,a,b=q; B.append(((x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h))
        elif len(q)>4: B.append((min(q[::2])*w,min(q[1::2])*h,max(q[::2])*w,max(q[1::2])*h))
    r=m.predict(cv2.cvtColor(im,8),imgsz=960,conf=.02,verbose=False)[0]; D=sorted([[float(c),int(k),*[float(v) for v in b]] for c,k,b in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy)],reverse=True); A=[d for d in D if d[1]==3]; P+=[d[0] for d in D if d[1]==0]
    used=set()
    for b in B:
        j=next((j for j,d in enumerate(A) if j not in used and iou(d[2:],b)>.3),None); used|={j}; X.append((n,b[3]-b[1],A[j][0] if j is not None else 0.))
    for j,d in enumerate(A):
        if j not in used and max([iou(d[2:],b) for b in B] or [0])<.1: W.append(d[0])
json.dump(dict(X=X,W=W,P=P,n=len(F)),open('/tmp/deer.json','w'))
x=np.array(X); s=np.sort(W)[::-1]; print(len(F),'pictures',len(X),'deer','wrong in all',len(W)); t=s[67] if len(s)>67 else .02
for nm,t in (('as many wrong finds as now (67)',t),('21 wrong',s[21] if len(s)>21 else .02),('.1',.1),('.25',.25)): print(nm,'strength %.2f'%t,'found',int((x[:,2]>t).sum()),'= %.1f %%'%(100*np.mean(x[:,2]>t)),'wrong',int((s>t).sum()),'called a person',sum(p>t for p in P))
