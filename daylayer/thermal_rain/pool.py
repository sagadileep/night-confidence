import sys,json,cv2,numpy as np,random;sys.path.insert(0,'.');import rain
root='/home/claude/ds';old={k:[[q,c,*[v/2 for v in b]] for q,c,*b in d['t']] for k,d in json.load(open('../v9/night_count/det.json')).items() if '04_01_15_38' not in k}
D=dict(old=old,B=json.load(open('results/rain1/test_B.json')),C=json.load(open('results/rain2/test_C.json')),M=json.load(open('results/rain2/test_M.json')));L={s:rain.frames(s,root) for s in rain.CFG['test']}
def iou(a,b):i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
P=[]
for n,R in D.items():
    X=[]
    for k,d in R.items():
        s,j=k.rsplit('/',1);a=L[s][int(j)]['annos'];G=[[b[0],b[1],b[0]+b[2],b[1]+b[3]] for c,b in zip(a['name'],a['gt_boxes_thermal']) if str(c) in('Pedestrian','Bike')];K=[]
        for x in sorted(d,key=lambda x:-x[0]):
            if all(iou(x[2:],g)<=.1 for g in G) and all(iou(x[2:],y)<=.3 for y in K):K.append(x[2:]);X.append((x[0],k,x[2:]))
    X.sort(key=lambda x:-x[0]);print(n,len(X));P+=[(k,b) for q,k,b in X[:112]]
U=[]
for k,b in P:
    if not any(k==c and iou(b,e)>.4 for c,e in U):U.append((k,b))
random.Random(5).shuffle(U);json.dump(U,open('/tmp/pool.json','w'));print(len(U));T=[]
for i,(k,b) in enumerate(U):
    s,j=k.rsplit('/',1);im=cv2.imread(f"{root}/{L[s][int(j)]['sensor']['thermal_left_path']}",0);im=cv2.GaussianBlur(im,(0,0),.6).astype(np.float32);cx,cy,h=(b[0]+b[2])/2,(b[1]+b[3])/2,max(b[3]-b[1],16)*1.25;x0,y0,x1,y1=[int(v) for v in(max(0,cx-h),max(0,cy-h),min(480,cx+h),min(384,cy+h))];c=im[y0:y1,x0:x1];lo,hi=np.percentile(c,[1,99.7]);c=(np.clip((c-lo)/max(hi-lo,8),0,1)*255).astype(np.uint8);c=cv2.cvtColor(cv2.resize(c,(180,180),interpolation=2),8);f=180/(x1-x0),180/(y1-y0);cv2.rectangle(c,(int((b[0]-x0)*f[0]),int((b[1]-y0)*f[1])),(int((b[2]-x0)*f[0]),int((b[3]-y0)*f[1])),(0,200,255),1);cv2.putText(c,str(i),(3,18),0,.6,(0,255,0),2);T.append(c)
while len(T)%10:T.append(T[0]*0)
S=[np.hstack(T[i:i+10]) for i in range(0,len(T),10)]
for q in range(0,len(S),8):cv2.imwrite(f'/tmp/pool{q//8}.jpg',np.vstack(S[q:q+8]))
print(len(S))
