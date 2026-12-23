"""people in tonight's thermal pictures: box, warm outline, distance from tonight's laser, place in the world"""
from base import *;import pickle,torch;torch.set_num_threads(1)
from ultralytics import YOLO
Y=YOLO('/home/claude/mc/multicam_results/yolov8s_multicam.pt');OUT={}
for n in [n for n in sorted(NT) if os.path.exists(f'{NS}/Thermal/{n:06d}.png') and n>=11124]:
    t=cv2.imread(f'{NS}/Thermal/{n:06d}.png',-1);t=(t if t.ndim==2 else t[...,0]).astype(np.float32);o=[];g=cv2.GaussianBlur(t,(0,0),.7);md=np.median(g);v=(np.clip((g-md+90)/350,0,1)*255).astype(np.uint8);B=[]
    for sc,cx,cy,w in((2,0,0,v),(3,170,40,v[40:210,170:510])):
        w=cv2.cvtColor(cv2.resize(w,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC),8);r=Y.predict(w,imgsz=(-(-w.shape[0]//32)*32,-(-w.shape[1]//32)*32),conf=.25,classes=[0,1,2,3,5,7],verbose=False)[0]
        B+=[(float(q),int(c),b/sc+np.array([cx,cy,cx,cy])) for c,q,b in zip(r.boxes.cls,r.boxes.conf,r.boxes.xyxy.cpu().numpy())]
    B.sort(key=lambda a:-a[0]);K_=[]
    for q,c,b in B:
        def io(e):i=max(0,min(b[2],e[2])-max(b[0],e[0]))*max(0,min(b[3],e[3])-max(b[1],e[1]));return i/min((b[2]-b[0])*(b[3]-b[1]),(e[2]-e[0])*(e[3]-e[1]))
        if all(io(e)<.55 for _,_,e in K_):K_.append((q,c,b))
    d=np.zeros((258,640),np.float32);
    for q,c,b in K_:
        x0,y0,x1,y1=b;h=y1-y0;w=x1-x0;X0,Y0,X1,Y1=[int(k) for k in(max(0,x0-w*.3-2),max(0,y0-h*.08-2),min(639,x1+w*.3+3),min(257,y1+h*.08+3))]
        s=t[Y0:Y1,X0:X1];S=cv2.resize(s,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC);S=cv2.GaussianBlur(S,(0,0),2.);ew=max(4,int((x0-X0)*6*.8));side=np.c_[S[:,:ew],S[:,-ew:]];rb=cv2.GaussianBlur(np.percentile(side,60,axis=1).astype(np.float32)[:,None],(1,0),0,sigmaX=1,sigmaY=5) if 0 else np.percentile(side,60,axis=1)[:,None]
        k_=np.ones(25)/25;rb=np.convolve(np.pad(rb[:,0],12,'edge'),k_,'valid')[:,None];ins=S[int((y0-Y0)*6):int((y1-Y0)*6),int((x0-X0)*6):int((x1-X0)*6)];hot=np.percentile(ins,90) if ins.size else S.max();D=S-rb;pk=max(hot-np.median(rb),1)
        gx=np.clip((np.arange(S.shape[1])-(x0-X0-.06*w)*6)/6,0,1)*np.clip(((x1-X0+.06*w)*6-np.arange(S.shape[1]))/6,0,1);gy=np.clip((np.arange(S.shape[0])-(y0-Y0-.03*h)*6)/6,0,1)*np.clip(((y1-Y0+.03*h)*6-np.arange(S.shape[0]))/6,0,1)
        m=((D*gx[None]*gy[:,None])>.40*pk).astype(np.uint8);r_=max(3,int(.10*w*6))|1;m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(r_,r_)));m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(2*r_+1,2*r_+1)))
        k,lb,st,ce=cv2.connectedComponentsWithStats(m)
        if k>1:m=(lb==1+int(np.argmax(st[1:,4]))).astype(np.uint8)
        if k<2 or m.sum()<.18*w*h*36:   # too faint for a clean outline: a simple upright figure
            m=np.zeros(S.shape,np.uint8);cx=(x0+x1)/2-X0;cv2.ellipse(m,(int(cx*6),int((y0-Y0+h*.56)*6)),(int(w*.32*6),int(h*.43*6)),0,0,360,1,-1);cv2.circle(m,(int(cx*6),int((y0-Y0+h*.09)*6)),int(h*.085*6),1,-1)
        bx=d[int(y0+h*.1):int(y1-h*.1)+1,int(x0+w*.25):int(x1-w*.25)+1];g=bx[bx>1.5];hd=1.7*KT[1]/max(h,1);z=None
        if len(g):
            g2=g[abs(np.log(g/hd))<.45]
            if len(g2)>=2:z=float(np.percentile(g2,35))
        dd=z or hd;M=NT[n]@TR;p=(np.array([((x0+x1)/2-KT[2])/KT[0]*dd,(y1-KT[3])/KT[1]*dd,dd])@M[:3,:3].T)+M[:3,3];o.append(dict(c=int(c),cf=float(q),b=b,m=m,o=(X0,Y0),z=z,hd=hd,p=p,s=s.copy(),bg=float(np.median(np.r_[s[:,:2].ravel(),s[:,-2:].ravel()]))))
    OUT[n]=o
pickle.dump(OUT,open('ppl.pkl','wb'))
for n in sorted(OUT)[::8]:print(n,[(q['c'],round(q['cf'],2),round(q['b'][3]-q['b'][1]),None if q['z'] is None else round(q['z'],1),round(q['hd'],1),q['p'].round(1).tolist()) for q in OUT[n] if q['c']==0 and q['cf']>.25])
