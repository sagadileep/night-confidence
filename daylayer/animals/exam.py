"""the exam of RULES.md. usage: python exam.py model.onnx strength live_folder(1-4) further_folder(a-f) kaist_heat_folder polish_repo video.npy video.json out.json [parts]"""
import sys,os,glob,json,numpy as np,cv2; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','live'),os.path.dirname(os.path.abspath(__file__))]
import onnxruntime as rt; from brain import Drive,GROUND; from compose import *; from steady import steady
MODEL,TH,L1,L2,KA,PO,VN,VJ,OUT=sys.argv[1:10]; TH=float(TH); PARTS=sys.argv[10] if len(sys.argv)>10 else '1234'
s=rt.InferenceSession(MODEL,providers=['CPUExecutionProvider']); HH,WW=s.get_inputs()[0].shape[2:]; from closer import cut; cl=rt.InferenceSession(os.path.join(os.path.dirname(MODEL),'closer.onnx'),providers=['CPUExecutionProvider'])
def look(im,th=None):
    lim=th or TH; th=.1; h,w=im.shape; r=min(HH/h,WW/w); W,H=round(w*r),round(h*r); c=np.full((HH,WW),114,np.uint8); x,y=(WW-W)//2,(HH-H)//2; c[y:y+H,x:x+W]=cv2.resize(im,(W,H),interpolation=cv2.INTER_LINEAR)
    o=s.run(None,{'images':np.repeat(c[None,None].astype(np.float32)/255,3,1)})[0][0]; q=o[4]; m=q>th; o,q=o[:4,m],q[m]
    if not len(q): return []
    b=np.stack([o[0]-o[2]/2,o[1]-o[3]/2,o[2],o[3]],1); L=[(float(q[j]),(b[j][0]-x)/r,(b[j][1]-y)/r,(b[j][0]+b[j][2]-x)/r,(b[j][1]+b[j][3]-y)/r) for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)]
    p=cl.run(None,{'x':np.stack([cut(im,l[1:]) for l in L]).astype(np.float32)})[0]; return [v for v in (((l[0]*float(q_))**.5,*l[1:]) for l,q_ in zip(L,p)) if v[0]>lim]      # root of detector x close look
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
def polish():
    A=[]
    for f in sorted(glob.glob(PO+'/HOG-SVM/128x128/*/*.jpg')):
        c=cv2.imread(f,0); q=cv2.GaussianBlur(c,(3,3),0); edge=np.r_[c[0],c[-1],c[:,0],c[:,-1]]; b=float(np.median(edge)); top=float(np.percentile(c,99)); m=(q>b+.28*(top-b)).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3))); n,l,st,_=cv2.connectedComponentsWithStats(m)
        if n<2: continue
        m=(l==1+st[1:,4].argmax()); y,x=np.where(m); k=np.s_[y.min():y.max()+1,x.min():x.max()+1]; A.append(('boar' if 'boar' in f else 'deer',np.clip((c[k].astype(np.float32)-b)/max(top-b,10),.1,1.1),cv2.GaussianBlur(m[k].astype(np.float32),(0,0),.8)))
    return A
DR=[Drive(d) for r in (L1,L2) for d in sorted(glob.glob(r+'/*')) if os.path.isdir(d)]; R=json.load(open(OUT)) if os.path.exists(OUT) else {}; R.update(model=os.path.basename(MODEL),strength=TH); g=np.random.default_rng(11); seen=[]
if '1' in PARTS:
    A=polish(); T=[]; print('Polish animals',len(A),flush=True)
    for z in (10,20,30,40,50,60):
        for i,(kind,H,M) in enumerate(A):
            d=DR[(i*7+z//10)%len(DR)]; k=int(g.integers(5,d.n-5)); im=cv2.imread(d.file('thermal',k),0).astype(np.float32); y=g.uniform(-.36,.36)*z; u,v,zz=d.proj(np.array([z,y,GROUND])); tall=g.uniform(.65,.95) if kind=='boar' else g.uniform(.9,1.4); con=g.uniform(20,70); b=paste(im,H,M,u,v,d.Kt[1,1]*tall/z,con,g,flip=g.random()<.5,blur=.6)
            if b is None: continue
            im=np.clip(im,0,255).astype(np.uint8); D=look(im,.05); q=max([e[0] for e in D if iou(e[1:],b)>.25] or [0]); T.append(dict(z=z,kind=kind,con=con,h=b[3]-b[1],q=q,drive=d.name)); 
            if i%15==0: seen.append((im,b,q,z,kind))
    R['polish']=T
    for z in (10,20,30,40,50,60): X=[t for t in T if t['z']==z]; print(z,'m: found',sum(t['q']>TH for t in X),'of',len(X),{k:f"{sum(t['q']>TH for t in X if t['kind']==k)}/{sum(t['kind']==k for t in X)}" for k in('deer','boar')},flush=True)
    S=[]
    for im,b,q,z,k in seen[:24]: c=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR); cv2.rectangle(c,(b[0]-3,b[1]-3),(b[2]+3,b[3]+3),(80,220,80) if q>TH else (60,60,240),1); cv2.putText(c,f'{k} {z} m  {q:.2f}',(6,16),0,.5,(255,255,255),1); S.append(c)
    cv2.imwrite(OUT.replace('.json','.jpg'),np.vstack([np.hstack(S[i:i+6]) for i in range(0,len(S)//6*6,6)]))
if '2' in PARTS:
    V=np.load(VN); B=json.load(open(VJ)); T=[]
    for im,(i,bb) in zip(V,B):
        if not bb: continue
        small=cv2.resize(im,(640,round(im.shape[0]*640/im.shape[1])),interpolation=cv2.INTER_AREA); k=640/im.shape[1]; D=look(small,.05); T+= [dict(i=i,h=(b[3]-b[1])*k,q=max([e[0] for e in D if iou(e[1:],[v*k for v in b])>.25] or [0])) for b in bb]
    R['illinois']=T; print('Illinois: found',sum(t['q']>TH for t in T),'of',len(T),{f'{a}-{b} px':f"{sum(t['q']>TH for t in T if a<=t['h']<b)}/{sum(a<=t['h']<b for t in T)}" for a,b in((0,15),(15,25),(25,40),(40,999))},flush=True)
if '3' in PARTS:
    E={}
    for d in DR: run=[look(cv2.imread(d.file('thermal',k),0)) for k in range(d.n)]; E[d.name]=dict(s=float(d.t[-1]-d.t[0]),ev=steady(run,15))
    R['drives']=E; print('ten drives: steady false',sum(len(e['ev']) for e in E.values()),'in',round(sum(e['s'] for e in E.values())),'s',{k:len(e['ev']) for k,e in E.items()},flush=True)
if '4' in PARTS:
    E={}
    for v in ('set03/V000','set03/V001','set04/V000','set04/V001','set05'):
        fs=sorted(glob.glob(f'{KA}/{v}/lwir/*')); run=[look(cv2.imread(f,0)) for f in fs]; E[v]=dict(n=len(fs),ev=[dict(**{q:w for q,w in e.items()},f=fs[e['k0']]) for e in steady(run,5)]); print(v,len(fs),len(E[v]['ev']),flush=True)
    R['kaist']=E
json.dump(R,open(OUT,'w'),default=float)
