"""usage: python teach_far.py unpack | train <far1|fars> | look <name> [input size] | rides <name> | count. Rules: RULES.md"""
import sys,os,re,json,glob,time,shutil,zipfile,math,collections; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); P=B+'/people11'; RES=os.environ['RES']; HERE=os.environ['HERE']; S=HERE+'/..'; TINY=os.environ.get('TINY','')=='1'
import numpy as np,cv2
SIZE=320 if TINY else 960; ROUNDS,SHUT=(2,1) if TINY else (10,3); FAR=int(os.environ.get('FAR_N','6000')); RAIN=S+'/people_run/start.pt'; NR=S+'/night_run'; FLIR='https://huggingface.co/datasets/jsonhash/FLIR_aligned/resolve/main/aligned.zip'
OLD={'old':S+'/big_run/start.pt',**{n:f'{NR}/results/private/{n}.pt' for n in('all1','all2','med1')}}
def say(*a): print(*a,flush=True)
def path(n): return OLD.get(n) or f'{P}/{n}.pt'
def heat(im,b,w=1.6):
    """is the person warmer than what is beside him"""
    x0,y0,x1,y1=[int(v) for v in b]; k=max(x1-x0,3); A=im[max(y0,0):y1+1,max(x0,0):x1+1]; C=np.concatenate([im[max(y0,0):y1+1,max(int(x0-w*k),0):max(x0-1,1)].ravel(),im[max(y0,0):y1+1,x1+2:int(x1+w*k)].ravel()]); return float(np.percentile(A,80)-np.median(C)) if A.size and C.size else 0.
def boxes(l,w,h): return [[(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h] for c,x,y,a,b in (map(float,q.split()) for q in l.split('\n') if q.strip()) if c==0]
def flir():
    """FLIR teaching pictures with only warm people; cars and bicycles are not named, only people are taught"""
    import xml.etree.ElementTree as ET,urllib.request as u; z=P+'/aligned.zip'; o=P+'/images'; q=P+'/labels'; L=[]; n=collections.Counter()
    if not os.path.exists(z):
        for k in range(20):
            try:
                with u.urlopen(FLIR,timeout=60) as r,open(z+'.p','wb') as f:
                    while True:
                        b=r.read(1<<22)
                        if not b: break
                        f.write(b)
                zipfile.ZipFile(z+'.p').namelist(); os.replace(z+'.p',z); break
            except Exception as e: say('loading the FLIR pictures again:',str(e)[:80]); time.sleep(30)
        else: raise RuntimeError('the FLIR pictures could not be loaded')
    Z=zipfile.ZipFile(z); N=set(Z.namelist())
    for i in sorted(x.strip() for x in Z.read('align/align_train.txt').decode().split('\n') if x.strip()):
        p=f'align/JPEGImages/{i}.jpeg'
        if p not in N or f'align/Annotations/{i}.xml' not in N: n['not there']+=1; continue
        r=ET.fromstring(Z.read(f'align/Annotations/{i}.xml')); im=cv2.imdecode(np.frombuffer(Z.read(p),np.uint8),0); H_,W_=im.shape; B=[[float(b.find('bndbox').find(k).text) for k in('xmin','ymin','xmax','ymax')] for b in r.findall('object') if b.find('name').text=='person']
        if any(b[3]-b[1]>=14 and heat(im,b)<8 for b in B): n['cold people, left out']+=1; continue
        k='flir_'+re.sub(r'\W','_',i); cv2.imwrite(f'{o}/{k}.jpg',im,[1,95]); open(f'{q}/{k}.txt','w').write('\n'.join(f'0 {(b[0]+b[2])/2/W_:.6f} {(b[1]+b[3])/2/H_:.6f} {(b[2]-b[0])/W_:.6f} {(b[3]-b[1])/H_:.6f}' for b in B)); L.append(f'{o}/{k}.jpg'); n['people']+=len(B)
    say('flir',len(L),'pictures',dict(n)); return L
def far(L,n,seed=9):
    """real pictures shrunk to a half or a third, side by side in one picture, so that people are as small as at 80 to 150 m"""
    g=np.random.default_rng(seed); I=[]; hs=[]; out=[]
    for p in L:
        l=open(p.replace('/images/','/labels/')[:-3]+'txt').read()
        if l.strip(): I.append((p,[b[3]-b[1] for b in boxes(l,640,480)]))
    pool={k:[p for p,h in I if any(12<=x/k<=28 for x in h)] for k in(2,3)}; say('fit for a half:',len(pool[2]),'for a third:',len(pool[3]))
    for i in range(n):
        k=2 if g.random()<.6 else 3; W_,H_=640//k,480//k; T_=np.zeros((480,640),np.uint8); R=[]; faint=g.random()<.4; f=g.uniform(.4,.8)
        for y in range(k):
            for x in range(k):
                p=pool[k][int(g.integers(len(pool[k])))]; im=cv2.resize(cv2.imread(p,0),(640,480),interpolation=cv2.INTER_AREA); B=boxes(open(p.replace('/images/','/labels/')[:-3]+'txt').read(),640,480)
                if g.random()<.5: im=im[:,::-1].copy(); B=[[640-b[2],b[1],640-b[0],b[3]] for b in B]
                a=cv2.resize(im,(W_,H_),interpolation=cv2.INTER_AREA).astype(np.float32); B=[[v/k for v in b] for b in B]
                for b in B:
                    x0,y0,x1,y1=max(int(b[0])-1,0),max(int(b[1])-1,0),min(int(b[2])+2,W_),min(int(b[3])+2,H_)
                    if x1-x0<2 or y1-y0<2: continue
                    w=x1-x0; s=np.concatenate([a[y0:y1,max(x0-w,0):x0],a[y0:y1,x1:x1+w]],1); m=np.median(s,1)[:,None] if s.size else np.median(a[y0:y1])
                    if b[3]-b[1]<10: a[y0:y1,x0:x1]=m+g.normal(0,1.5,(y1-y0,w))
                    else:
                        if faint: a[y0:y1,x0:x1]=m+(a[y0:y1,x0:x1]-m)*f
                        R.append([b[0]+x*W_,b[1]+y*H_,b[2]+x*W_,b[3]+y*H_]); hs.append(b[3]-b[1])
                a=cv2.GaussianBlur(a,(0,0),g.uniform(.3,.7)) if g.random()<.5 else a; T_[y*H_:(y+1)*H_,x*W_:(x+1)*W_]=np.clip(a+g.normal(0,g.uniform(0,3),a.shape),0,255)
        q=f'{P}/images/far_{i:05d}.jpg'; cv2.imwrite(q,T_,[1,95]); open(f'{P}/labels/far_{i:05d}.txt','w').write('\n'.join(f'0 {(b[0]+b[2])/1280:.6f} {(b[1]+b[3])/960:.6f} {(b[2]-b[0])/640:.6f} {(b[3]-b[1])/480:.6f}' for b in R)); out.append(q)
        if i%1000==999: say('  far pictures',i+1,'of',n)
    hs=np.array(hs); say('far people',len(hs),'height 10/50/90 %',np.percentile(hs,[10,50,90]).round().tolist()); return out
def unpack():
    if os.path.exists(P+'/unpacked'): return say('pictures are ready')
    n={}; os.makedirs(P+'/images',exist_ok=True); os.makedirs(P+'/labels',exist_ok=True)
    for k,f in dict(ulm=[f'{NR}/in/ulm_{i}.zip' for i in range(3)],rwth=[S+'/people_run/in/rwth.zip'],zut=[S+'/people_run/in/zut.zip']).items():
        n[k]=[]
        for q in f:
            with zipfile.ZipFile(q) as z: z.extractall(P); n[k]+=sorted(P+'/'+x for x in z.namelist() if x.startswith('images/'))
        say(k,len(n[k]),'pictures')
    n['flir']=flir(); n['far']=far(n['ulm']+n['rwth']+n['zut']+n['flir'],FAR)
    if TINY: n={k:v[:4] for k,v in n.items()}
    A=sum(n.values(),[]); open(P+'/all.txt','w').write('\n'.join(A)); open(P+'/v.txt','w').write('\n'.join(n['ulm'][::40])); open(P+'/unpacked','w').write('ok'); say('one round:',len(A),'pictures')
def train(n):
    import torch; from ultralytics import YOLO; import ultralytics.engine.trainer as E; done=f'{P}/{n}.pt'; med=n=='far1'
    if os.path.exists(done): return say(n,'is ready')
    card=torch.cuda.is_available(); E.check_amp=lambda m:True; card and torch.set_autocast_dtype('cuda',torch.bfloat16); start=OLD['med1' if med else 'all2']
    y=P+'/all.yaml'; names=YOLO(RAIN).names; json.dump(dict(path=P,train='all.txt',val='v.txt',names={int(k):v for k,v in names.items()}),open(y,'w')); last=f'{P}/runs/{n}/weights/last.pt'; go=False
    if os.path.exists(last):
        try: go=torch.load(last,map_location='cpu',weights_only=False).get('epoch',-1)>=0
        except Exception: go=False
        if not go: shutil.rmtree(f'{P}/runs/{n}',ignore_errors=True)
    c=dict(t=0,n=0)
    def begin(t): c['t']=c['t'] or time.time()
    def step(t):
        c['n']+=1; k=len(t.train_loader); q=t.loss_items; ok=all(math.isfinite(float(v)) for v in (q.values() if isinstance(q,dict) else q))
        if not ok: say('STOP: the error number is invalid in',n,'round',t.epoch+1); os._exit(3)
        if c['n']%(5 if TINY else 200)==0: i=(c['n']-1)%k+1; s=(time.time()-c['t'])/c['n']; say(f"{time.strftime('%H:%M')} {n} round {t.epoch+1} of {t.epochs}, {i}/{k}, loss {[round(float(v),3) for v in (t.tloss.values() if isinstance(t.tloss,dict) else t.tloss)]} {t.batch_size/s:.0f} pictures/s, about {((t.epochs-t.epoch)*k-i)*s/60:.0f} min left for this part")
    for b in((2,) if TINY else(4,2) if med else(6,4,2)):
        try:
            m=YOLO(last if go else start); m.add_callback('on_train_batch_start',begin); m.add_callback('on_train_batch_end',step); say(n,'goes on' if go else 'starts',f'({b} pictures at once)'); a=dict(batch=b,workers=0 if TINY else 2,device=0 if card else 'cpu')
            if go: m.train(resume=True,**a)
            else: m.train(data=y,epochs=ROUNDS,imgsz=SIZE,optimizer='AdamW',lr0=1e-4,scale=.25,cos_lr=True,warmup_bias_lr=0.,close_mosaic=SHUT,patience=0,seed=1,hsv_h=0,hsv_s=0,hsv_v=.3,project=P+'/runs',name=n,exist_ok=True,cache=False,plots=False,val=False,verbose=False,**a)
            break
        except torch.OutOfMemoryError:
            m=None; torch.cuda.empty_cache(); c.update(t=0,n=0); go or shutil.rmtree(f'{P}/runs/{n}',ignore_errors=True)
            if b==2: raise
            say('the card is too full, fewer pictures at once')
    k=torch.load(last,map_location='cpu',weights_only=False); w=(k.get('ema') or k['model']).float().state_dict(); bad=[q for q,v in w.items() if v.is_floating_point() and not torch.isfinite(v).all()]; assert not bad,f'the taught detector is damaged: {bad[:3]}'
    shutil.copyfile(last,done+'.p'); os.replace(done+'.p',done); os.makedirs(RES+'/private',exist_ok=True); shutil.copyfile(done,f'{RES}/private/{n}.pt'); say(n,'READY')
def nights():
    R=zipfile.ZipFile(S+'/lynred/LYNRED_range_estimation_V2.zip'); J=json.load(R.open('range_dataset/metadata/labels.json')); nm={i['id']:i['file_name'] for i in J['images']}; L=collections.defaultdict(list)
    for a in J['annotations']:
        n=nm[a['image_id']]; m=re.match(r'vga/(\w+/\w+/night/\w+)/(\d+)m/',n)
        if m and int(m[2])<=200: x,y,w,h=a['bbox']; L[(m[1],int(m[2]))].append((n,[x,y,x+w,y+h]))
    P_=[]
    for (s,d),v in sorted(L.items()): v=sorted(v); P_+=[('p',s,d,*v[int(i)]) for i in np.linspace(0,len(v)-1,min(24,len(v)))]
    return R,P_
def traffic():
    Z=zipfile.ZipFile(S+'/lynred/LYNRED_multimodal_detection_V2.zip'); Q=[]
    for p in('test','train'):
        J=json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json')); A=collections.defaultdict(list)
        for a in J['annotations']:
            if a['category_id'] in(2,3,6): x,y,w,h=a['bbox']; A[a['image_id']].append((a['category_id'],[x,y,x+w,y+h]))
        Q+=[('t',i['sequence_id'],0,i['file_name'],A[i['id']]) for i in J['images'] if i['time_of_day']=='night']
    return Z,Q
def look(n,size=0):
    import torch; from ultralytics import YOLO; size=int(size); big=(size*4//5,size) if size else (SIZE*4//5,SIZE); f=f'{RES}/look_{n}'+(f'_{size}' if size else '')+'.jsonl'; have={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); R,P_=nights(); Z,Q=traffic(); L=P_+Q
    if TINY: L=P_[::300]+Q[::300]
    todo=[x for x in L if x[3] not in have]
    if not todo: return say(n,'has looked at all pictures')
    m=YOLO(path(n)); d=0 if torch.cuda.is_available() else 'cpu'; t=time.time()
    with open(f,'a') as o:
        for i,(w,s,_,k,b) in enumerate(todo):
            im=cv2.imdecode(np.frombuffer(R.read('range_dataset/8bits/'+k) if w=='p' else Z.read('detection_dataset/infrared/'+k),np.uint8),0); assert im.shape==(480,640)
            r=m.predict(cv2.cvtColor(im,8),imgsz=big,conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([k,[[round(float(q),4),*[round(float(v),1) for v in x]] for q,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
            if i%1000==999: say(f'  {n}: {i+1} of {len(todo)} exam pictures, about {(time.time()-t)/(i+1)*(len(todo)-i-1)/60:.0f} min left')
    say(n,'has looked at all pictures')
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1]); return 0. if w<=0 or h<=0 else w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
def on(d,b,m=4.): x,y=(d[0]+d[2])/2,(d[1]+d[3])/2; return b[0]-m<=x<=b[2]+m and b[1]-m<=y<=b[3]+m and .5<=(d[3]-d[1])/(b[3]-b[1])<=2
def count():
    """the same drive up to the person as in stop_in_time.py"""
    _,P_=nights(); _,Q=traffic(); O={}; need=lambda v,a=7: v/3.6*1.5+(v/3.6)**2/2/a
    for f in sorted(glob.glob(RES+'/look_*.jsonl')):
        n=os.path.basename(f)[5:-6]; D=dict(json.loads(l) for l in open(f) if l.endswith('\n'))
        if TINY: p,q_=[x for x in P_ if x[3] in D],[x for x in Q if x[3] in D]
        else: p,q_=P_,Q
        if not all(x[3] in D for x in p+q_): say(n,'is not complete, left out'); continue
        F=[]; near_=[]
        for _,s,_,k,G in q_:
            K=[]
            for q,*b in sorted(D[k],reverse=True):
                if any(iou(b,a)>.5 for a in K): continue
                K.append(b)
                if not any(iou(b,g)>.1 or on(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G): F.append(q)
        F=sorted(F,reverse=True); SEEN=collections.defaultdict(list)
        for _,s,d,k,b in p: SEEN[(s,d)].append(max([q for q,*x in D[k] if on(x,b)],default=0.))
        SC=sorted({s for s,_ in SEEN}); DI={s:sorted(d for q,d in SEEN if q==s) for s in SC}; o={}; g=np.random.default_rng(0)
        for nm,rate in(('strict',.01),('half',.02),('loose',.1)):
            i=int(rate*len(q_)); T=F[i] if len(F)>i else .02; o[nm]=dict(limit=round(T,3),one_look={d:round(100*float(np.mean([np.mean([x>T for x in SEEN[(s,d)]]) for s in SC if (s,d) in SEEN]))) for d in sorted({d for _,d in SEEN})})
            for v in(50,80,100,120):
                st=v/3.6/3; r={}
                for s in SC:
                    c=0
                    for _ in range(200 if TINY else 2000):
                        x=200-g.random()*st; last=False; got=0.
                        while x>0:
                            d=next((q for q in DI[s] if q>=x),None); hit=d is not None and SEEN[(s,d)][g.integers(len(SEEN[(s,d)]))]>T
                            if hit and last: got=x; break
                            last=hit; x-=st
                        c+=got>=need(v)
                    r[s]=round(100*c/(200 if TINY else 2000),1)
                o[nm][str(v)]=dict(mean=round(float(np.mean(list(r.values()))),1),by_recording=r)
        O[n]=o; say(f"  {n:6s} limit {o['strict']['limit']:.2f}  in time, strict: 80 km/h {o['strict']['80']['mean']:.0f}, 100 km/h {o['strict']['100']['mean']:.0f}, 120 km/h {o['strict']['120']['mean']:.0f};  loose: 100 km/h {o['loose']['100']['mean']:.0f}, 120 km/h {o['loose']['120']['mean']:.0f}")
    json.dump(O,open(RES+'/far.json.p','w'),indent=1); os.replace(RES+'/far.json.p',RES+'/far.json')
def rides(n):
    import torch; from ultralytics import YOLO; Z=zipfile.ZipFile(S+'/lynred/LYNRED_range_estimation_V2.zip'); N=sorted(k for k in Z.namelist() if k.startswith('range_dataset/8bits/vga/') and '/night/' in k and 'bike_no' in k and 'no_bike' not in k and k.endswith('.png') and int(k[-12:-4])%3==0); N=N[::900] if TINY else N; os.makedirs(RES+'/rides',exist_ok=True); f=f'{RES}/rides/look_{n}.jsonl'; have={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); m=YOLO(path(n)); d=0 if torch.cuda.is_available() else 'cpu'
    with open(f,'a') as o:
        for k in N:
            if k in have: continue
            r=m.predict(cv2.cvtColor(cv2.imdecode(np.frombuffer(Z.read(k),np.uint8),0),8),imgsz=(SIZE*4//5,SIZE),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([k,[[round(float(a),4),*[round(float(v),1) for v in x]] for a,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
    say(n,'has looked at the night rides')
if __name__=='__main__': a=sys.argv[1:]; os.makedirs(P,exist_ok=True); globals()[a[0]](*a[1:])
