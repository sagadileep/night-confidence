"""usage: python teach_night.py unpack | train <all1|all2|med1> | look <name> | count | korea <name,name>. Rules: RULES.md"""
import sys,os,re,json,glob,time,shutil,zipfile,math,collections; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); P=B+'/people10'; RES=os.environ['RES']; HERE=os.environ['HERE']; S=HERE+'/..'; TINY=os.environ.get('TINY','')=='1'
import numpy as np,cv2
SIZE=320 if TINY else 960; ROUNDS,SHUT=(2,1) if TINY else (12,3); RAIN=S+'/people_run/start.pt'
OLD={'old':S+'/big_run/start.pt','rain':RAIN,'dec25':S+'/next_car/teach/round2.pt',**{n:f'{S}/people_run/results/private/{n}.pt' for n in('own1','own2','mix1','mix2')}}
def say(*a): print(*a,flush=True)
def path(n): return OLD.get(n) or f'{P}/{n}.pt'
def unpack():
    if os.path.exists(P+'/unpacked'): return say('pictures are ready')
    n={}
    for k,f in dict(ulm=[f'{HERE}/in/ulm_{i}.zip' for i in range(3)],rwth=[S+'/people_run/in/rwth.zip'],zut=[S+'/people_run/in/zut.zip']).items():
        n[k]=[]
        for q in f:
            with zipfile.ZipFile(q) as z: z.extractall(P); n[k]+=sorted(P+'/'+x for x in z.namelist() if x.startswith('images/'))
        say(k,len(n[k]),'pictures')
    if TINY: n={k:v[:4] for k,v in n.items()}
    open(P+'/all.txt','w').write('\n'.join(n['ulm']*2+n['rwth']+n['zut'])); open(P+'/v.txt','w').write('\n'.join(n['ulm'][::40])); open(P+'/unpacked','w').write('ok')
def train(n):
    import torch; from ultralytics import YOLO; import ultralytics.engine.trainer as E; done=f'{P}/{n}.pt'; med=n.startswith('med')
    if os.path.exists(done): return say(n,'is ready')
    card=torch.cuda.is_available(); E.check_amp=lambda m:True; card and torch.set_autocast_dtype('cuda',torch.bfloat16); start=HERE+'/yolov8m.pt' if med else RAIN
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
            else: m.train(data=y,epochs=ROUNDS,imgsz=SIZE,optimizer='AdamW',lr0=2e-4 if med else 1.19e-4,cos_lr=True,warmup_bias_lr=0.,close_mosaic=SHUT,patience=0,seed=int(n[-1]),hsv_h=0,hsv_s=0,hsv_v=.3,project=P+'/runs',name=n,exist_ok=True,cache=False,plots=False,val=False,verbose=False,**a)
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
def look(n):
    import torch; from ultralytics import YOLO; f=f'{RES}/look_{n}.jsonl'; have={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); R,P_=nights(); Z,Q=traffic(); L=P_+Q
    if TINY: L=P_[::300]+Q[::300]
    todo=[x for x in L if x[3] not in have]
    if not todo: return say(n,'has looked at all pictures')
    m=YOLO(path(n)); d=0 if torch.cuda.is_available() else 'cpu'; t=time.time()
    with open(f,'a') as o:
        for i,(w,s,_,k,b) in enumerate(todo):
            im=cv2.imdecode(np.frombuffer(R.read('range_dataset/8bits/'+k) if w=='p' else Z.read('detection_dataset/infrared/'+k),np.uint8),0); assert im.shape==(480,640)
            r=m.predict(cv2.cvtColor(im,8),imgsz=(SIZE*4//5,SIZE),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([k,[[round(float(q),4),*[round(float(v),1) for v in x]] for q,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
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
    h=lambda n:O[n]['strict']['100']; base={}
    for b,L in dict(old=['old'],rain=['rain'],dec25=['dec25'],mix=['mix1','mix2'],own=['own1','own2']).items():
        if all(n in O for n in L): base[b]=(float(np.mean([h(n)['mean'] for n in L])),{s:float(np.mean([h(n)['by_recording'][s] for n in L])) for s in h(L[0])['by_recording']})
    if base and 'all1' in O:
        b=max(base,key=lambda k:base[k][0]); A=[n for n in('all1','all2') if n in O]; m1=[h(n)['mean']-base[b][0]>=3 for n in A]; m2=[sum(h(n)['by_recording'][s]>=v for s,v in base[b][1].items())>=4 for n in A]; O['marks']=dict(best_so_far=b,its_value=round(base[b][0],1),tries=A,mark1=m1,mark2=m2,goal90=[h(n)['mean']>=90 for n in A])
        say(f"\nbest until now: {b} with {base[b][0]:.0f}. "+'; '.join(f"{n}: {h(n)['mean']:.0f}, 3 points more {'YES' if x else 'no'}, 4 of 6 recordings not worse {'YES' if y else 'no'}" for n,x,y in zip(A,m1,m2)))
    json.dump(O,open(RES+'/night.json.p','w'),indent=1); os.replace(RES+'/night.json.p',RES+'/night.json')
def korea(names):
    """extra: finds on the Korean heat pictures. At most 80 minutes of loading"""
    import torch,urllib.request as u,urllib.error,concurrent.futures as cf; from ultralytics import YOLO; J=json.load(open(HERE+'/korea.json')); K=P+'/korea'; t0=time.time(); keys=list(J)[:6] if TINY else list(J)
    def get(p):
        f=K+'/'+p
        if os.path.exists(f): return True
        os.makedirs(os.path.dirname(f),exist_ok=True)
        while time.time()-t0<4800:
            try: b=u.urlopen('https://huggingface.co/datasets/jeongyh98/DSERT-RoLL/resolve/main/'+p,timeout=60).read(); open(f+'.p','wb').write(b); os.replace(f+'.p',f); return True
            except urllib.error.HTTPError as e:
                if e.code==404: return False
                time.sleep(30)
            except Exception: time.sleep(10)
        return False
    with cf.ThreadPoolExecutor(4) as x: ok=list(x.map(get,[J[k] for k in keys]))
    say('Korean pictures here:',sum(ok),'of',len(ok))
    if sum(ok)<.98*len(ok): return say('too few, the next start goes on with them')
    d=0 if torch.cuda.is_available() else 'cpu'
    for n in names.split(','):
        f=f'{RES}/korea_{n}.json'
        if os.path.exists(f) or not os.path.exists(path(n)): continue
        m=YOLO(path(n)); O={}
        for k,q in zip(keys,ok): im=cv2.imread(K+'/'+J[k],0) if q else None; r=m.predict(cv2.cvtColor(im,8),imgsz=(SIZE*4//5,SIZE),conf=.02,classes=[0,1],device=d,verbose=False)[0] if im is not None else None; O[k]=[[round(float(a),3),int(c),*[round(float(v),1) for v in b]] for a,c,b in zip(r.boxes.conf,r.boxes.cls,r.boxes.xyxy)] if r is not None else []
        json.dump(O,open(f+'.p','w')); os.replace(f+'.p',f); say(n,'has looked at the Korean pictures')
if __name__=='__main__': a=sys.argv[1:]; os.makedirs(P,exist_ok=True); globals()[a[0]](*a[1:])
