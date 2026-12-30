"""usage: python stop_in_time.py <NightConfidence> <out> look part of | count       rules: RULES.md"""
import sys,os,re,json,glob,zipfile,collections,math; S,F,WHAT=sys.argv[1:4]; ARG=sys.argv
import numpy as np
FS,FP=1200.,439.; W,H=480,384
def nights():
    R=zipfile.ZipFile(S+'/lynred/LYNRED_range_estimation_V2.zip'); J=json.load(R.open('range_dataset/metadata/labels.json')); nm={i['id']:i['file_name'] for i in J['images']}; L=collections.defaultdict(list)
    for a in J['annotations']:
        n=nm[a['image_id']]; m=re.match(r'vga/(\w+/\w+/night/\w+)/(\d+)m/',n)
        if m and int(m[2])<=200: x,y,w,h=a['bbox']; L[(m[1],int(m[2]))].append((n,[x,y,x+w,y+h]))
    P=[]
    for (s,d),v in sorted(L.items()):
        v=sorted(v); P+=[('p',s,d,*v[int(i)]) for i in np.linspace(0,len(v)-1,min(24,len(v)))]
    return R,P
def traffic():
    Z=zipfile.ZipFile(S+'/lynred/LYNRED_multimodal_detection_V2.zip'); Q=[]
    for p in('test','train'):
        J=json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json')); A=collections.defaultdict(list)
        for a in J['annotations']:
            if a['category_id'] in(2,3,6): x,y,w,h=a['bbox']; A[a['image_id']].append((a['category_id'],[x,y,x+w,y+h]))
        Q+=[('t',i['sequence_id'],0,i['file_name'],A[i['id']]) for i in J['images'] if i['time_of_day']=='night']
    return Z,Q
if WHAT=='look':
    import cv2; cv2.setNumThreads(1); part,of=int(ARG[4]),int(ARG[5]); sys.argv=['x','old',S,S,F]; sys.path[:0]=[S+'/next_car/detectors',S+'/far_run/sharp']; from finds import prepare,boxes; from sharp_night import load
    net=load(S+'/next_car/detectors/old.onnx'); i=net.get_inputs()[0]; HH,WW=i.shape[2:]; R,P=nights(); Z,Q=traffic(); f=f'{F}/look_{part}.jsonl'; done={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); o=open(f,'a')
    if part==0: print('people pictures',len(P),'traffic pictures',len(Q),flush=True)
    for w,s,d,n,b in (P+Q)[part::of]:
        if n in done: continue
        im=cv2.imdecode(np.frombuffer(R.read('range_dataset/8bits/'+n) if w=='p' else Z.read('detection_dataset/infrared/'+n),np.uint8),0); assert im.shape==(480,640)
        x,g=prepare(cv2.cvtColor(im,8),HH,WW); r=dict(sharp=[q for q in boxes(net.run(None,{i.name:x})[0],g,[0])])
        k=FP/FS; nw,nh=round(640*k),round(480*k); a=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_AREA); ox,oy=(W-nw)//2,(H-nh)//2; a=cv2.copyMakeBorder(a,oy,H-nh-oy,ox,W-nw-ox,cv2.BORDER_REFLECT_101)
        x,g=prepare(cv2.cvtColor(a,8),HH,WW); r['present']=[[q,c,*[round(v,1) for v in((x0-ox)/k,(y0-oy)/k,(x1-ox)/k,(y1-oy)/k)]] for q,c,x0,y0,x1,y1 in boxes(net.run(None,{i.name:x})[0],g,[0]) if ox<=(x0+x1)/2<=ox+nw and oy<=(y0+y1)/2<=oy+nh]
        o.write(json.dumps([n,r])+'\n'); o.flush()
    print(part,'done'); sys.exit()
D={}; [D.update(json.loads(l) for l in open(f)) for f in glob.glob(F+'/look_*.jsonl')]; R,P=nights(); Z,Q=traffic(); assert all(x[3] in D for x in P+Q),'not all pictures were looked at'
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1]); return 0. if w<=0 or h<=0 else w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
def on(d,b,m): x,y=(d[0]+d[2])/2,(d[1]+d[3])/2; return b[0]-m<=x<=b[2]+m and b[1]-m<=y<=b[3]+m and .5<=(d[3]-d[1])/(b[3]-b[1])<=2
M=dict(sharp=4.,present=4.*FS/FP); false={c:[] for c in M}; traf={c:[] for c in M}
for _,s,_,n,G in Q:
    for c in M:
        K=[]; X=sorted([(q,b) for q,_,*b in D[n][c]],key=lambda x:-x[0])
        for q,b in X:
            if any(iou(b,a)>.5 for a in K): continue
            K.append(b)
            if not any(iou(b,g)>.1 or on(b,g,M[c]) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G): false[c].append((q,s))
def limit(c,rate): v=sorted((q for q,_ in false[c]),reverse=True); i=int(rate*len(Q)); return v[i] if len(v)>i else .02
SEEN=collections.defaultdict(list)
for _,s,d,n,b in P: SEEN[(s,d)].append({c:max([q for q,_,*x in D[n][c] if on(x,b,M[c])],default=0.) for c in M})
SC=sorted({s for s,_ in SEEN}); DI={s:sorted(d for q,d in SEEN if q==s) for s in SC}; need=lambda v,a: v/3.6*1.5+(v/3.6)**2/2/a; g=np.random.default_rng(0); O=dict(traffic_pictures=len(Q),people_pictures=len(P),recordings=SC); 
def drive(s,v,T,cams):
    step=v/3.6/3; out=[]
    for _ in range(2000):
        x=200-g.random()*step; last=False; got=0.
        while x>0:
            d=next((q for q in DI[s] if q>=x),None); hit=False
            if d is not None: k=SEEN[(s,d)][g.integers(len(SEEN[(s,d)]))]; hit=any(k[c]>T[c] for c in cams)
            if hit and last: got=x; break
            last=hit; x-=step
        out.append(got)
    return np.array(out)
for rate in(.01,.1):
    for name,cams in(('present',['present']),('sharp',['sharp']),('both',['present','sharp'])):
        T={c:limit(c,rate/len(cams)) for c in cams}; o={}; print(f'\n1 false in {round(1/rate)}: {name}, limits',{c:round(t,2) for c,t in T.items()})
        fnd={d:round(100*np.mean([np.mean([any(k[c]>T[c] for c in cams) for k in SEEN[(s,d)]]) for s in SC if (s,d) in SEEN])) for d in sorted({d for _,d in SEEN})}; print('  found in one look, by distance',fnd); o['one look']=fnd
        for v in(50,80,100,120):
            r={s:drive(s,v,T,cams) for s in SC}; dry={s:round(100*float((x>=need(v,7)).mean()),1) for s,x in r.items()}; wet={s:round(100*float((x>=need(v,5)).mean()),1) for s,x in r.items()}; o[v]=dict(needed=round(need(v,7)),dry=dry,mean=round(float(np.mean(list(dry.values()))),1),wet_mean=round(float(np.mean(list(wet.values()))),1),light_at_m={s:round(float(np.median(x))) for s,x in r.items()})
            print(f"  {v} km/h, {o[v]['needed']} m needed: in time {o[v]['mean']} (wet {o[v]['wet_mean']})",{s.replace('no_bike_no_obstruction_','').replace('no_dog_',''):(dry[s],o[v]['light_at_m'][s]) for s in SC})
        O[f'{name} 1 in {round(1/rate)}']=o
b,p=O['both 1 in 100'][100],O['present 1 in 100'][100]; O['marks']=dict(m1=b['mean']>=90,m2=min(b['dry'].values())>=75,m3=p['mean']<10); O['false finds per drive at the strict limit']={c:dict(collections.Counter(str(s) for q,s in false[c] if q>limit(c,.01))) for c in M}; print('\nmarks',O['marks'],O['false finds per drive at the strict limit']); json.dump(O,open(F+'/stop_in_time.json','w'),indent=1)
