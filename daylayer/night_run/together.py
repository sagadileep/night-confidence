"""usage: python together.py look | count. Rules: RULES_TOGETHER.md"""
import sys,os,re,json,glob,math,time,collections,zipfile; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import numpy as np; import teach_night as T; NAMES=('old','all1','all2','med1'); RES=os.environ['RES']; F=RES+'/sunset'
def sunset():
    R=zipfile.ZipFile(T.S+'/lynred/LYNRED_range_estimation_V2.zip'); J=json.load(R.open('range_dataset/metadata/labels.json')); nm={i['id']:i['file_name'] for i in J['images']}; L=collections.defaultdict(list)
    for a in J['annotations']:
        n=nm[a['image_id']]; m=re.match(r'vga/(\w+/\w+/sunset/\w+)/(\d+)m/',n)
        if m and int(m[2])<=200: x,y,w,h=a['bbox']; L[(m[1],int(m[2]))].append((n,[x,y,x+w,y+h]))
    P=[]
    for (s,d),v in sorted(L.items()): v=sorted(v); P+=[('p',s,d,*v[int(i)]) for i in np.linspace(0,len(v)-1,min(24,len(v)))]
    return R,P
def rd(f): return dict(json.loads(l) for l in open(f) if l.endswith('\n'))
def look():
    import cv2,torch; from ultralytics import YOLO; os.makedirs(F,exist_ok=True); R,P=sunset(); T.say(len(P),'pictures of',len({p[1] for p in P}),'sunset recordings')
    for n in NAMES:
        f=f'{F}/look_{n}.jsonl'; have=set(rd(f)) if os.path.exists(f) else set(); todo=[p for p in P if p[3] not in have]; m=YOLO({'old':T.OLD['old']}.get(n) or f'{RES}/private/{n}.pt'); d=0 if torch.cuda.is_available() else 'cpu'
        with open(f,'a') as o:
            for i,p in enumerate(todo):
                im=cv2.imdecode(np.frombuffer(R.read('range_dataset/8bits/'+p[3]),np.uint8),0); assert im.shape==(480,640)
                r=m.predict(cv2.cvtColor(im,8),imgsz=(768,960),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([p[3],[[round(float(q),4),*[round(float(v),1) for v in x]] for q,x in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
        T.say(n,'has looked at all pictures')
lo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(T.iou(x[1:],a[1:])<.5 for a in R): R.append(x)
    return R
def join(D,k):
    C=[]
    for n in NAMES:
        for x in slim(D[n][k]):
            m=max(((T.iou(x[1:],c['b']),i) for i,c in enumerate(C) if n not in c),default=(0,0))
            if m[0]>=.45: C[m[1]][n]=x[0]
            else: C.append({'b':x[1:],n:x[0]})
    return [[1/(1+math.exp(-sum(lo(c.get(n,.02)) for n in NAMES)/len(NAMES))),*c['b']] for c in C]
def count():
    _,P=sunset(); _,Q=T.traffic(); N={n:rd(f'{RES}/look_{n}.jsonl') for n in NAMES}; S={n:rd(f'{F}/look_{n}.jsonl') for n in NAMES}; M={n:(N[n],S[n]) for n in NAMES}; M['four']=({q[3]:join(N,q[3]) for q in Q},{p[3]:join(S,p[3]) for p in P}); O={}; need=lambda v,a=7: v/3.6*1.5+(v/3.6)**2/2/a
    for n,(A,B) in M.items():
        W=[]
        for _,s,_,k,G in Q:
            K=[]
            for q,*b in sorted(A[k],reverse=True):
                if any(T.iou(b,a)>.5 for a in K): continue
                K.append(b)
                if not any(T.iou(b,g)>.1 or T.on(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G): W.append((q,s))
        lim=lambda X,m,r: sorted(X,reverse=True)[int(r*m)] if len(X)>int(r*m) else .02
        SEEN=collections.defaultdict(list)
        for _,s,d,k,b in P: SEEN[(s,d)].append(max([q for q,*x in B[k] if T.on(x,b)],default=0.))
        SC=sorted({s for s,_ in SEEN}); DI={s:sorted(d for q,d in SEEN if q==s) for s in SC}; o={}; g=np.random.default_rng(0)
        for nm,r in(('strict',.01),('loose',.1)):
            t=lim([q for q,_ in W],len(Q),r); o[nm]=dict(limit=round(t,3))
            for v in(80,100,120):
                st=v/3.6/3; z={}
                for s in SC:
                    c=0
                    for _ in range(2000):
                        x=200-g.random()*st; last=False; got=0.
                        while x>0:
                            d=next((q for q in DI[s] if q>=x),None); hit=d is not None and SEEN[(s,d)][g.integers(len(SEEN[(s,d)]))]>t
                            if hit and last: got=x; break
                            last=hit; x-=st
                        c+=got>=need(v)
                    z[s]=round(c/20,1)
                o[nm][str(v)]=dict(mean=round(float(np.mean(list(z.values()))),1),by_recording=z)
        dr=collections.Counter(q[1] for q in Q); o['other drive, false in 100']={str(s):round(100*sum(q>lim([a for a,b in W if b!=s],len(Q)-dr[s],.01) for q,b in W if b==s)/dr[s],2) for s in dr}; O[n]=o
        T.say(f"{n:5s} strict: 80 km/h {o['strict']['80']['mean']:.0f}, 100 km/h {o['strict']['100']['mean']:.0f} {list(o['strict']['100']['by_recording'].values())}, 120 km/h {o['strict']['120']['mean']:.0f}; loose 100 km/h {o['loose']['100']['mean']:.0f}; other drive {o['other drive, false in 100']}")
    a,b=O['four']['strict']['100'],O['old']['strict']['100']; O['marks']=dict(m1=a['mean']>=b['mean']+(10 if b['mean']<=85 else 0),m2=all(a['by_recording'][s]>=b['by_recording'][s]-5 for s in b['by_recording']),m3=float(np.mean(list(O['four']['other drive, false in 100'].values())))<=2,goal90=a['mean']>=90); T.say('marks',O['marks']); json.dump(O,open(RES+'/together.json','w'),indent=1)
if __name__=='__main__': globals()[sys.argv[1]]()
