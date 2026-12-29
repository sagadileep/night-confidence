"""usage: python teach_people.py unpack | train <own|mix> <seed> | finds <own|mix> <seed> | count
own: only pictures of the camera itself. mix: these twice, with the RWTH roadside set and the ZUT drives. Each from the same start (the rain detector), twice with different luck. Rules: RULES.md"""
import sys,os,json,glob,time,shutil,zipfile,math; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); P=B+'/people9'; RES=os.environ['RES']; IN=os.environ['HERE']+'/in'; CAR=os.environ['CAR']; TINY=os.environ.get('TINY','')=='1'; sys.path[:0]=[H]
import numpy as np,cv2
SIZE=320 if TINY else 960; ROUNDS=dict(own=24,mix=10) if not TINY else dict(own=2,mix=2); SHUT=dict(own=4,mix=2) if not TINY else dict(own=1,mix=1); SEEDS=(1,2); START=os.environ['HERE']+'/start.pt'
def say(*a): print(*a,flush=True)
def unpack():
    if os.path.exists(P+'/unpacked'): return say('pictures are ready')
    n={}
    for k in('ulm','rwth','zut'):
        with zipfile.ZipFile(f'{IN}/{k}.zip') as z: z.extractall(P); n[k]=sorted(P+'/'+x for x in z.namelist() if x.startswith('images/'))
    for q,L in dict(own=n['ulm'],mix=n['ulm']*2+n['rwth']+n['zut']).items():
        open(f'{P}/{q}.txt','w').write('\n'.join(L)); say(q,len(L),'pictures a round')
    open(P+'/v.txt','w').write('\n'.join(n['ulm'][::40])); open(P+'/unpacked','w').write('ok')
def train(arm,seed):
    import torch; from ultralytics import YOLO; import ultralytics.engine.trainer as E; n=f'{arm}{seed}'; done=f'{P}/{n}.pt'
    if os.path.exists(done): return say(n,'is ready')
    card=torch.cuda.is_available(); E.check_amp=lambda m:True; card and torch.set_autocast_dtype('cuda',torch.bfloat16)      # the calmer number format, no overflow
    y=f'{P}/{arm}.yaml'; names=YOLO(START).names; json.dump(dict(path=P,train=f'{arm}.txt',val='v.txt',names={int(k):v for k,v in names.items()}),open(y,'w')); last=f'{P}/runs/{n}/weights/last.pt'; go=False
    if os.path.exists(last):
        try: go=torch.load(last,map_location='cpu',weights_only=False).get('epoch',-1)>=0
        except Exception: go=False
        if not go: shutil.rmtree(f'{P}/runs/{n}',ignore_errors=True)
    c=dict(t=0,n=0)
    def begin(t): c['t']=c['t'] or time.time()
    def step(t):
        c['n']+=1; k=len(t.train_loader); q=t.loss_items; ok=all(math.isfinite(float(v)) for v in (q.values() if isinstance(q,dict) else q))
        if not ok: say('STOP: the error number is invalid in',n,'round',t.epoch+1); os._exit(3)
        if c['n']%(5 if TINY else 100)==0: i=(c['n']-1)%k+1; s=(time.time()-c['t'])/c['n']; say(f"{n} round {t.epoch+1} of {t.epochs}, {i}/{k}, loss {[round(float(v),3) for v in (t.tloss.values() if isinstance(t.tloss,dict) else t.tloss)]} {t.batch_size/s:.0f} pictures/s, about {((t.epochs-t.epoch)*k-i)*s/60:.0f} min left for this part")
    for b in((2,) if TINY else(6,4,2)):
        try:
            m=YOLO(last if go else START); m.add_callback('on_train_batch_start',begin); m.add_callback('on_train_batch_end',step); say(n,'goes on' if go else 'starts',f'({b} pictures at once)'); a=dict(batch=b,workers=0 if TINY else 2,device=0 if card else 'cpu')
            if go: m.train(resume=True,**a)
            else: m.train(data=y,epochs=ROUNDS[arm],imgsz=SIZE,optimizer='AdamW',lr0=1.19e-4,cos_lr=True,warmup_bias_lr=0.,close_mosaic=SHUT[arm],patience=0,seed=seed,hsv_h=0,hsv_s=0,hsv_v=.3,project=P+'/runs',name=n,exist_ok=True,cache=False,plots=False,val=False,verbose=False,**a)
            break
        except torch.OutOfMemoryError:
            m=None; torch.cuda.empty_cache(); c.update(t=0,n=0)
            if b==2: raise
            say('the card is too full, fewer pictures at once')
    k=torch.load(last,map_location='cpu',weights_only=False); w=(k.get('ema') or k['model']).float().state_dict(); bad=[q for q,v in w.items() if v.is_floating_point() and not torch.isfinite(v).all()]; assert not bad,f'the taught detector is damaged: {bad[:3]}'
    shutil.copyfile(last,done+'.p'); os.replace(done+'.p',done); os.makedirs(RES+'/private',exist_ok=True); shutil.copyfile(done,f'{RES}/private/{n}.pt'); say(n,'READY')
def world():
    from fog import Data,Geometry; A=Data(CAR+'/fog_night',CAR+'/found',CAR+'/test'); G=Geometry(*json.load(open(CAR+'/found/lens.json'))); q=json.load(open(IN+'/parts.json')); LE=[k for k in A.keys if A.when[k]=='learn']; BK=[k for k in LE if k in set(q['watch'])]; TE=[k for k in A.keys if A.when[k]!='learn']; assert not {k[:19] for k in TE}&{k[:19] for k in LE},'exam recordings among the learning ones'; return A,G,LE,BK,TE
def finds(arm,seed):
    import torch; from ultralytics import YOLO; A,G,LE,BK,TE=world(); K=BK+TE; n=f'{arm}{seed}'; f=f'{RES}/finds_{n}.jsonl'; K=K[:12]+TE[:12] if TINY else K
    have={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); todo=[k for k in K if k not in have]; m=YOLO(f'{P}/{n}.pt'); d=0 if torch.cuda.is_available() else 'cpu'; t=time.time()
    with open(f,'a') as o:
        for i,k in enumerate(todo):
            r=m.predict(cv2.cvtColor(A.thermal(k),cv2.COLOR_GRAY2BGR),imgsz=(SIZE*4//5,SIZE),conf=.02,iou=.7,classes=[0],device=d,verbose=False)[0]; o.write(json.dumps([k,[[round(float(q),3),0,*[round(float(v),1) for v in b]] for q,b in zip(r.boxes.conf,r.boxes.xyxy)]])+'\n')
            if i%500==499: say(f'  {n}: {i+1} of {len(todo)} pictures looked at, about {(time.time()-t)/(i+1)*(len(todo)-i-1)/60:.0f} min left')
    say(n,'has looked at all pictures')
BANDS=((15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(15,50),(60,100))
def count():
    from fog import iou,near,inside,TW,TH; A,G,LE,BK,TE=world(); T=G.side; g=np.random.default_rng(1); PP,NN={},{}
    N={f'{a}{s}':dict(json.loads(l) for l in open(f'{RES}/finds_{a}{s}.jsonl') if l.endswith('\n')) for a in('own','mix') for s in SEEDS}
    N['rain'],N['dec25']=A.D['rain'],A.D['new']
    if TINY: q=set.intersection(*[set(v) for v in N.values()]); BK,TE=[k for k in BK if k in q],[k for k in TE if k in q]
    for k in LE+TE: G.moment(A.vs(k)); p,n=A.labels(k); PP[k]=[(G.box(b,z),r,o) for b,z,r,o in p]; NN[k]=[G.box(b,z) for b,z in n]
    def slim(X):
        R=[]
        for x in sorted(X,key=lambda x:-x[0]):
            if all(iou(x[1],a[1])<.5 for a in R): R.append(x)
        return R
    def truth(k,b):
        v=max([near(b,q[0],T) for q in PP[k]],default=0); return 1 if v>=.3 else None if v>.1 or any(inside(b,[n[0]-T,n[1],n[2]+T,n[3]])>.5 for n in NN[k]) else 0
    good=lambda L:[(q,b) for q,c,*b in L if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW]
    tab={m:np.array(sorted(q for k in LE for q,b in slim(good(A.D[m][k])) if truth(k,b)==0)) for m in('old','rain')}
    pair={k:slim([(1/(1+10*((len(tab[m])-np.searchsorted(tab[m],q,'left'))+.5)/len(LE))+1e-4*q,b) for m in('old','rain') for q,b in good(A.D[m][k])]) for k in BK+TE}      # as until now, the two frozen detectors
    lo=lambda p: math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))
    def two(a,b):                                        # the two lucky numbers of one recipe together: as many detectors as the pair
        F={}
        for k in BK+TE:
            X,Y=slim(good(N[a][k])),slim(good(N[b][k])); u=set(); R=[]
            for q,x in X:
                m=max(((iou(x,y[1]),j) for j,y in enumerate(Y) if j not in u),default=(0,0)); v=.02
                if m[0]>=.45: u.add(m[1]); v=Y[m[1]][0]
                R.append((q,v,x))
            R+=[(.02,q,x) for j,(q,x) in enumerate(Y) if j not in u]; F[k]=slim([(1/(1+math.exp(-(lo(p)+lo(q))/2)),x) for p,q,x in R])
        return F
    M=dict(pair=pair,**{n:{k:slim(good(v[k])) for k in BK+TE} for n,v in N.items()},own_both=two('own1','own2'),mix_both=two('mix1','mix2'),dec25_rain=two('dec25','rain'),**{f'{a}{s}_rain':two(f'{a}{s}','rain') for a in('own','mix') for s in SEEDS})
    def found(FD,keys):
        P_,Q=[],[]
        for k in keys:
            X=sorted(FD[k],key=lambda x:-x[0]); L=PP[k]; used,ug,st=set(),set(),[0.]*len(L)
            for o,_,i,j in sorted(((near(x[1],q[0],T),x[0],i,j) for i,q in enumerate(L) for j,x in enumerate(X)),key=lambda t:(-t[0],-t[1])):
                if o<.3: break
                if i not in ug and j not in used: ug.add(i); used.add(j); st[i]=X[j][0]
            Q+=[x[0] for j,x in enumerate(X) if j not in used and truth(k,x[1])==0 and not any(iou(x[1],X[i][1])>.3 for i in range(j))]
            P_+=[(q[1],v,k) for q,v in zip(L,st) if q[0][0]>0 and q[0][2]<TW and q[0][1]>0 and q[0][3]<TH and q[1]<=130 and q[2]==0]
        i=int(.1*len(keys)); t=sorted(Q,reverse=True)[i] if len(Q)>i else 0.; return np.array([p[1]>t for p in P_]),np.array([p[0] for p in P_]),[p[2] for p in P_]
    O={}
    for part,keys in(('watch',BK),('exam',TE)):
        z={n:found(F,keys) for n,F in M.items()}; r,ks=z['pair'][1],z['pair'][2]; rec=sorted({k[:19] for k in ks}); ix={x:i for i,x in enumerate(rec)}; I=np.array([ix[k[:19]] for k in ks]); W=[np.bincount(g.integers(0,len(rec),len(rec)),minlength=len(rec)) for _ in range(2000)]; O[part]=dict(pictures=len(keys))
        for n in M:
            O[part][n]={}
            for a,b in BANDS:
                m=(r>=a)&(r<b)
                if not m.any(): continue
                d=(z[n][0]*1.-z['pair'][0])[m]; i=I[m]; v=[(d*w[i]).sum()/max(w[i].sum(),1)*100 for w in W]; e=(z[n][0]*1.-z['dec25_rain'][0])[m]; u=[(e*w[i]).sum()/max(w[i].sum(),1)*100 for w in W]; O[part][n][f'{a}-{b}']=[round(100*float(z[n][0][m].mean()),1),*[round(float(q),1) for q in(d.mean()*100,*np.percentile(v,[2.5,97.5]))],int(m.sum()),*[round(float(q),1) for q in(e.mean()*100,*np.percentile(u,[2.5,97.5]))]]      # found; against the pair; people; against the best joining we have
            O[part][n]['weather 60-100']={w:round(100*float(np.mean([y for y,q,k in zip(z[n][0],r,ks) if 60<=q<100 and A.when[k]==w])),1) for w in('learn','clear','light fog','dense fog','snow') if any(60<=q<100 and A.when[k]==w for q,k in zip(r,ks))}
        say(f'\n{part}: people found of 100, at 1 false find in 10 pictures (in brackets: change against now)')
        for n in M: say(f'  {n:10s}',' '.join(f"{b} m {O[part][n][b][0]:.0f} ({O[part][n][b][1]:+.1f})" for b in('15-30','30-50','60-100') if b in O[part][n]))
    sc=lambda n:np.mean([O['watch'][n][b][0] for b in('15-50','60-100') if b in O['watch'][n]]); take=max(('own','mix'),key=lambda a:np.mean([sc(f'{a}{s}_rain') for s in SEEDS])); X=O['exam']      # chosen on the watch part only
    try:
        T=[f'{take}{s}_rain' for s in SEEDS]; m1=all(X[f'{take}{s}']['60-100'][1]>=3 and X[f'{take}{s}']['60-100'][2]>0 and X[f'{take}{s}']['15-50'][1]>=0 for s in SEEDS); m2=all(X[n]['60-100'][5]>=3 and X[n]['60-100'][6]>0 and X[n]['15-50'][5]>=-1 for n in T); O.update(chosen=take,mark1=bool(m1),mark2=bool(m2))
        say(f"\nchosen on the watch part: {take}\n  mark 1, taught alone, 3 more than the live pair, both tries: {'REACHED' if m1 else 'not reached'}\n  mark 2, taught with rain, 3 more than the best we have (25 December with rain), both tries: {'REACHED' if m2 else 'not reached'}")
    except KeyError as e: say('too few people to judge',e); O.update(chosen=take)
    json.dump(O,open(RES+'/people.json.p','w'),indent=1); os.replace(RES+'/people.json.p',RES+'/people.json')
if __name__=='__main__':
    a=sys.argv[1:]; os.makedirs(P,exist_ok=True); dict(unpack=unpack,count=count).get(a[0],lambda:globals()[a[0]](a[1],int(a[2])))()
