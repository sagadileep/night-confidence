"""Does the temporary memory work with a real detector, on drives it has never seen?  Rules: PROTOCOL.md (fixed before the run).
Per drive: find people in the FRONT camera only, take their distance from the laser, follow them, and when the camera loses them
compare the memory's guess with the dataset's true position. The memory never sees the labels."""
import os,io,json,gzip,pickle,copy,threading,time,shutil,concurrent.futures as cf,numpy as np
URL='https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip'
HZ=[.5,1.,1.5,2.,3.];SIG=.2;FRONT,REAR,HALF=2.2,-3.1,1.05;W,H=1920,1080
PAR=dict(js=2.,vp=1.2,q=.15,tau=3.,r=.6,k=2.0,body=.4)          # exactly the settings of the San Francisco film
MIN_OBS,MAX_D,CONF,GAP=4,40.,.2,.65
# ---------- data
class _U(pickle.Unpickler):      # unofficial copy: only plain table types may be loaded
    def find_class(s,m,n):
        if m in('builtins','__builtin__') and n in('slice','set','frozenset','list','dict','tuple','int','float','str','bytearray','complex','range'):return super().find_class('builtins',n)
        if m.split('.')[0] in('pandas','numpy') and n not in('eval','read_pickle','exec','system','load','fromfile','memmap'):return super().find_class(m,n)
        if (m,n) in(('_codecs','encode'),('copyreg','_reconstructor'),('functools','partial')):return super().find_class(m,n)
        raise pickle.UnpicklingError(f'{m}.{n}')
load=lambda p:_U(io.BytesIO(gzip.open(p).read())).load()
_NAMES=None
def names():
    global _NAMES
    if _NAMES is None:
        import remotezip
        with remotezip.RemoteZip(URL) as z:_NAMES=[(i.filename,i.file_size) for i in z.infolist() if not i.is_dir()]
    return _NAMES
def halves():
    """practice and exam drives: every second one, as in the first memory test. 063 was used to build the film, so it can only be practice"""
    d=drives();ex=[x for x in d[1::2] if x!='063'];return sorted(set(d)-set(ex)),ex
def drives():return sorted({n.split('/')[1] for n,_ in names() if '/annotations/cuboids/' in n})
def fetch(seq,root,workers=8):
    import remotezip
    want=[(n,s) for n,s in names() if n.split('/')[1]==seq and ('/annotations/cuboids/' in n or '/camera/front_camera/' in n or '/lidar/' in n)];L=threading.local()
    def g(a):
        n,s=a;p=os.path.join(root,n)
        if os.path.exists(p) and os.path.getsize(p)==s:return
        for k in range(6):
            try:
                if not hasattr(L,'z'):L.z=remotezip.RemoteZip(URL)
                b=L.z.read(n);os.makedirs(os.path.dirname(p),exist_ok=True)
                with open(p+'.part','wb') as f:f.write(b)
                os.replace(p+'.part',p);return
            except Exception as e:L.__dict__.pop('z',None);err=e;time.sleep(min(2**k,20))
        raise RuntimeError(f'cannot download {n}: {err}')
    with cf.ThreadPoolExecutor(workers) as x:list(x.map(g,want))
    return os.path.join(root,'pandaset',seq)
def rot(q):
    w,x,y,z=(q[k] for k in 'wxyz');return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
class Drive:
    def __init__(s,d):
        s.d=d;c=d+'/camera/front_camera/';s.n=len([f for f in os.listdir(d+'/annotations/cuboids') if f.endswith('.gz')]);k=json.load(open(c+'intrinsics.json'));s.K=np.array([k['fx'],k['fy'],k['cx'],k['cy']]);s.T=np.array(json.load(open(c+'timestamps.json')))[:s.n];s.T=s.T-s.T[0];P=json.load(open(c+'poses.json'))[:s.n]
        s.C=np.array([[p['position'][a] for a in'xyz'] for p in P]);s.R=np.array([rot(p['heading']) for p in P]);h=s.R[:,:2,2];s.h=h/np.linalg.norm(h,axis=1,keepdims=True);s.V=np.gradient(s.C[:,:2],s.T,axis=0)
    def ego(s,t):
        t=np.clip(t,0,s.T[-1]);f=lambda a:np.array([np.interp(t,s.T,a[:,j]) for j in range(a.shape[1])]);h=f(s.h);return f(s.C[:,:2]),h/np.linalg.norm(h),f(s.V)
# ---------- detector (front camera) + laser distance
def detect(dr,model,device=None):
    import cv2
    from ultralytics.utils.ops import scale_masks
    lut=(255*(np.arange(256)/255.)**.55).astype(np.uint8);K=dr.K;out=[];lum=[]
    for f in range(dr.n):
        im=cv2.imread(f'{dr.d}/camera/front_camera/{f:02d}.jpg');m_=float(im.mean());lum.append(m_)
        x=cv2.LUT(cv2.bilateralFilter(im,7,22,5),lut) if m_<60 else im            # dark pictures are brightened for the detector, as in the film
        r=model.predict(x,imgsz=1920,conf=.12,classes=[0],verbose=False,device=device)[0];l=load(f'{dr.d}/lidar/{f:02d}.pkl.gz')[['x','y','z']].values;q=(l-dr.C[f])@dr.R[f];k=q[:,2]>1;l,q=l[k],q[k];u=K[0]*q[:,0]/q[:,2]+K[2];v=K[1]*q[:,1]/q[:,2]+K[3];k=(u>=0)&(u<W)&(v>=0)&(v<H);l,q,u,v=l[k],q[k],u[k].astype(int),v[k].astype(int);o=[]
        if r.masks is not None and len(r.boxes):
            ms=scale_masks(r.masks.data[None].float(),(H,W))[0].cpu().numpy()>.5
            for m,c,b in zip(ms,r.boxes.conf.tolist(),r.boxes.xyxy.tolist()):
                e=cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8)) if b[2]-b[0]>25 else m;i=e[v,u]>0
                if i.sum()<3:continue
                d=q[i,2];a=float(np.percentile(d,30));j=abs(d-a)<max(.8,.04*a);p=np.median(l[i][j],0);o.append(dict(cf=float(c),p=[round(float(z),3) for z in p],d=round(a,2),n=int(j.sum()),b=[int(z) for z in b]))
        out.append(o)
    return out,float(np.mean(lum))
# ---------- memory (same rules as the film)
class Mem:
    stereo=False
    def __init__(s,z,t,ax):
        v=PAR['vp'];s.R0=ax;s.x=np.r_[ax.T@z,0.,0.];s.P=np.diag([1.,.3,v*v,v*v]);s.t=t;s.seen=t;s.fix=False
    def go(s,t):
        if t-s.seen>.45 and not s.fix:s.fix=True;v2=float(s.x[2:]@np.linalg.solve(s.P[2:,2:],s.x[2:]));s.x[2:]*=max(0.,1-PAR['js']/max(v2,1e-6))
        d=max(0,t-s.t);g=np.exp(-d/PAR['tau']) if t-s.seen>.5 else 1.;F=np.eye(4);F[0,2]=F[1,3]=d;F[2,2]=F[3,3]=g;q=PAR['q'];s.x=F@s.x;s.P=F@s.P@F.T+np.diag([q*d**3/3+.01*d,q*d**3/3+.01*d,q*d,q*d]);s.t=t
    def see(s,z,t,dist):
        s.go(t);s.seen=t;s.fix=False;h=np.eye(2,4);e=s.R0.T@z-h@s.x
        if s.stereo:R=np.diag([(PAR['r']*(.35+.012*dist**2))**2,(PAR['r']*(.12+.012*dist)*1.3)**2])
        else:S=h@s.P@h.T+np.eye(2)*SIG**2;g=float(e@np.linalg.solve(S,e));R=np.eye(2)*SIG**2*max(1.,g/6.)**2
        G=s.P@h.T@np.linalg.inv(h@s.P@h.T+R);s.x=s.x+G@e;s.P=(np.eye(4)-G@h)@s.P
    def at(s,t):g=copy.deepcopy(s);g.go(t);return g
    pos=property(lambda s:s.R0@s.x[:2])
    def area(s):return PAR['k']*np.sqrt(s.P[0,0])+PAR['body'],PAR['k']*np.sqrt(s.P[1,1])+PAR['body']
class MemStereo(Mem):stereo=True
def when(m,c,h,v):
    n=np.array([h[1],-h[0]]);d=m.pos-c;w=m.R0@m.x[2:]-v;sl,sn=m.area();sl-=.9;sn-=.3
    for q in np.arange(0,8.01,.1):
        e=d+w*q
        if REAR-.9-min(.5*q*q,1.5*q)-sl<e@h<FRONT+.9+min(.5*q*q,1.5*q)+sl and abs(e@n)<HALF+.3+min(.6*q*q,1.5*q)+sn:return float(q)
    return None
def tracks(dr,DET,cls=Mem):
    tr=[]
    for f,o in enumerate(DET):
        h=dr.h[f];ax=np.stack([h,[h[1],-h[0]]],1);D=[(k,q,np.array(q['p'])) for k,q in enumerate(o) if q['cf']>CONF and q['d']<MAX_D];cost=[]
        for i,t in enumerate(tr):
            if dr.T[f]-t['m'].seen>GAP:continue
            p=t['m'].at(dr.T[f]).pos
            for j,(k,q,z) in enumerate(D):
                d=ax.T@(z[:2]-p);g=np.hypot(d[0]/(.8+.03*q['d']),d[1]/(.45+.012*q['d']))
                if g<2.2:cost.append((g,i,j))
        ui,uj=set(),set()
        for g,i,j in sorted(cost):
            if i in ui or j in uj:continue
            ui.add(i);uj.add(j);k,q,z=D[j];tr[i]['m'].see(z[:2],dr.T[f],q['d']);tr[i]['obs'].append((f,k))
        for j,(k,q,z) in enumerate(D):
            if j not in uj:tr.append(dict(m=cls(z[:2],dr.T[f],ax),obs=[(f,k)]))
    return [t for t in tr if len(t['obs'])>=MIN_OBS]
# ---------- truth
def people(dr):
    """labelled people; the two labels of one person (one per laser scanner) are joined; positions are never extended beyond a label"""
    par={}
    def root(u):
        while par.get(u,u)!=u:u=par[u]
        return u
    C=[load(f'{dr.d}/annotations/cuboids/{f:02d}.pkl.gz') for f in range(dr.n)];acc={};lab={}
    for c in C:
        c=c[c.label.str.contains('Pedestrian|Bicycl|Scooter|Personal|Motorcycle')]
        for u,v in c[['uuid','cuboids.sibling_id']].values:
            par.setdefault(u,u)
            if isinstance(v,str) and len(v)>8:par.setdefault(v,v);par[root(v)]=root(u)
    for f,c in enumerate(C):
        c=c[c.label.str.contains('Pedestrian|Bicycl|Scooter|Personal|Motorcycle')]
        r=c['attributes.rider_status'].astype(str) if 'attributes.rider_status' in c else None
        if r is not None:c=c[c.label.str.contains('Pedestrian')|r.str.contains('With Rider')]
        for u,l,x,y,z in c[['uuid','label','position.x','position.y','position.z']].values:acc.setdefault(root(u),{}).setdefault(f,[]).append((x,y,z));lab[root(u)]=l
    return {u:{f:np.mean(v,0) for f,v in q.items()} for u,q in acc.items()},lab
def tru(q,T,t):
    k=sorted(q);i=np.searchsorted(T[k],t)
    if t<T[k[0]]-1e-3 or t>T[k[-1]]+1e-3:return None
    a,b=k[max(0,i-1)],k[min(i,len(k)-1)]
    if b-a>3:return None
    return np.array([np.interp(t,T[k],[q[f][j] for f in k]) for j in range(3)])
def inpic(dr,f,p,mar=0):
    c=dr.R[f].T@(p-dr.C[f])
    return bool(c[2]>1 and mar<=dr.K[0]*c[0]/c[2]+dr.K[2]<W-mar)
gap=lambda d,h:float(np.hypot(max(0,REAR-d@h,d@h-FRONT),max(0,abs(d@np.array([h[1],-h[0]]))-HALF)))
def evaluate(dr,DET,lum,seq,follow=None,ppl=None):
    T=dr.T;pos,lab=ppl or people(dr);tr=(follow or tracks)(dr,DET);seenby={};ev=[];un=0
    for i,t in enumerate(tr):
        sc={u:np.median([np.linalg.norm(np.array(DET[f][k]['p'][:2])-q[f][:2]) if f in q else 9. for f,k in t['obs']]) for u,q in pos.items()};t['u']=min(sc,key=sc.get) if sc else None
        if t['u'] is None or sc[t['u']]>1.2:t['u']=None;un+=1;continue
        t['match']=float(sc[t['u']]);[seenby.setdefault(t['u'],set()).add(f) for f,_ in t['obs']]
    for i,t in enumerate(tr):
        if t['u'] is None:continue
        q=pos[t['u']];fl,kl=t['obs'][-1];tl=T[fl];z=np.array([DET[f][k]['p'][:2] for f,k in t['obs']]);ts=np.array([T[f] for f,_ in t['obs']]);p0=tru(q,T,tl)
        if p0 is None or np.linalg.norm(p0[:2]-dr.C[fl,:2])>30:continue
        again=min([T[f] for f in seenby[t['u']] if f>fl],default=1e9);old=None
        ax=t['m'].R0;s=MemStereo(z[0],ts[0],ax);[s.see(a,b,DET[f][k]['d']) for a,b,(f,k) in zip(z[1:],ts[1:],t['obs'][1:])];w=ts>=tl-1.0
        A=np.c_[np.ones(w.sum()),ts[w]-tl];co=np.linalg.lstsq(A,z[w],rcond=None)[0] if w.sum()>=3 and np.ptp(ts[w])>.15 else np.array([z[-1],[0,0]]);v0=(tru(q,T,tl)-tru(q,T,max(tl-1,T[min(q)])))[:2] if tl-T[min(q)]>.3 and tru(q,T,max(tl-1,T[min(q)])) is not None else None
        e=dict(seq=seq,person=t['u'][:8],label=lab[t['u']],t=round(float(tl),2),n=len(t['obs']),match=round(t['match'],3),dist=round(float(np.linalg.norm(p0[:2]-dr.C[fl,:2])),1),speed=None if v0 is None else round(float(np.linalg.norm(v0)/min(1,tl-T[min(q)])),2),own=round(float(np.linalg.norm(dr.V[fl])),1),h={});dead=None;near=9e9;unsafe=None
        for h_ in HZ:
            g=tl+h_
            if g>=again-1e-6:break
            p=tru(q,T,g)
            if p is None:break
            m=t['m'].at(g);d=m.R0.T@(p[:2]-m.pos);al,an=m.area();o=s.at(g);f=int(np.argmin(abs(T-g)));do=o.R0.T@(p[:2]-o.pos);oa=o.area();c,hh,_=dr.ego(g)
            e['h'][str(h_)]=dict(mem=round(float(np.hypot(*d)),3),last=round(float(np.linalg.norm(p[:2]-z[-1])),3),straight=round(float(np.linalg.norm(p[:2]-(co[0]+co[1]*h_))),3),stereo=round(float(np.linalg.norm(p[:2]-o.pos)),3),inside=bool(abs(d[0])<al and abs(d[1])<an),inside_stereo=bool(abs(do[0])<oa[0] and abs(do[1])<oa[1]),area=round(float(4*al*an),1),left=not inpic(dr,f,p),car=round(gap(p[:2]-c,hh),2))
        for g in np.arange(tl+.05,min(T[-1],again-1e-6),.05):
            m=t['m'].at(g);c,hh,v=dr.ego(g);lost=g-tl;p=tru(q,T,g);G=None if p is None else gap(p[:2]-c,hh)
            if G is not None:near=min(near,G)
            if dead is None and lost>1.2 and when(m,c,hh,v) is None:
                a=m.pos-c;L=a@hh;S=a@np.array([hh[1],-hh[0]])
                if L<REAR and np.hypot(max(0,REAR-L),max(0,abs(S)-HALF))>2+max(m.area()):dead=round(float(lost),2)
            if dead is not None and G is not None and G<2:unsafe=min(unsafe or 9e9,G)
        e.update(deleted=dead,nearest=None if near>1e8 else round(near,2),unsafe=unsafe);ev.append(e)
    # how many people did the system miss completely? everybody labelled who left the front picture within 25 m
    cov=[]
    for u,q in pos.items():
        k=sorted(q);v={f:inpic(dr,f,q[f],30) for f in k}
        for a,b in zip(k,k[1:]):
            if v[a] and not v[b] and b-a<=2 and all(not v[f] for f in k if b<=f<b+5) and np.linalg.norm(q[b][:2]-dr.C[b,:2])<25 and sum(v[f] for f in k if a-15<=f<=a)>=6:
                cov.append(dict(seq=seq,person=u[:8],label=lab[u],dist=round(float(np.linalg.norm(q[b][:2]-dr.C[b,:2])),1),remembered=any(t['u']==u and -.2<=T[b]-T[t['obs'][-1][0]]<=1. for t in tr)))
    return dict(seq=seq,lum=round(lum,1),night=lum<60,frames=dr.n,labelled=len(pos),tracks=len(tr),unmatched=un,events=ev,coverage=cov)
# ---------- numbers
def summary(res,B=2000,seed=1,also=lambda r,e:True):
    rg=np.random.default_rng(seed);out={}
    for grp,keep in(('main: left the picture',lambda x:x['left']),('still in the picture but not found',lambda x:not x['left']),('all',lambda x:True)):
        out[grp]={}
        for h in map(str,HZ):
            R=[(r['seq'],e['h'][h]) for r in res for e in r['events'] if h in e['h'] and e['n']>=4 and keep(e['h'][h]) and also(r,e)]
            if len(R)<5:out[grp][h]=dict(n=len(R));continue
            sq=np.array([a for a,_ in R]);u=np.unique(sq);ix=[np.flatnonzero(sq==a) for a in u];X={k:np.array([b[k] for _,b in R],float) for k in('mem','last','straight','stereo','inside','inside_stereo','area')}
            f=lambda i:np.array([np.median(X['mem'][i]),np.median(X['last'][i]),np.median(X['straight'][i]),np.median(X['stereo'][i]),X['inside'][i].mean(),X['inside_stereo'][i].mean(),np.median(X['mem'][i]-X['last'][i]),np.median(X['mem'][i]-X['straight'][i]),np.percentile(X['mem'][i],90),np.percentile(X['last'][i],90),np.median(X['area'][i])])
            b=np.array([f(np.concatenate([ix[j] for j in rg.integers(0,len(u),len(u))])) for _ in range(B)]);c=np.percentile(b,[2.5,97.5],0);v=f(np.arange(len(R)));out[grp][h]=dict(n=len(R),drives=len(u),**{k:[round(float(a),3) for a in(v[j],c[0,j],c[1,j])] for j,k in enumerate(('mem','last','straight','stereo','inside','inside_stereo','mem_minus_last','mem_minus_straight','mem_p90','last_p90','area'))})
    E=[e for r in res for e in r['events']];C=[c for r in res for c in r['coverage']]
    out['safety']=dict(lost_people=len(E),came_within_2m=sum((e['nearest'] or 9e9)<2 for e in E),deleted=sum(e['deleted'] is not None for e in E),deleted_but_then_within_2m=sum(e['unsafe'] is not None for e in E))
    out['coverage']=dict(left_picture_within_25m=len(C),remembered=sum(c['remembered'] for c in C),drives=len({c['seq'] for c in C}))
    out['tracks']=dict(tracks=sum(r['tracks'] for r in res),not_matched_to_one_person=sum(r['unmatched'] for r in res),drives=len(res),night_drives=sum(r['night'] for r in res));return out
def show(name,s):
    print(f"\n=== {name}: {s['tracks']['drives']} drives ({s['tracks']['night_drives']} dark)")
    for g in('main: left the picture','still in the picture but not found'):
        print(g)
        for h,v in s[g].items():
            if 'mem' not in v:print(f'  {h} s: only {v["n"]} people');continue
            print(f"  {h} s: {v['n']} people, {v['drives']} drives | memory {v['mem'][0]:.2f} m [{v['mem'][1]:.2f}-{v['mem'][2]:.2f}] | last place {v['last'][0]:.2f} | straight on {v['straight'][0]:.2f} | difference to last place {v['mem_minus_last'][0]:+.2f} [{v['mem_minus_last'][1]:+.2f} to {v['mem_minus_last'][2]:+.2f}] | inside area {100*v['inside'][0]:.0f}% [{100*v['inside'][1]:.0f}-{100*v['inside'][2]:.0f}], {v['area'][0]:.0f} m2")
    print('people who left the picture within 25 m:',s['coverage'],'\nsafety:',s['safety'],'\ntracks:',s['tracks'])
def run_all(todo,out,root,model,device=None,on_drive=lambda s:None,keep=False):
    """finds the people in every drive; the next drive is downloaded while the current one is computed. Exam drives are only stored, never scored here"""
    os.makedirs(out+'/drives',exist_ok=True);ex=set(halves()[1]);todo=[s for s in todo if not os.path.exists(f'{out}/drives/{s}.json')]
    with cf.ThreadPoolExecutor(1) as x:
        F=x.submit(fetch,todo[0],root) if todo else None
        for i,s in enumerate(todo):
            t=time.time();d=F.result();F=x.submit(fetch,todo[i+1],root) if i+1<len(todo) else None;dr=Drive(d);det,lum=detect(dr,model,device)
            with open(f'{out}/drives/{s}.json.part','w') as f:json.dump(dict(seq=s,lum=round(lum,1),frames=dr.n,exam=s in ex,detections=det),f)
            os.replace(f'{out}/drives/{s}.json.part',f'{out}/drives/{s}.json');say=f"{sum(map(len,det))} sightings of people" if s not in ex else 'exam drive, sealed'
            print(f"{i+1}/{len(todo)} drive {s}: {'dark' if lum<60 else 'day '} {say} | {time.time()-t:.0f} s",flush=True)
            if not keep and os.path.realpath(d).startswith(os.path.realpath(root)+os.sep):shutil.rmtree(d)
            on_drive(s)
def score(out,root,which,follow=None):
    """compare with the true positions; needs only labels and camera positions, not the pictures"""
    res=[]
    for s in which:
        r=json.load(open(f'{out}/drives/{s}.json'));res.append(evaluate(Drive(f'{root}/pandaset/{s}'),r['detections'],r['lum'],s,follow))
    return res
def fetch_labels(seqs,root):
    import remotezip
    L=threading.local();want=[n for n,_ in names() if n.split('/')[1] in set(seqs) and ('/annotations/cuboids/' in n or ('/camera/front_camera/' in n and n.endswith('.json')))]
    def g(n):
        p=os.path.join(root,n)
        if os.path.exists(p):return
        for k in range(6):
            try:
                if not hasattr(L,'z'):L.z=remotezip.RemoteZip(URL)
                b=L.z.read(n);os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').write(b);return
            except Exception as e:L.__dict__.pop('z',None);err=e;time.sleep(min(2**k,20))
        raise RuntimeError(f'cannot download {n}: {err}')
    with cf.ThreadPoolExecutor(3) as x:list(x.map(g,want))      # few at a time: the site blocks too many requests
