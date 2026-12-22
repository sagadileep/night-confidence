"""How good is the temporary memory? People labelled all around the car; the memory only gets what a front camera would see.
Rules and numbers are those of the prototype (dv_hazard.py), not tuned on this data. Measurement noise like our stereo camera is added."""
import glob,json,os,sys,numpy as np,collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from safe import load
B=os.path.dirname(os.path.abspath(__file__))+'/d/pandaset/';PPL={'Pedestrian','Pedestrian with Object','Bicycle','Personal Mobility Device','Motorcycle','Motorized Scooter'}
FRONT,REAR,HALF=2.2,-3.1,1.05;W=1920;HZ=[.5,1.,2.,3.,4.];rng=np.random.default_rng(0)
def rot(q):
    w,x,y,z=(q[k] for k in 'wxyz');return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
class Mem:
    def __init__(s,z,t,ax):
        s.R0=ax;s.x=np.r_[ax.T@z,3.,0.];s.P=np.diag([4.,.3,9.,.5]);s.t=t
        s.x[2:]=0 if START0 else s.x[2:]
    def go(s,t):
        d=max(0,t-s.t);F=np.eye(4);F[0,2]=F[1,3]=d;s.x=F@s.x;s.P=F@s.P@F.T+np.diag([.05*d,.02*d,.8*d,.25*d]);s.t=t
    def see(s,z,t,dist):
        s.go(t);R=np.diag([(.35+.012*dist**2)**2,(.12+.012*dist)**2]);h=np.eye(2,4);G=s.P@h.T@np.linalg.inv(h@s.P@h.T+R);s.x=s.x+G@(s.R0.T@z-h@s.x);s.P=(np.eye(4)-G@h)@s.P
    def area(s,lost):
        l=max(0,lost-.6);return min(np.sqrt(s.P[0,0]),1.5)+min(1.2*l,9)+.9,min(np.sqrt(s.P[1,1]),.4)+min(.3*l,2)+.3
START0=False
PAR=dict(js=2.,vp=1.2,vb=4.,q=.15,tau=3.,r=.6,k=2.0,body=.4,grow=0.)
class Mem2:
    """no assumed direction or speed: only what was seen. Walkers and riders differ in how fast they can be. Unsure = bigger area."""
    def __init__(s,z,t,ax,bike=False):
        s.R0=ax;v=PAR['vb'] if bike else PAR['vp'];s.v=v;s.x=np.r_[ax.T@z,0.,0.];s.P=np.diag([1.,.3,v*v,v*v*(.4 if bike else 1)]);s.t=t;s.seen=t;s.fix=False
    def go(s,t,lost=False):
        if t-s.seen>.45 and not s.fix:      # just lost: if the measured speed is not clearly more than its own uncertainty, he is probably standing
            s.fix=True;v2=float(s.x[2:]@np.linalg.solve(s.P[2:,2:],s.x[2:]));s.x[2:]*=max(0.,1-PAR['js']/max(v2,1e-6))
        d=max(0,t-s.t);g=np.exp(-d/PAR['tau']) if t-s.seen>.5 else 1.;F=np.eye(4);F[0,2]=F[1,3]=d;F[2,2]=F[3,3]=g;q=PAR['q']*(2.5 if s.v>2 else 1);s.x=F@s.x;s.P=F@s.P@F.T+np.diag([q*d**3/3+.01*d,q*d**3/3+.01*d,q*d,q*d]);s.t=t
    def see(s,z,t,dist):
        s.go(t);s.seen=t;s.fix=False;R=np.diag([(PAR['r']*(.35+.012*dist**2))**2,(PAR['r']*(.12+.012*dist)*1.3)**2]);h=np.eye(2,4);G=s.P@h.T@np.linalg.inv(h@s.P@h.T+R);s.x=s.x+G@(s.R0.T@z-h@s.x);s.P=(np.eye(4)-G@h)@s.P
    def area(s,lost):return PAR['k']*np.sqrt(s.P[0,0])+PAR['body'],PAR['k']*np.sqrt(s.P[1,1])+PAR['body']
NEW=len(sys.argv)>1 and sys.argv[1]=='new';HALFSET=sys.argv[2] if len(sys.argv)>2 else 'all'
def when(m,lost,c,h,v):
    n=np.array([h[1],-h[0]]);p=m.R0@m.x[:2];u=m.R0@m.x[2:];d=p-c;w=u-v;sl,sn=m.area(lost);sl-=.9;sn-=.3
    for q in np.arange(0,8.01,.1):
        e=d+w*q
        if REAR-.9-min(.5*q*q,1.5*q)-sl<e@h<FRONT+.9+min(.5*q*q,1.5*q)+sl and abs(e@n)<HALF+.3+min(.6*q*q,1.5*q)+sn:return q
    return None
gap=lambda d,h:float(np.hypot(max(0,REAR-d@h,d@h-FRONT),max(0,abs(d@np.array([h[1],-h[0]]))-HALF)))
ev=[];seqs=sorted(os.listdir(B));used=0
seqs=seqs[0::2] if HALFSET=='dev' else seqs[1::2] if HALFSET=='test' else seqs
if len(sys.argv)>3:PAR.update(json.loads(sys.argv[3]))
for s in seqs:
    b=B+s+'/';f=sorted(glob.glob(b+'annotations/cuboids/*.gz'))
    try:K=json.load(open(b+'camera/front_camera/intrinsics.json'));PO=json.load(open(b+'camera/front_camera/poses.json'));T=np.array(json.load(open(b+'meta/timestamps.json')))
    except FileNotFoundError:continue
    if len(f)<80:continue
    used+=1;C=np.array([[p['position'][k] for k in 'xyz'] for p in PO]);R=[rot(p['heading']) for p in PO];Hd=np.array([r[:2,2]/np.linalg.norm(r[:2,2]) for r in R]);V=np.gradient(C[:,:2],T,axis=0);tr=collections.defaultdict(dict);lab={}
    for k,g in enumerate(f):
        d=load(g);d=d[d.label.isin(PPL)]
        for r in d.to_dict('records'):
            if r.get('cuboids.sensor_id',-1) not in(-1,0):continue
            if r['label'] in('Bicycle','Motorcycle','Motorized Scooter','Personal Mobility Device') and 'With' not in str(r.get('attributes.rider_status')).replace('Without','No'):continue
            tr[r['uuid']][k]=np.array([r['position.x'],r['position.y'],r['position.z']]);lab[r['uuid']]=r['label']
    for u,q in tr.items():
        vis={}
        for k,p in q.items():
            c=R[k].T@(p-C[k]);vis[k]=(c[2]>2 and 30<K['fx']*c[0]/c[2]+K['cx']<W-30,float(np.linalg.norm(p[:2]-C[k,:2])))
        ks=sorted(q);m=None;n=0;last=None
        for k in ks:
            inn,dist=vis[k]
            if inn and dist<25:
                if last is None or k-last>=4:
                    ax=np.stack([Hd[k],[Hd[k][1],-Hd[k][0]]],1);sg=np.array([.35+.012*dist**2,.12+.012*dist])*.6;z=q[k][:2]+ax@(rng.normal(size=2)*sg)
                    if m is None:m=Mem2(z,T[k],ax,lab[u] in('Bicycle','Motorcycle','Motorized Scooter')) if NEW else Mem(z,T[k],ax)
                    else:m.see(z,T[k],dist)
                    n+=1;last=k;lastz=z
            elif not inn and last is not None:
                if n>=4 and k-last<=6 and all(not vis[j][0] for j in ks if k<=j<k+5) and vis[k][1]<25:
                    e=dict(seq=s,label=lab[u],k=k,mv=float(np.linalg.norm(q[k][:2]-q[max(ks[0],k-10) if max(ks[0],k-10) in q else ks[0]][:2])/max(.1,T[k]-T[max(ks[0],k-10) if max(ks[0],k-10) in q else ks[0]])),d0=vis[k][1],own=float(np.linalg.norm(V[k])),h={});tl=T[last];dead=None;mind=9e9;late=None
                    for j in ks:
                        if j<k:continue
                        if any(vis[i][0] for i in ks if k<=i<=j):break
                        m.go(T[j]);lost=T[j]-tl;gt=q[j][:2]-C[j,:2];w=when(m,lost,C[j,:2],Hd[j],V[j]);L=(m.R0@m.x[:2]-C[j,:2])@Hd[j];G=gap(gt,Hd[j]);mind=min(mind,G)
                        ea=m.R0@m.x[:2]-C[j,:2];nn=np.array([Hd[j][1],-Hd[j][0]]);far=np.hypot(max(0,REAR-ea@Hd[j],ea@Hd[j]-FRONT),max(0,abs(ea@nn)-HALF))>2+(max(m.area(lost)) if NEW else -9)
                        if dead is None and lost>1.2 and w is None and L<REAR and far:dead=lost
                        if dead is not None and G<2:late=G
                        for a in HZ:
                            if a not in e['h'] and lost>=a:
                                er=m.R0.T@q[j][:2]-m.x[:2];al,an=m.area(lost);e['h'][a]=(float(np.hypot(*er)),float(np.linalg.norm(lastz-q[j][:2])),bool(abs(er[0])<al and abs(er[1])<an),G,float(np.pi*0+4*al*an))
                    e.update(near=mind,dead=dead,late=late)
                    if e['h']:ev.append(e)
                m=None;n=0;last=None
A_=[(e['h'][a][0],e['h'][a][1]) for e in ev for a in e['h']];mv=[(e['h'][a][0],e['h'][a][1]) for e in ev for a in e['h'] if a>=2 and e.get('mv',0)>.6]
print('drives',used,'| people the front camera lost while still nearby:',len(ev),collections.Counter(e['label'] for e in ev))
print('came within 2 m of the car after the camera lost them:',sum(e['near']<2 for e in ev),'| within 1 m:',sum(e['near']<1 for e in ev))
rs=np.random.default_rng(1)
for a in HZ:
    x=[(e['seq'],)+e['h'][a] for e in ev if a in e['h']]
    if len(x)<8:continue
    A=np.array([i[1:] for i in x],float);sq=np.array([i[0] for i in x]);us=np.unique(sq);bt=[]
    for _ in range(1000):
        i=np.concatenate([np.flatnonzero(sq==z) for z in rs.choice(us,len(us))]);bt.append((np.median(A[i,0]),A[i,2].mean()))
    q=np.percentile(bt,[2.5,97.5],0);print(f'{a:.1f} s after: n={len(x)} memory off by {np.median(A[:,0]):.2f} m [{q[0,0]:.2f}-{q[1,0]:.2f}] (90% under {np.percentile(A[:,0],90):.1f}) | keeping the last place: {np.median(A[:,1]):.2f} m | truly inside the marked area {100*A[:,2].mean():.0f}% [{100*q[0,1]:.0f}-{100*q[1,1]:.0f}] area {np.median(A[:,4]):.0f} m2')
print('memory deleted:',sum(e['dead'] is not None for e in ev),'| deleted although the person was within 2 m of the car afterwards:',sum(e['late'] is not None for e in ev))
for nm,f_ in(('standing',lambda e:e['mv']<=.6),('moving',lambda e:e['mv']>.6)):
    x=np.array([e['h'][2.][:3] for e in ev if 2. in e['h'] and f_(e)],float)
    if len(x)>3:print(f'  2 s after, {nm} people: n={len(x)} memory {np.median(x[:,0]):.2f} m, last place {np.median(x[:,1]):.2f} m, inside area {100*x[:,2].mean():.0f}%')
json.dump(ev,open(B+'../../memtest_'+('new' if NEW else 'old')+'_'+HALFSET+'.json','w'))
