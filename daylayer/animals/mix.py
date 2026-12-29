"""teaching pictures, new ones every time: real animals from New Zealand (whole and cut out), outlines, drones, real roads without animals"""
import os,sys,json,glob,numpy as np,cv2; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from compose import *; from see3 import three
BIG={'deer','sheep','dog','goat','wallaby','pig'}; SMALL={'cat','leporidae','rabbit','hare','possum','hedgehog','mustelid','stoat','ferret'}; GOOD=BIG|SMALL; HIDE={'?','unidentified','poor tracking','other','bird','kiwi','rodent','mouse','rat','insect','penguin','duck','black swan','pukeko','north island brown kiwi','little spotted kiwi','lizard','chicken'}
TALL=dict(deer=(.8,1.5),sheep=(.6,.95),dog=(.35,.75),goat=(.6,.95),wallaby=(.5,.9),cat=(.25,.35),leporidae=(.2,.35),possum=(.25,.35),hedgehog=(.12,.2),human=(1.5,1.9),boar=(.55,1.),fox=(.33,.45))
SIZE=dict(horse=(1.3,1.8),cow=(1.1,1.5),sheep=(.6,.95),dog=(.35,.8),bear=(.6,1.1),zebra=(1.,1.5),wild_boar=(.6,1.),collared_peccary=(.5,.9),mouflon=(.7,1.)); DEER=(.8,1.6)
SOLID,PALE=float(os.environ.get('SOLID','.55')),float(os.environ.get('PALE','.35'))      # how many of the set-in animals are 3D models, how many pictures are pale
SIZE3=dict(deer=(.85,1.7),deer_a=(1.2,2.3),cow=(1.1,1.6),horse=(1.3,1.9),sheep=(.6,1.),goat=(.6,1.),boar=(.55,1.05),dog=(.3,.85),cat=(.22,.4),rabbit=(.18,.4)); P3=dict(deer=.36,deer_a=.14,boar=.14,cow=.08,horse=.07,sheep=.05,goat=.05,dog=.07,cat=.02,rabbit=.02)
def tight(a,b):
    """the warm shape inside a tracked box. -> box, soft outline, warmth 0-1, how warm; or None"""
    h,w=a.shape; x0,y0,x1,y1=[int(v) for v in b]; x0,y0,x1,y1=max(x0-2,0),max(y0-2,0),min(x1+2,w),min(y1+2,h)
    if x1-x0<4 or y1-y0<4: return None
    e0=[max(int(b[0]),0),max(int(b[1]),0),min(int(b[2]),w),min(int(b[3]),h)]; big=y1-y0>30
    X0,Y0,X1,Y1=max(x0-6,0),max(y0-6,0),min(x1+6,w),min(y1+6,h); r=a[Y0:Y1,X0:X1].astype(np.float32); p=a[y0:y1,x0:x1].astype(np.float32); ring=np.ones(r.shape,bool); ring[y0-Y0+1:y1-Y0-1,x0-X0+1:x1-X0-1]=False; v=r[ring]
    if v.size<8: return None
    bg=float(np.median(v)) if not big else float(np.percentile(np.r_[v,p.ravel()],15)); sd=1.48*float(np.median(abs(v-bg)))+.5; top=float(np.percentile(p,97))-bg
    if top<max(4*sd,6): return None
    m=(cv2.GaussianBlur(p,(3,3),0)-bg>(.18 if big else .33)*top).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    if n<2: return None
    keep=[i for i in range(1,n) if s[i,4]>=(6 if big else max(3,.15*s[1:,4].max()))]; m=np.isin(l,keep); y,x=np.where(m); e=[x0+x.min(),y0+y.min(),x0+x.max()+1,y0+y.max()+1]
    if e[2]-e[0]<2 or e[3]-e[1]<2: return None
    k=np.s_[y.min():y.max()+1,x.min():x.max()+1]; return e,np.clip((p[k]-bg)/top,0,1)*m[k],np.clip((p[k]-bg)/top,.05,1.15),top,m[k]
class Real:
    """the New Zealand pictures, cleaned: known animals keep their box, every other warm spot nobody named is wiped away"""
    def __init__(s,folder,parts=('teach',),clean=None):
        s.P,s.N,s.cut,s.man=[],[],[],[]; skip=set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'too_alike.json'))))
        for f in sorted(glob.glob(folder+'/nz*.npz')):
            z=np.load(f); F,J=z['F'],json.load(open(f[:-3]+'json'))
            for a,j in zip(F,J):
                if j['part'] not in parts or int(j['id']) in skip: continue
                a=a.astype(np.float32); B=[]; H=[b for b in (clean or {}).get(f"{j['id']}_{j['frame']}",[])]; ani=j['label'] in GOOD
                for g,*b in j['boxes']:
                    if g in GOOD:
                        t=tight(a,b)
                        if t is None: H.append(b); continue
                        B.append(t[0]); e=t[0]
                        if e[0]>1 and e[1]>1 and e[2]<157 and e[3]<117 and e[3]-e[1]>=7 and t[3]>25: s.cut.append((g,t[2],t[4].astype(np.float32),e[3]-e[1]))
                    elif g in HIDE: H.append(b)
                    elif g=='human':
                        t=tight(a,b)
                        if t and t[0][3]-t[0][1]>=9 and t[3]>25 and t[0][1]>1 and t[0][3]<117 and t[0][0]>1 and t[0][2]<157: s.man.append(('human',t[2],t[4].astype(np.float32),t[0][3]-t[0][1]))
                a=s.wipe(a,B,H,ani); (s.P if B else s.N).append((a.astype(np.uint16),B,j['label']))
        s.by={}
        for i,q in enumerate(s.P): s.by.setdefault(q[2],[]).append(i)
        s.car=[]; f=os.environ.get('CAR','')
        if f and os.path.exists(f):                     # real deer filmed from a car (RULES6.md, teaching day only): whole pictures, and cut out for our own roads
            z=np.load(f); e=np.cumsum(z['n']); b_=z['b']; s.car={}
            for i,k,(q,B) in zip(e,z['n'],json.loads(str(z['J']))):
                s.car.setdefault(q,[]).append((b_[i-k:i],[c[1:] for c in B]))
                if q=='bridge' or not B: continue
                a=cv2.imdecode(b_[i-k:i],0); h,w=a.shape; u=max(1,h/192); a=cv2.resize(a,(round(w/u),round(h/u)),interpolation=cv2.INTER_AREA) if u>1 else a; B=[(c[0],*(v/u for v in c[1:])) for c in B]; h,w=a.shape
                for g_,*b in B:
                    t=tight(a.astype(np.float32),b)
                    if t and b[0]>1 and b[1]>1 and b[2]<w-1 and b[3]<h-1 and 9<=t[0][3]-t[0][1] and t[3]>25 and sum(max(0,min(b[2],c[3])-max(b[0],c[1]))*max(0,min(b[3],c[4])-max(b[1],c[2]))>0 for c in B)==1: s.cut.append((g_,t[2],t[4].astype(np.float32),t[0][3]-t[0][1]))
        s.cb={}
        for i,q in enumerate(s.cut): s.cb.setdefault(q[0],[]).append(i)
    @staticmethod
    def wipe(a,B,H,ani):
        m=np.zeros(a.shape,np.uint8)
        for x0,y0,x1,y1 in H: m[max(int(y0)-1,0):int(y1)+1,max(int(x0)-1,0):int(x1)+1]=1
        if ani and B:                                   # sheep and deer come in herds, but only the moving ones have a box
            bg=cv2.medianBlur(np.clip(a-a.min(),0,65535).astype(np.uint16),5).astype(np.float32)+a.min(); bg=cv2.blur(bg,(25,25)); d=a-bg; t=min(np.percentile(a[y0:y1,x0:x1]-bg[y0:y1,x0:x1],90) for x0,y0,x1,y1 in B); h=(d>.45*max(t,10)).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(h)
            for i in range(1,n):
                x,y,w,k,c=s[i]
                if c<3 or c>900 or w>60: continue
                if any(x<b[2]+1 and b[0]-1<x+w and y<b[3]+1 and b[1]-1<y+k for b in B): continue
                m[max(y-2,0):y+k+2,max(x-2,0):x+w+2]=1
        for x0,y0,x1,y1 in B: m[y0:y1,x0:x1]=0
        if m.any():
            f=a.copy(); w=1-m.astype(np.float32); k=(13,13); f=cv2.blur(a*w,k)/np.maximum(cv2.blur(w,k),.02); g=np.random.default_rng(int(a.sum())%99991); f=np.where(cv2.blur(w,k)>.02,f,np.median(a)); a=np.where(m>0,f+g.normal(0,1.5,a.shape),a)
        return a
PAINT=os.environ.get('PAINT','')=='1'; FARRUN=os.environ.get('FARRUN','')=='1'      # the far run: new roads, small animals far away, and the middle of the picture twice as large (RULES7.md)
ZOOM=.25 if FARRUN else 0.
class Mix:
    def __init__(s,real,shapes,roads,drone,extra,seed,solid=None):
        s.S=solid; s.S3={} if solid is None else {k:np.flatnonzero(solid['K']=='3d_'+k) for k in P3}; s.E3=None if solid is None else np.r_[0,np.cumsum(solid['n'].ravel())]
        s.r,s.g=real,np.random.default_rng(seed); s.hard=[]; s.new_=[]; s.hard4=[]; s.roads,s.drone,s.extra=roads,drone,extra; Z=shapes; s.M,s.G,s.K=Z['M'],Z['G'],Z['K']; s.per=np.flatnonzero(s.K=='person'); a=np.flatnonzero(s.K!='person'); K=s.K; s.fam=dict(deer=[i for i in a if 'eer' in K[i]],boar=[i for i in a if K[i] in('wild_boar','collared_peccary','bear')],rest=[i for i in a if K[i] in('horse','cow','sheep','dog','zebra','mouflon')])
    def solid(s,k):
        """one of the 3D animals: how warm each place is (0-1.2) and its outline"""
        g=s.g; i=s.S3[k][g.integers(len(s.S3[k]))]; b,e=s.S['b'],s.E3; A=cv2.imdecode(b[e[2*i]:e[2*i+1]],0).astype(np.float32)/255; G=cv2.imdecode(b[e[2*i+1]:e[2*i+2]],0).astype(np.float32)/255; lo=g.uniform(.05,.75); return np.clip(lo+(g.uniform(.95,1.2)-lo)*G**g.uniform(.7,1.6),.03,1.2),A
    def shade(s,im,poly,c,blur):
        g=s.g; x,y=poly.min(0)-6,poly.max(0)+6; x0,y0,x1,y1=[int(v) for v in(max(x[0],0),max(x[1],0),min(y[0],480),min(y[1],384))]
        if x1-x0<5 or y1-y0<5: return
        m=np.zeros((y1-y0,x1-x0),np.uint8); cv2.fillPoly(m,[np.round((poly-[x0,y0])*16).astype(np.int32)],255,16,4); m=cv2.GaussianBlur(m,(0,0),blur).astype(np.float32)/255; im[y0:y1,x0:x1]+=m*(c+g.normal(0,1.5,m.shape))
    def stripe(s,im):
        g=s.g; z=float(np.exp(g.uniform(np.log(5),np.log(32)))); L=g.uniform(1.,6.); w=g.uniform(.15,.7); x=g.uniform(-.3,.3)*z*1.2; a=g.normal(0,.12); t=g.normal(0,7); k=g.integers(4); q=[(0,-w/2),(L,-w/2),(L,w/2),(0,w/2)]
        if k==0: q=[(0,-w/2),(L*.6,-w/2),(L*.6,-w*1.3),(L,0),(L*.6,w*1.3),(L*.6,w/2),(0,w/2)]
        if k==1: q=[(0,-w/2),(w*.5,0),(0,w/2),(L,w/2),(L,-w/2)]
        p=[]
        for l,o in q: Z=z+l*np.cos(a)-o*np.sin(a); X=x+l*np.sin(a)+o*np.cos(a); p.append([CX+F*X/Z,CY+t+F*CAM/Z])
        s.shade(im,np.array(p),g.uniform(10,75)*g.choice([1,1,1,-1]),g.uniform(.5,1.))
    def under(s,im):
        g=s.g; z=float(np.exp(g.uniform(np.log(7),np.log(50)))); w=1.8*F/z; h=1.4*F/z; x,y=g.uniform(30,450),ground(z,g.normal(0,7)); c=g.uniform(15,110); s.shade(im,np.array([[x-w/2,y-h],[x+w/2,y-h],[x+w/2,y-.28*h],[x-w/2,y-.28*h]]),c*g.uniform(-.1,.8),.8); k=g.integers(3); u=x+g.uniform(-.4,.4)*w; r=g.uniform(.1,.24)*w
        if k==0: t=np.linspace(np.pi,0,12); o=np.stack([u+r*np.cos(t),y-.02*h-1.1*r*np.sin(t)],1); i=np.stack([u+.6*r*np.cos(t[::-1]),y-.02*h-.75*r*np.sin(t[::-1])],1); s.shade(im,np.r_[o,i],c,g.uniform(.5,.9))
        elif k==1: t=np.linspace(0,2*np.pi,14); s.shade(im,np.stack([u+.6*r*np.cos(t),y-.6*r+.7*r*np.sin(t)],1),c,g.uniform(.5,.9))
        else: s.shade(im,np.array([[u-r,y-.35*h],[u+r,y-.35*h],[u+r*.8,y],[u-r*.8,y]]),c,.7)
    def blob(s,im):
        g=s.g; k=g.integers(4); h,w=int(g.uniform(4,60)),int(g.uniform(3,50)); A=np.zeros((h+2,w+2),np.uint8)
        if k==0: cv2.ellipse(A,(w//2,h//2),(max(w//2,1),max(h//2,1)),0,0,360,255,-1)
        elif k==1: A[1:-1,1:-1]=255
        elif k==2: A[:,w//2:w//2+max(w//8,1)]=255
        else: A=(cv2.GaussianBlur(g.normal(0,1,A.shape).astype(np.float32),(0,0),max(min(h,w)/6,1))>0).astype(np.uint8)*255
        if h*w<150 and k==0: return
        paste(im,np.full(A.shape,.8,np.float32),A/255.,g.uniform(0,480),g.uniform(100,380),A.shape[0],g.uniform(10,120),g,blur=g.uniform(.5,1.2))
    def hot(s,im):
        """engine, exhaust or lamp: one to three very hot spots with a glow, often on a colder body"""
        g=s.g; z=float(np.exp(g.uniform(np.log(6),np.log(60)))); u,y=g.uniform(10,470),ground(z,g.normal(0,7)); k=F/z; m=np.zeros((384,480),np.float32)
        if g.random()<.5: h,w=g.uniform(.7,1.4)*k,g.uniform(.5,1.8)*k; s.shade(im,np.array([[u-w/2,y-h],[u+w/2,y-h],[u+w/2,y],[u-w/2,y]]),g.uniform(-12,25),1.)
        for _ in range(g.integers(1,4)): cv2.ellipse(m,(int(u+g.normal(0,.2)*k),int(y-g.uniform(.15,.9)*k)),(max(int(g.uniform(.05,.28)*k),1),max(int(g.uniform(.05,.2)*k),1)),g.uniform(0,180),0,360,1.,-1)
        im+=cv2.GaussianBlur(m,(0,0),g.uniform(.6,1.4))*g.uniform(60,220)+cv2.GaussianBlur(m,(0,0),max(.12*k,1.))*g.uniform(0,40)
    def paint(s,im):
        """road paint, patches and worn stripes that lie flat on the road, a little warmer or colder than it. They are never an animal"""
        g=s.g; im=im.astype(np.float32).copy(); F,HZ,C=439.,197.6+g.normal(0,3),1.75; P=lambda x,z:(240+F*x/z,HZ+F*C/z); m=np.zeros(im.shape[:2],np.float32)
        for _ in range(int(g.integers(1,6))):
            z=float(np.exp(g.uniform(np.log(9),np.log(85)))); x=g.uniform(-5.5,5.5); k=g.random(); t=g.normal(0,.5); one=np.zeros_like(m)
            if k<.4: Q=[[(x,z),(x+g.uniform(.12,.5),z),(x+t+.3,z+g.uniform(1,6)),(x+t,z+g.uniform(1,6))]]                                                   # a stripe
            elif k<.65: w,l=g.uniform(.35,.6),g.uniform(2,4); Q=[[(x+i*2*w,z),(x+i*2*w+w,z),(x+i*2*w+w,z+l),(x+i*2*w,z+l)] for i in range(int(g.integers(1,6))) if g.random()<.75]      # a worn crossing
            elif k<.8: l=g.uniform(2,5); Q=[[(x,z),(x+.2,z),(x+.2,z+l),(x,z+l)],[(x-.35,z+l),(x+.55,z+l),(x+.1,z+l+1.6)]]                                 # an arrow
            else: a=np.sort(g.uniform(0,6.28,7)); q=g.uniform(.2,1.3,7); Q=[[(x+q[i]*np.cos(a[i]),z+2*q[i]*np.sin(a[i])) for i in range(7)]]              # a patch
            for q in Q: cv2.fillPoly(one,[np.int32(np.round(np.array([P(u,max(v,3.)) for u,v in q])*8))],1.,cv2.LINE_AA,3)
            if g.random()<.6: one*=np.clip(cv2.resize(g.random((24,30)).astype(np.float32),(480,384),interpolation=cv2.INTER_CUBIC)*1.6-.1,0,1)
            m+=cv2.GaussianBlur(one,(0,0),g.uniform(.5,1.2))*g.uniform(6,34)*(1 if g.random()<.8 else -1)
        return im+m
    def other(s):
        """one of the new roads (road_prep.py), half of the time one that fools the detector. -> picture, its line (pixels a metre for every pixel below, the line) or None"""
        g=s.g; H=s.hard4 if len(s.hard4) and g.random()<.5 else s.new_; return H[g.integers(len(H))]
    def road(s,depth=0):
        g=s.g; geo=None
        if FARRUN and len(s.new_) and g.random()<.45: im,geo=s.other(); im=im.astype(np.float32)
        else: im=s.roads[g.integers(len(s.roads))].astype(np.float32)
        L=[]
        if PAINT and geo is None and g.random()<.4: im=s.paint(im)
        if g.random()<.5: im=im[:,::-1].copy()
        if g.random()<.4: im=im*g.uniform(.4,1.3)+g.uniform(-10,35)
        tilt=g.normal(0,9); I=[]; base=float(np.exp(g.uniform(np.log(9),np.log(115))))
        if g.random()<.8:
            n=1+int(g.random()<.3)+int(g.random()<.15); real=g.random()<(.88 if FARRUN else .6); k=g.choice(['deer','sheep','dog','goat','wallaby','cat','leporidae','possum'],p=[.34,.2,.14,.06,.1,.05,.07,.04]) if real else g.choice(['deer','boar','rest'],p=[.5,.25,.25])
            if real and s.r.car and g.random()<.3: k=str(g.choice(['boar','fox'],p=[.75,.25]))
            if real and k not in s.r.cb: k='deer'
            I=[('r',k,s.r.cut[s.r.cb[k][g.integers(len(s.r.cb[k]))]]) if real else ('o',None,s.fam[k][g.integers(len(s.fam[k]))]) for _ in range(n)]
            if s.S3 and g.random()<SOLID: k=str(g.choice(list(P3),p=np.array(list(P3.values()))/sum(P3.values()))); I=[('s',k,None) for _ in range(n)]
        seen=[]
        if g.random()<.45: I+=[('m','human',s.r.man[g.integers(len(s.r.man))]) if g.random()<.6 and s.r.man else ('p',None,s.per[g.integers(len(s.per))]) for _ in range(1+int(g.random()<.4))]
        for w,k,q in I:
            t=TALL[k] if w in 'rm' else SIZE3[k] if w=='s' else (1.5,1.9) if w=='p' else SIZE.get(str(s.K[q]),DEER); z=float(np.exp(g.uniform(np.log(20),np.log(75)) if w in 'ros' and g.random()<(.35 if w=='s' else .5) else g.uniform(np.log(4.5),np.log(65)))); m_=g.uniform(*t); px=F*m_/z   # half of them far away: the light has to come early
            if FARRUN and w in 'ros' and g.random()<.45: px=float(np.exp(g.uniform(np.log(5.),np.log(13.)))); z=F*m_/px      # as small as boar, dog or sheep at 40 to 80 m
            foot=ground(z,tilt)+g.normal(0,3)
            if geo is not None:                          # another camera, looking down from a mast or bridge: how large something is there, comes from the cars and people in its pictures
                foot=geo[1]+px/(m_*geo[0])
                if foot>383 or foot<2: foot=g.uniform(max(geo[1]+30,40),380); px=m_*geo[0]*(foot-geo[1])
            if w in 'rm':
                if px>4*q[3]: px=q[3]*g.uniform(1.2,4)
                H_,A=q[1],q[2]; A=cv2.resize(A,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC).clip(0,1); H_=cv2.resize(H_,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC).clip(.05,1.2); foot=foot if geo is not None else ground(F*np.mean(t)/px,tilt)+g.normal(0,3)
            elif w=='s': H_,A=s.solid(k)
            else: H_,A=heat(s.M[q],s.G[q],g),s.M[q]/255.
            if px<5: continue
            if w in 'mp' and g.random()<.35:
                n=H_.shape[0]; c=int(n*g.uniform(.35,.7)); H_,A=(H_[c:],A[c:]) if g.random()<.7 else (H_[:c],A[:c]); px=px*H_.shape[0]/n
            before=im.copy() if FARRUN and w in 'ros' else None
            for tries in range(6 if before is not None else 1):
                b=paste(im,H_,A,g.uniform(5,475),foot,px,max(base*g.uniform(.7,1.3),24 if px<16 else 9),g,cut=g.uniform(0,.4) if g.random()<.3 else 0,flip=g.random()<.5,blur=g.uniform(.4,1.1),move=g.uniform(1,4) if g.random()<.2 else 0)
                if before is None or s.clear(im,before,b): break
                im[:]=before; b=None                     # too small, or not to be told from what is around it: taken out, another spot
            if b is None: continue
            if b is not None and w in 'ros' and b[3]-b[1]>=4: L.append(b); seen.append((b,im[int(b[1]):int(b[3]),int(b[0]):int(b[2])].copy()))
        if g.random()<.5: s.stripe(im)
        if g.random()<.35: s.stripe(im)
        if g.random()<.4: s.under(im)
        for _ in range(g.integers(0,3)): s.blob(im)
        if g.random()<.3: s.hot(im)
        if FARRUN and depth<6 and any((abs(im[int(b[1]):int(b[3]),int(b[0]):int(b[2])]-c)>6).mean()>.4 for b,c in seen): return s.road(depth+1)      # something else covers an animal: another picture
        return im,L
    @staticmethod
    def clear(im,before,b):
        """can the animal be told from what is around it? It has to differ from there by more than the surroundings differ in themselves"""
        if b is None or b[3]-b[1]<4: return False
        x0,y0,x1,y1=[int(v) for v in b]; w,h=x1-x0,y1-y0; m=max(3,h//3); a,q=np.clip(im,0,255),np.clip(before,0,255); X0,Y0,X1,Y1=max(x0-m,0),max(y0-m,0),min(x1+m,480),min(y1+m,384); d=abs(a[y0:y1,x0:x1]-q[y0:y1,x0:x1]); k=d>.4*np.percentile(d,95); ring=np.r_[q[Y0:y0,X0:X1].ravel(),q[y1:Y1,X0:X1].ravel(),q[y0:y1,X0:x0].ravel(),q[y0:y1,x1:X1].ravel()]
        if k.sum()<5 or ring.size<12: return False
        return abs(float(a[y0:y1,x0:x1][k].mean())-float(np.median(ring)))>=max(10.,1.4*float(ring.std()))
    def nz(s):
        g=s.g
        if g.random()<.25: a,B,_=s.r.N[g.integers(len(s.r.N))]
        else: k=g.choice(['deer','sheep','dog','goat','wallaby','cat','leporidae','possum','hedgehog'],p=[.3,.17,.15,.05,.09,.08,.09,.05,.02]); k=k if k in s.r.by else 'deer'; a,B,_=s.r.P[s.r.by[k][g.integers(len(s.r.by[k]))]]
        a=a[1:119,1:159].astype(np.float32); B=[[x0-1,y0-1,x1-1,y1-1] for x0,y0,x1,y1 in B]; md=float(np.median(a)); hi=float(np.percentile(a,99.7))-md; top=max([float(np.percentile(a[max(b[1],0):b[3],max(b[0],0):b[2]],95))-md for b in B]+[hi*.7,12.]); gain=float(np.exp(g.uniform(np.log(14),np.log(150))))/top; k=g.uniform(2.,3.4) if g.random()<.55 else g.uniform(3.4,5.) if g.random()<.7 else g.uniform(5.,8.); w,h=158*k,118*k; tx=g.uniform(min(0,480-w),max(0,480-w)); ty=g.uniform(min(0,384-h),max(0,384-h)); base=g.uniform(20,150)
        v=base+(a-md)*gain; im=cv2.warpAffine(v,np.float32([[k,0,tx+k/2-.5],[0,k,ty+k/2-.5]]),(480,384),flags=cv2.INTER_LINEAR if g.random()<.5 else cv2.INTER_CUBIC,borderValue=float(base+(np.percentile(a,30)-md)*gain)); L=[]
        for x0,y0,x1,y1 in B:
            q=[x0*k+tx,y0*k+ty,x1*k+tx,y1*k+ty]; c=[max(q[0],0),max(q[1],0),min(q[2],480),min(q[3],384)]
            if c[2]-c[0]>3 and c[3]-c[1]>3 and (c[2]-c[0])*(c[3]-c[1])>.3*(q[2]-q[0])*(q[3]-q[1]): L.append(c)
        if g.random()<.5: im=im[:,::-1].copy(); L=[[480-q[2],q[1],480-q[0],q[3]] for q in L]
        return im.astype(np.float32),L
    def car(s):
        """a real picture with deer from a car, 256 x 192, as our camera could show it"""
        g=s.g; q=list(s.r.car); p=np.array([dict(car=.55,forest=.3,bridge=.15).get(k,.1) for k in q]); q=s.r.car[q[g.choice(len(q),p=p/p.sum())]]; a,B=q[g.integers(len(q))]; a=cv2.imdecode(a,0); H,W=a.shape; k=float(np.exp(g.uniform(np.log(1.875),np.log(3.6)))) if g.random()<.7 else g.uniform(.7 if FARRUN else 1.1,1.875); k*=192/H; w,h=W*k,H*k; tx=g.uniform(min(0,480-w),max(0,480-w)); ty=g.uniform(min(0,384-h),max(0,384-h)); L=[]
        if B and w>486: b=B[g.integers(len(B))]; tx=float(np.clip(g.uniform(80,400)-(b[0]+b[2])/2*k,480-w,0)); ty=float(np.clip(g.uniform(90,310)-(b[1]+b[3])/2*k,384-h,0)) if h>384 else ty
        im=cv2.warpAffine(a.astype(np.float32),np.float32([[k,0,tx],[0,k,ty]]),(480,384),flags=cv2.INTER_LINEAR,borderValue=float(np.median(a)))
        for x0,y0,x1,y1 in B:
            q=[x0*k+tx,y0*k+ty,x1*k+tx,y1*k+ty]; c=[max(q[0],0),max(q[1],0),min(q[2],480),min(q[3],384)]
            if c[2]-c[0]>3 and c[3]-c[1]>3 and (c[2]-c[0])*(c[3]-c[1])>.3*(q[2]-q[0])*(q[3]-q[1]): L.append(c)
        if g.random()<.5: im=im[:,::-1].copy(); L=[[480-q[2],q[1],480-q[0],q[3]] for q in L]
        return (im-np.median(im))*g.uniform(.45,1.2)+g.uniform(30,120),L
    def given(s,S):
        g=s.g; im,L=S[g.integers(len(S))]; im=im.astype(np.float32); k=g.uniform(.8,1.5); tx,ty=[g.uniform(min(0,n-n*k),max(0,n-n*k)) for n in(480,384)]; im=cv2.warpAffine(im,np.float32([[k,0,tx],[0,k,ty]]),(480,384),borderValue=float(np.median(im))); O=[]
        for x0,y0,x1,y1 in L:
            q=[x0*k+tx,y0*k+ty,x1*k+tx,y1*k+ty]; c=[max(q[0],0),max(q[1],0),min(q[2],480),min(q[3],384)]
            if c[2]-c[0]>3 and c[3]-c[1]>3 and (c[2]-c[0])*(c[3]-c[1])>.3*(q[2]-q[0])*(q[3]-q[1]): O.append(c)
        if g.random()<.5: im=im[:,::-1].copy(); O=[[480-q[2],q[1],480-q[0],q[3]] for q in O]
        return im*g.uniform(.6,1.2),O
    def new(s):
        """a teaching picture in which every animal can really be seen"""
        for _ in range(8):
            x,L=s.make(); p=x[:,:,2].astype(np.float32); ok=True
            for b in L:
                x0,y0,x1,y1=[int(v) for v in b]; w,h=max((x1-x0)//2,4),max((y1-y0)//2,4); o=p[max(y0-h,0):y1+h,max(x0-w,0):x1+w]; i=p[max(y0,0):y1+1,max(x0,0):x1+1]
                if i.size<9 or abs(np.percentile(i,90)-np.median(o))<max(5.,.9*float(np.std(o-cv2.blur(o,(3,3))))*2): ok=False; break
            if ok: return x,L
        return x,L
    def make(s):
        g=s.g; r=g.random()
        if PAINT and len(s.hard) and g.random()<.14: r=.9
        if r!=.9 and s.r.car and g.random()<.27: im,L=s.car()
        elif r<.42: im,L=s.road()
        elif r<.73: im,L=s.nz()
        elif r<.76: im,L=s.given(s.drone)
        elif r<.81 and s.extra: im,L=s.given(s.extra)
        elif FARRUN and len(s.new_) and g.random()<.5: im,L=s.given([(s.other()[0],[])])
        elif len(s.hard) and r<.92: a=s.hard[g.integers(len(s.hard))]; im,L=s.given([(s.paint(a) if PAINT and g.random()<.4 else a,[])])
        else: a=s.roads[g.integers(len(s.roads))]; im,L=s.given([(s.paint(a) if PAINT and g.random()<.6 else a,[])])
        if g.random()<.5: im=im+g.normal(0,g.uniform(.5,4),im.shape)
        if g.random()<.1: im=cv2.GaussianBlur(im,(0,0),g.uniform(.5,1.6))
        if g.random()<PALE:                             # pale: fog, rain, a lens that is not clean, or a camera that spreads its greys differently
            m=float(np.median(im)); q=float(np.exp(g.uniform(np.log(.12),np.log(.8)))); im=g.uniform(40,170)+(im-m)*q
            if L: d=min(float(np.percentile(im[int(b[1]):int(b[3])+1,int(b[0]):int(b[2])+1],95)-np.percentile(im[int(b[1]):int(b[3])+1,int(b[0]):int(b[2])+1],8)) for b in L); im=im if d>12 else np.median(im)+(im-np.median(im))*12/max(d,1.2)
            im=im+cv2.resize(g.normal(0,g.uniform(0,2.2),(384,1)).astype(np.float32),(480,384),interpolation=cv2.INTER_NEAREST)+g.normal(0,g.uniform(.3,2.),im.shape)
        if g.random()<.12:                              # the car turns: everything is smeared sideways
            n=int(g.integers(3,12)); k=np.zeros((n,n),np.float32); cv2.line(k,(0,n//2),(n-1,n//2+int(g.integers(-1,2))),1.,1); im=cv2.filter2D(im.astype(np.float32),-1,k/k.sum())
        if ZOOM and g.random()<ZOOM: im,L=s.closer(im,L)
        return three(np.clip(im,0,255).astype(np.uint8)),L
    def closer(s,im,L):
        """a quarter of the picture twice as large, as the live program looks into the distance"""
        g=s.g; x0,y0=int(g.integers(60,181)),int(g.integers(70,151)); small=[b for b in L if b[3]-b[1]<40]
        if small and g.random()<.85: b=small[g.integers(len(small))]; x0=int(np.clip((b[0]+b[2])/2-g.uniform(20,220),0,240)); y0=int(np.clip((b[1]+b[3])/2-g.uniform(20,172),0,192))
        a=cv2.resize(np.clip(im,0,255).astype(np.uint8)[y0:y0+192,x0:x0+240],(480,384),interpolation=cv2.INTER_CUBIC).astype(np.float32); O=[]
        for b in L:
            q=[(b[0]-x0)*2,(b[1]-y0)*2,(b[2]-x0)*2,(b[3]-y0)*2]; c=[max(q[0],0),max(q[1],0),min(q[2],480),min(q[3],384)]
            if c[2]-c[0]>3 and c[3]-c[1]>3 and (c[2]-c[0])*(c[3]-c[1])>.3*(q[2]-q[0])*(q[3]-q[1]): O.append(c)
        return a,O
