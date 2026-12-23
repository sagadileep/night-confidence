"""tonight's people (thermal camera only) -> memory -> drawn into the day view"""
from view9 import *;import pickle,re
from trk import blob,th
from PIL import Image,ImageDraw,ImageFont
_s=open('/home/claude/sf/film.py').read();FR,FB='/usr/share/fonts/opentype/inter/Inter-Regular.otf','/usr/share/fonts/opentype/inter/Inter-SemiBold.otf';INK=(233,239,241);SOFT=(182,173,169);BGC=(28,23,21);PW,PH=VW,VH
exec(_s[_s.index('@lru_cache(400)'):_s.index('SRC={}')]);exec(_s[_s.index('def poly('):_s.index('def dayview(')])
O=pickle.load(open('ppl.pkl','rb'));DT_=.1;SPD=7.5
def fine(n,q):
    """outline from the heat edge, distance from its height (a person of 1.7 m; error about 8 %)"""
    b=q['b'];r=blob(th(n),(b[0]+b[2])/2,(b[1]+b[3])/2,b[3]-b[1])
    if r is None:return None
    x0,y0,x1,y1,_=r;h=y1-y0 if .6<(y1-y0)/(b[3]-b[1])<1.3 else b[3]-b[1];xc=(b[0]+b[2])/2;d=1.7*KT[1]/h;M=NT[n]@TR;v=np.array([(xc-KT[2])/KT[0]*d,0,d])@M[:3,:3].T+M[:3,3];return v[:2],d
class Tr:
    def __init__(s,z,d,c,n):s.x=np.r_[z,0,0];s.P=np.zeros((4,4));s.P[:2,:2]=s.R(z,d,c);s.P[2:,2:]=np.eye(2)*1.2**2;s.t=s.seen=n;s.k=1;s.first=n
    def R(s,z,d,c):u=(z-c)/np.linalg.norm(z-c);v=np.array([-u[1],u[0]]);return np.outer(u,u)*(.08*d)**2+np.outer(v,v)*(.12+.004*d)**2
    def go(s,n):
        d=(n-s.t)*DT_;F=np.eye(4);F[0,2]=F[1,3]=d;s.x=F@s.x;s.P=F@s.P@F.T+np.kron(np.array([[d**3/3,d*d/2],[d*d/2,d]]),np.eye(2))*.1;s.t=n
    def see(s,z,d,c,n):s.go(n);h=np.eye(2,4);R=s.R(z,d,c);S=h@s.P@h.T+R;e=z-h@s.x;g=float(e@np.linalg.solve(S,e));R=R*max(1.,g/3.)**2;S=h@s.P@h.T+R;G=s.P@h.T@np.linalg.inv(S);s.x=s.x+G@(z-s.x[:2]);s.P=(np.eye(4)-G@h)@s.P;s.seen=n;s.k+=1
TK=[];HIST={};N_=sorted(O)
from scipy.optimize import linear_sum_assignment as LSA
AX=lambda n:(lambda E:(E[:2,3],E[:2,2]/np.linalg.norm(E[:2,2])))(NT[n])
def loc(p,E):h=E[:2,2]/np.linalg.norm(E[:2,2]);d=np.asarray(p)[:2]-E[:2,3];return float(d@h),float(d@np.array([h[1],-h[0]]))
def track():
    for n in range(N_[0],N_[-1]+1):
        M=NT[n]@TR;c=M[:2,3];be=lambda p:np.degrees(np.arctan2(p[0]-c[0],p[1]-c[1]))
        for t in TK:t.go(n)
        Z=[(q,fine(n,q)) for q in O.get(n,[]) if q['c'] in(0,1)];Z=[(q,*f) for q,f in Z if f is not None];K=[]
        for z in sorted(Z,key=lambda z:-z[0]['cf']):
            if all(abs(be(z[1])-be(k[1]))>.35+8/z[2] or abs(np.log(z[2]/k[2]))>.35 for k in K):K.append(z)
        Z=K;live=[i for i,t in enumerate(TK) if (n-t.seen)*DT_<(3.2 if t.k>=5 else .7) and loc(t.x[:2],NT[n])[0]>.5];us=set()
        if live and Z:
            C=np.full((len(live),len(Z)),99.)
            for a,i in enumerate(live):
                t=TK[i];dt=np.linalg.norm(t.x[:2]-c);lost=(n-t.seen)*DT_
                for j,(q,z,d) in enumerate(Z):
                    x=abs(be(z)-be(t.x[:2]))/(.7+22/d+1.2*lost);y=abs(np.log(d/dt))/(.3+.15*lost)
                    if x<1 and y<1.3:C[a,j]=x+.7*y
            for a,j in zip(*LSA(C)):
                if C[a,j]<50:i=live[a];q,z,d=Z[j];TK[i].see(z,d,c,n);q['id']=i;us.add(j)
        for j,(q,z,d) in enumerate(Z):
            if j not in us:TK.append(Tr(z,d,c,n));q['id']=len(TK)-1
        HIST[n]=[dict(id=i,p=t.x[:2].copy(),v=t.x[2:].copy(),lost=(n-t.seen)*DT_,k=t.k,first=t.first,P=t.P.copy()) for i,t in enumerate(TK) if (n-t.seen)*DT_<3.5]
track()
def state(n):
    a=int(np.floor(n));f=n-a;B_={e['id']:e for e in HIST.get(a+1,[])};o=[]
    for e in HIST.get(a,[]):
        if e['k']<3 or (e['lost']>.5 and e['k']<10):continue
        e=dict(e);b=B_.get(e['id'])
        if b is not None:e['p']=e['p']*(1-f)+b['p']*f;e['lost']=b['lost']*f+e['lost']*(1-f)
        else:e['lost']+=f*DT_
        o.append(e)
    return o
def speed(n):a=np.clip(n,NI[0]+3,NI[-1]-3);return float(np.linalg.norm(eye(a+3)[:3,3]-eye(a-3)[:3,3])/.6)
YEL=4.
def colour(T,Y=5.,R_=2.):
    if T is None or T>Y:return None
    q=float(np.clip((Y-T)/(Y-R_),0,1));return (int(31+8*q),int(212-140*q),255)
def proj(E,X,K=KV):q=(np.asarray(X)-E[:3,3])@E[:3,:3];return np.stack([q[...,0]/np.maximum(q[...,2],.2)*K[0]+K[2],q[...,1]/np.maximum(q[...,2],.2)*K[1]+K[3]],-1),q[...,2]
Sx,Sy=KV[0]/KT[0],KV[1]/KT[1]
def fig(n,q,E,p):
    """one heat figure of picture n, put at his place p in the view E"""
    M=NT[n]@TR;d=float((np.r_[p,M[2,3]]-M[:3,3])@M[:3,2]);X0,Y0=q['o'];m=q['m'];h,w=m.shape;u=np.array([[0,0],[w,0],[0,h]],np.float32)/6+np.array([X0-.42,Y0-.42]);C=np.c_[(u[:,0]-KT[2])/KT[0],(u[:,1]-KT[3])/KT[1],np.ones(3)]*d@M[:3,:3].T+M[:3,3];pt,zz=proj(E,C)
    if zz.min()<.5:return None
    A_=cv2.getAffineTransform(np.array([[0,0],[w,0],[0,h]],np.float32),pt.astype(np.float32));a=cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32),(0,0),2.),A_,(VW,VH),flags=1);s=cv2.resize(q['s'],(w,h),interpolation=cv2.INTER_CUBIC);hi=np.percentile(s[m>0],96) if m.any() else s.max();lo=q['bg'];t=np.clip((s-lo)/max(hi-lo,1),0,1);g=cv2.warpAffine(t,A_,(VW,VH),flags=1);return a,g,A_
def sky(im,z):return im
def comfort(im,lum,near):
    lin=(im/255.)**2.2;L=lin@np.array([.0722,.7152,.2126],np.float32);k=(1.55/(L+.55))[...,None]*np.array([.86,.95,1.],np.float32);L2=np.clip(1-L*.25,0,1)[...,None];return np.clip(lin*k*L2*(lum*(1+near))[...,None],0,1)**(1/2.2)*255
LUM=.42
def heads(a):return a
def ground(p):return float(prep.gz(G_,np.array([[p[0]]],np.float32),np.array([[p[1]]],np.float32))[0,0])
def ghost(e,E,n):
    """his last clear outline, standing where the memory puts him now"""
    k=max((k for k in N_ if k<=n+1 and any(q.get('id')==e['id'] for q in O[k])),default=None)
    if k is None:return None
    q=[q for q in O[k] if q.get('id')==e['id']][0];c=max(cv2.findContours(np.pad(q['m'],8),0,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)-8;h0=np.ptp(c[:,1]);L=loc(e['p'],E)[0]
    if h0<6 or L<2.5:return None
    s=1.75*KV[1]/L/h0;pt,_=proj(E,np.r_[e['p'],ground(e['p'])+.05]);p=np.c_[(c[:,0]-c[:,0].mean())*s+pt[0],(c[:,1]-c[:,1].max())*s+pt[1]];st_=max(1,len(p)//160);return smooth(smooth(p[::st_]))
def dayframe(n,ui=1.):
    E=eye(n);bg,z,_=day(E);C=bg.astype(np.float32);near=np.zeros((VH,VW),np.float32);a=int(np.floor(n));f=n-a;st={e['id']:e for e in state(n)};v0=speed(n);AL={}
    for k,w in((a,1-f),(a+1,f)):
        if w<.02 or k not in O:continue
        for q in O[k]:
            i=q.get('id')
            if i not in st or q['c'] not in(0,1) or st[i]['p'] is None:continue
            r=fig(k,q,E,st[i]['p'])
            if r is None:continue
            if i in AL:AL[i][0]+=r[0]*w;AL[i][1]+=r[0]*r[1]*w;AL[i][2]+=w
            else:AL[i]=[r[0]*w,r[0]*r[1]*w,w]
    es=sorted(st.values(),key=lambda e:-loc(e['p'],E)[0])
    for e in es:
        if e['id'] not in AL:continue
        aa,gg,w=AL[e['id']];aa=np.clip(aa/max(w,.02),0,1);gg=gg/max(w,.02);g=(gg/np.maximum(aa,.02))[...,None];col=np.array([70,72,78],np.float32)*(1-g)+np.array([205,226,240],np.float32)*g;C=C*(1-aa[...,None]*.96)+col*aa[...,None]*.96;near=np.maximum(near,aa*1.6);AL[e['id']][0]=aa
    v=comfort(C,LUM,cv2.GaussianBlur(near,(0,0),4)).astype(np.uint8);info=[]
    for grp in groups(es):
        lv=[e for e in grp if e['id'] in AL];X=[loc(e['p'],E) for e in grp];L=min(x[0] for x in X);S=min((abs(x[1]) for x in X));T0=L/max(v0,1.);Ts=max(0,(S-1.35)/1.5);u=None
        if -1<T0<=YEL:
            calm=float(np.clip((Ts-T0)/.5,0,1));u=colour(T0,YEL,1.6)
            if calm>0:u=tuple(int(x*(1-calm)+y*calm) for x,y in zip(u,(205,216,216)))
            if calm>=1:u=None
        if lv and L>.8:
            m=np.max([AL[e['id']][0] for e in lv],0);m=cv2.GaussianBlur(m,(0,0),3.5 if L<25 else 2.5);cs=[c for c in cv2.findContours((m>.2).astype(np.uint8),0,cv2.CHAIN_APPROX_NONE)[0] if len(c)>12]
            if not cs:continue
            P=[smooth(smooth(c[:,0].astype(float))) for c in sorted(cs,key=len)[-3:]]
        else:
            if L<2.5:continue
            P=[]
            for e in grp:
                r=ghost(e,E,n)
                if r is not None:P.append(r)
            if not P:continue
            pm=None
            _='''(E,np.r_[pm,ground(pm)+.9]);h=1.9*KV[1]/L;tt=np.linspace(0,2*np.pi,40);'''
        for p in P:poly(v,p,u or (205,216,216),2 if u else 1,0,not lv,.6*ui if u else .2)
        info.append(('live' if lv else 'memory',np.vstack(P),u,L))
    return v,info,E
def groups(es):
    g=[]
    for e in es:
        for q in g:
            if min(np.linalg.norm(e['p']-f['p']) for f in q)<1.3:q.append(e);break
        else:g.append([e])
    return g
def smooth(p):
    k=np.ones(5)/5;q=np.r_[p[-2:],p,p[:2]];return np.c_[np.convolve(q[:,0],k,'valid'),np.convolve(q[:,1],k,'valid')] if len(p)>8 else p
_g=np.load('ground.npz');G_=(_g['g'],_g['o'])
if __name__=='__main__':
    for n in range(11130,11300,10):
        if n in NT:print(n,round(speed(n),1),[(e['id'],e['k'],'%.0f/%.1f'%loc(e['p'],NT[n]),round(e['lost'],1)) for e in state(n)])
    if len(sys.argv)>1:
        R=[]
        for n in map(float,sys.argv[1:]):v,inf,_=dayframe(n);print(n,[(a,round(e,1),d is not None) for a,c,d,e in inf]);R.append(cv2.resize(v,(960,420),interpolation=3))
        while len(R)%2:R.append(R[0]*0)
        cv2.imwrite('w.jpg',np.vstack([np.hstack(R[i:i+2]) for i in range(0,len(R),2)]))
