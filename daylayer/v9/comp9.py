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
TK=[];HIST={}
def track():
    for n in range(10300,10396):
        c=(NT[n]@TR)[:2,3];Z=[(q,fine(n,q)) for q in O[n] if q['c']==0];Z=[(q,*f) for q,f in Z if f is not None];used=set()
        for t in TK:t.go(n)
        for j,(q,z,d) in enumerate(Z):
            be=lambda p:np.degrees(np.arctan2(p[0]-c[0],p[1]-c[1]));cand=[(abs(be(z)-be(t.x[:2])),i) for i,t in enumerate(TK) if i not in used and np.linalg.norm(z-t.x[:2])<(3 if len(Z)>1 else .75*max(d,np.linalg.norm(t.x[:2]-c)))]
            lim=.9+25/d
            if cand and min(cand)[0]<lim:i=min(cand)[1];TK[i].see(z,d,c,n);used.add(i);q['id']=i
            else:TK.append(Tr(z,d,c,n));used.add(len(TK)-1);q['id']=len(TK)-1
        HIST[n]=[dict(id=i,p=t.x[:2].copy(),v=t.x[2:].copy(),P=t.P.copy(),lost=(n-t.seen)*DT_,k=t.k,first=t.first) for i,t in enumerate(TK)]
track()
def state(n):
    a=int(np.floor(n));f=n-a;A_=HIST.get(a,[]);B_={e['id']:e for e in HIST.get(a+1,[])};o=[]
    for e in A_:
        if e['k']<2 and (e['id'] not in B_ or B_[e['id']]['k']<2):continue
        e=dict(e);b=B_.get(e['id'])
        if b is not None:e['p']=e['p']*(1-f)+b['p']*f;e['lost']=b['lost']*f+e['lost']*(1-f)
        else:e['lost']+=f*DT_
        o.append(e)
    return o
def colour(T,Y=5.,R_=2.):
    if T is None or T>Y:return None
    q=float(np.clip((Y-T)/(Y-R_),0,1));return (int(31+8*q),int(212-140*q),255)
def when(p,E):
    """seconds until we reach him, if at a brisk walk (1.5 m/s) he could still step in front of us; else None"""
    L=p[1]-E[1,3];S=abs(p[0]-E[0,3]);T=L/SPD;return T if L>0 and T>=(S-1.05-.3)/1.5 else None
def proj(E,X,K=KV):q=(np.asarray(X)-E[:3,3])@E[:3,:3];return np.stack([q[...,0]/np.maximum(q[...,2],.2)*K[0]+K[2],q[...,1]/np.maximum(q[...,2],.2)*K[1]+K[3]],-1),q[...,2]
Sx,Sy=KV[0]/KT[0],KV[1]/KT[1]
def fig(n,q,E,p):
    """one heat figure of picture n, put at his place p in the view E"""
    M=NT[n]@TR;d=(p[1]-M[1,3]);X0,Y0=q['o'];m=q['m'];h,w=m.shape;u=np.array([[0,0],[w,0],[0,h]],np.float32)/6+np.array([X0-.42,Y0-.42]);C=np.c_[(u[:,0]-KT[2])/KT[0],(u[:,1]-KT[3])/KT[1],np.ones(3)]*d@M[:3,:3].T+M[:3,3];pt,zz=proj(E,C)
    if zz.min()<.5:return None
    A_=cv2.getAffineTransform(np.array([[0,0],[w,0],[0,h]],np.float32),pt.astype(np.float32));a=cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32),(0,0),2.),A_,(VW,VH),flags=1);s=cv2.resize(q['s'],(w,h),interpolation=cv2.INTER_CUBIC);hi=np.percentile(s[m>0],96) if m.any() else s.max();lo=q['bg'];t=np.clip((s-lo)/max(hi-lo,1),0,1);g=cv2.warpAffine(t,A_,(VW,VH),flags=1);return a,g,A_
def sky(im,z):return im
def comfort(im,lum,near):
    lin=(im/255.)**2.2;L=lin@np.array([.0722,.7152,.2126],np.float32);k=(1.55/(L+.55))[...,None]*np.array([.86,.95,1.],np.float32);L2=np.clip(1-L*.25,0,1)[...,None];return np.clip(lin*k*L2*(lum*(1+near))[...,None],0,1)**(1/2.2)*255
LUM=.36
def heads(a):return a
def dayframe(n,ui=1.):
    E=eye(n);bg,z,_=day(E);C=bg.astype(np.float32);near=np.zeros((VH,VW),np.float32);a=int(np.floor(n));f=n-a;st={e['id']:e for e in state(n)};live={};AA=np.zeros((VH,VW),np.float32);GG=np.zeros((VH,VW),np.float32)
    for k,w in((a,1-f),(a+1,f)):
        if w<.02 or k not in O:continue
        fr=np.zeros((VH,VW),np.float32);gr=np.zeros((VH,VW),np.float32)
        for q in O[k]:
            if q.get('id') not in st:continue
            e=st[q['id']];r=fig(k,q,E,e['p'])
            if r is None:continue
            fr=np.maximum(fr,r[0]);gr=np.maximum(gr,r[1]*r[0])
            if q['id'] not in live or w>.5:live[q['id']]=(k,q,r[2])
        AA+=fr*w;GG+=gr*w
    AA=np.clip(AA,0,1);g=(GG/np.maximum(AA,.02))[...,None];col=np.array([70,72,78],np.float32)*(1-g)+np.array([205,226,240],np.float32)*g;C=C*(1-AA[...,None]*.96)+col*AA[...,None]*.96;near=AA*1.6
    v=comfort(C,LUM,cv2.GaussianBlur(near,(0,0),4)).astype(np.uint8);info=[];es=list(st.values())
    for grp in groups(es):
        L=min(e['p'][1] for e in grp)-E[1,3];pm=np.mean([e['p'] for e in grp],0);T=when(pm,E);k=colour(T);T0=(pm[1]-E[1,3])/SPD;Ts=(abs(pm[0]-E[0,3])-1.35)/1.5;calm=float(np.clip((Ts-T0)/.5,0,1)) if T is None and T0>-1 else 0.;lv=[e for e in grp if e['id'] in live]
        if T is None and calm<1 and T0<5:k=tuple(int(x*(1-calm)+y*calm) for x,y in zip(colour(Ts),(205,216,216)))
        if lv and L>.8:
            m=cv2.GaussianBlur(AA,(0,0),3.5 if L<25 else 2.5);cs=[c for c in cv2.findContours((m>.2).astype(np.uint8),0,cv2.CHAIN_APPROX_NONE)[0] if len(c)>12]
            if not cs:continue
            p=max(cs,key=len)[:,0].astype(float);p=smooth(smooth(p))
        else:
            if L<2:info.append(('memory',None,k,L));continue
            pt,_=proj(E,np.r_[pm,prep.gz(G_,np.array([[pm[0]]],np.float32),np.array([[pm[1]]],np.float32))[0,0]+.9]);h=1.9*KV[1]/L;tt=np.linspace(0,2*np.pi,40);p=np.c_[pt[0]+np.sin(tt)*h*.25,pt[1]+np.cos(tt)*h*.5]
        poly(v,p,k or (205,216,216),2 if k else 1,0,not lv,.6*ui*(1-calm) if k else .25);info.append(('live' if lv else 'memory',p,k,L))
    return v,info,E
def groups(es):
    g=[]
    for e in es:
        for q in g:
            if min(np.linalg.norm(e['p']-f['p']) for f in q)<1.8:q.append(e);break
        else:g.append([e])
    return g
def smooth(p):
    k=np.ones(5)/5;q=np.r_[p[-2:],p,p[:2]];return np.c_[np.convolve(q[:,0],k,'valid'),np.convolve(q[:,1],k,'valid')] if len(p)>8 else p
_g=np.load('ground.npz');G_=(_g['g'],_g['o'])
if __name__=='__main__':
    for n in range(10300,10394,6):print(n,[(e['id'],e['p'].round(1).tolist(),round(e['p'][1]-NT[n][1,3],1),round(e['lost'],1),e['k']) for e in state(n)])
    R=[]
    for n in(10312.3,10335.4,10352.5,10366.5,10372.5,10377.3):v,inf,_=dayframe(n);print(n,[(a,round(e,1),d) for a,c,d,e in inf]);R.append(cv2.resize(v,(960,420),interpolation=3))
    cv2.imwrite('w.jpg',np.vstack([np.hstack(R[i:i+2]) for i in(0,2,4)]))
