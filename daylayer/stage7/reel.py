import sys; from kit import *
D={o['k']:o for o in json.load(open('rain.json'))}; from scipy.ndimage import gaussian_filter1d as G1
KS=np.array(sorted(D)); LIT,GONE=48,78.6
_k=[(k,next(q for q in D[k]['P'] if q['id']==1 and q['b'])) for k in KS if any(q['id']==1 and q['b'] for q in D[k]['P'])]; n_=np.array([a for a,_ in _k]); r_=np.arange(n_[0],n_[-1]+1); f_=lambda key,s_: G1(np.array([np.interp(r_,n_,[q[key][j] for _,q in _k]) for j in range(4)]).T,s_,axis=0,mode='nearest'); B1,T1=f_('b',2.2),f_('tb',1.2); print('found',n_[0],'last',n_[-1])
def at(t):
    if not n_[0]<=t<=GONE: return None
    x=float(np.clip(t-n_[0],0,len(B1)-1)); j=int(min(x,len(B1)-2)); e=x-j; return B1[j]*(1-e)+B1[j+1]*e,T1[j]*(1-e)+T1[j+1]*e
def num(key,t): return float(np.interp(t,KS,G1(np.array([D[k][key] for k in KS],float),2)))
def dist(t): return float(np.interp(t,KS,[D[k]['geo'][2] for k in KS]))
def place(t): return [float(np.interp(t,KS,[D[k]['geo'][j] for k in KS])) for j in(0,1)]
def body(im,t,x0,y0,s,al=.8):
    """the person's own shape from the heat picture, shown brighter"""
    q=at(t)
    if q is None or al<=0: return
    b=q[0]; W0,H0=b[2]-b[0],b[3]-b[1]; X,Y=(b[0]-.5*W0-x0)*s,(b[1]-.2*H0-y0)*s; ww,hh=max(int(W0*2*s),6),max(int(H0*1.4*s),6); M=0; S_=0
    for k in range(int(t)-1,int(t)+3):
        v=max(1-abs(k-t)/1.7,0); p=at(min(max(k,n_[0]),n_[-1]))
        if v<=0 or p is None or k-10>=len(V_['rain']['th']): continue
        tb=p[1]; w,h=tb[2]-tb[0],tb[3]-tb[1]; H_=cv2.GaussianBlur(np.array(V_['rain']['th'][min(max(k,n_[0]),n_[-1])-10],np.float32),(0,0),.75); g=np.meshgrid(np.linspace(tb[0]-.5*w,tb[2]+.5*w,ww),np.linspace(tb[1]-.2*h,tb[3]+.2*h,hh)); M=M+v*cv2.remap(H_,g[0].astype(np.float32),g[1].astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); S_+=v
    if S_<=0: return
    z=M/S_; lo,hi=np.percentile(z,25),np.percentile(z,99); m=np.clip((z-lo-.30*(hi-lo))/max(.42*(hi-lo),3),0,1); m=m*m*(3-2*m); e=lambda n,r: np.clip(np.minimum(np.linspace(0,r,n),np.linspace(r,0,n)),0,1); m=m*e(ww,7)[None]*e(hh,9)[:,None]; tone=np.clip((z-lo)/max(hi-lo,3),0,1)[...,None]; put(im,(np.float32((150,196,232))*(1-tone)+np.float32((226,246,255))*tone,m.astype(np.float32)),X,Y,al)
YEL=(0,205,255); AMB=(40,170,255); CY=(255,205,70); GR2=(120,235,110)
def tag(im,s,x,y,c,al=1.,z=34):
    w=wid(s,z,'Bold')+32; x=float(np.clip(x-w/2,14,im.shape[1]-w-14)); rrect(im,x,y-50,w,52,13,c,al); T(im,s,x+16,y-13,z,'Bold',(22,16,12),al)
def side(im,c,al,w0=230,y=None):
    h,w=im.shape[:2]; y=h*.45 if y is None else y; g=(np.exp(-((np.arange(h)-y)/(h*.23))**2)[:,None]*np.linspace(0,1,w0)[None]**1.8*al).astype(np.float32)[...,None]; r=im[:,-w0:]; r[:]=np.clip(r*(1-g*.75)+np.float32(c)*g,0,255).astype(np.uint8)
def lights(im,t,x0,y0,s,big=1.,on=1.,num_=True,mem=True):
    q=at(t)
    if q:
        b=q[0]; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2-y0)*s; r=max((b[3]-b[1])*.72*s+10*big,20*big); a=ez((t-LIT)/3.)*on; body(im,t,x0,y0,s,.92*ez((t-n_[0])/4.))
        if a<=0: dot(im,x,(b[1]-y0)*s-14*big,5*big,(205,205,200))
        else:
            ring(im,x,y,r*(1+1.1*(1-out((t-LIT)/4.))),YEL,4*big+1,.8*a)
            if num_: tag(im,f'{dist(t):.0f} m',x,y-r-14*big,YEL,a,int(36*big))
    if mem and GONE<t<90:
        a=ez((t-GONE)/2.)*ez((90-t)/2.5)*on; h,w=im.shape[:2]; side(im,AMB,a*.6,int(w*.2),h*.45); y=h*.45; p=np.int32([[w-46*big,y-34*big],[w-20*big,y],[w-46*big,y+34*big]])
        if a>.5: cv2.polylines(im,[p],False,AMB,int(9*big),cv2.LINE_AA)
        tag(im,f'still there, {dist(t):.0f} m',w-150*big,y-62*big,AMB,a,int(30*big))
def shade(im,top=.55,bot=.5,a=1.):
    g=np.zeros(H,np.float32); g[:460]=np.linspace(top,0,460); g[-360:]=np.maximum(g[-360:],np.linspace(0,bot,360)); im[:]=(im*(1-g[:,None,None]*a)).astype(np.uint8)
def head(im,a1,a2,al,b=None,c2=None,z=62):
    T(im,a1,72,190,z,'SemiBold',al=al,disp=True,sh=True); T(im,a2,72,190+int(z*1.23),z,'SemiBold',c=c2 or YEL,al=al if b is None else al*b,disp=True,sh=True)
def speedo(im,v,al=1.):
    w=T(im,f'{v:.0f}',W-190,H-76,92,'Bold',al=al,an='r',disp=True,sh=True); T(im,'km/h',W-176,H-76,36,'SemiBold',al=al,sh=True)
# ------------------------------------------------------------------ A: ten seconds
TA,T1_=9.5,3.2
DV=json.load(open('dry.json'))
def camA(u):
    k=34+u*10; z=ez((u-1.15)/1.1); o_=ez((u-4.35)/1.); w=(900-(900-430)*z)*(1-o_)+880*o_; w+=90*ez((u-2.7)/1.6)*(1-o_); q=at(min(max(k,n_[0]),GONE)); px=(q[0][0]+q[0][2])/2; h=w*1.25; cx=1110*(1-z)+px*z; cy=600*(1-z)+592*z; cy=cy*(1-o_)+600*o_
    return k,float(np.clip(cx-w/2,0,1920-w)),float(np.clip(cy-h*(.47+.10*z*(1-o_)),0,1200-h)),w,h
def A(ts):
    if ts<T1_:
        k=2+ts*10; w=940-46*ts; h=w*1.25; x0,y0=960-w/2-10,(1200-h)*.5; sx=W*.5*(1-ez((ts-1.05)/1.05))-6*ez((ts-1.9)/.2); im=cut('dry','view',k,x0,y0,w,h,W,H); shade(im,.30,.35)
        if sx>0: ra=cut('dry','raw',k,x0,y0,w,h,W,H); shade(ra,.30,.35); c=int(sx); im[:,:c]=ra[:,:c]; im[:,max(c-2,0):c+3]=(240,240,240)
        a=1-ez((ts-1.0)/.3); T(im,'normal camera',W/2-34,H-92,38,'SemiBold',al=a,an='r',sh=True); T(im,'Night Confidence',W/2+34,H-92,38,'SemiBold',al=a,sh=True)
        head(im,'Nearly 70 km/h at night.','Same road, same second.',1-ez((ts-T1_+.25)/.25),z=66); speedo(im,float(np.interp(k,range(len(DV)),[o['ego']*3.6 for o in DV])),ez((ts-1.5)/.4)); return im
    u=ts-T1_; k,x0,y0,w,h=camA(u); im=cut('rain','view',k,x0,y0,w,h,W,H); shade(im,.5,.45); lights(im,k,x0,y0,W/w,1.3)
    head(im,'58 km/h. Heavy rain.','Someone is walking here.',fade(u,.05,1.6,.2,.25),ez((u-.4)/.3),z=66); head(im,'Found at 60 m.','We need 42 m to stop.',fade(u,1.8,4.4,.25,.25),ez((u-2.4)/.3),z=66); T(im,'The normal camera',72,H-124,38,'SemiBold',al=fade(u,2.9,4.5,.3,.25),sh=True); T(im,'never finds them.',72,H-76,38,'SemiBold',al=fade(u,2.9,4.5,.3,.25),sh=True); head(im,'Out of sight.','Still remembered.',fade(u,4.6,5.95,.25,.3),ez((u-4.95)/.3),AMB,z=66); speedo(im,num('ego',k)*3.6); return im
# ------------------------------------------------------------------ B: what works behind it
VX,VY,VW,VH=24,108,1032,528; GY=654; CWD,CHT,GP=509,216,14; KB,KE,SP=26,91,7.5; QX,QY,QW=420,196,1500
sec=lambda k:(k-KB)/SP
NAMES=['Normal camera','Heat camera','Radar','Can we stop?','Your eyes','Memory']; WHAT=['Too dark. It never finds them.','Sees the warmth of a body.','Measures distance and speed in rain.','Compares distance and braking.','A light calls your eyes, then goes quiet.','Out of sight, but not forgotten.']
WHEN=[(.15,1.5),(1.5,2.95),(5.7,sec(GONE)),(2.95,4.3),(4.3,5.7),(sec(GONE),99)]
def cards(im,t,ts):
    n=int(np.clip(round(t),KS[0],KS[-1])); o=D[n]; q1=at(t); X1,Y1=place(t); ahead=X1>0 and t<90; known=t>=n_[0]; hh,ww=184,232; d_=dist(t); ds=num('ds',t); lit=t>=LIT
    for i,nm in enumerate(NAMES):
        a=ez((ts+.55-i*.07)/.3); x=VX+(i%2)*(CWD+GP); y=int(GY+(i//2)*(CHT+GP)+(1-a)*40); hot=ez((ts-WHEN[i][0])/.2)*ez((WHEN[i][1]-ts)/.2)
        if a<=.004 or y+CHT>H: continue
        c=np.empty((hh,ww,3),np.uint8); c[:]=(28,21,18); cx=(q1[0][0]+q1[0][2])/2 if q1 else (1290 if t<60 else 1560)
        if i==0: x0=float(np.clip(cx-330,0,1920-660)); c[:]=cut('rain','raw',t,x0,310,660,660*hh/ww,ww,hh); V='nothing',RED,'too dark for it'
        elif i==1:
            h=np.array(V_['rain']['th'][n-10]); tb=q1[1] if q1 else [330,150,345,200] if t<60 else [420,150,440,200]; sw=150; sh=sw*hh/ww; x0=float(np.clip((tb[0]+tb[2])/2-80,0,480-sw)); y0=float(np.clip((tb[1]+tb[3])/2-sh*.5,0,384-sh)); lo,hi=np.percentile(h[90:330],[2,99.8]); z=cv2.remap(cv2.GaussianBlur(h.astype(np.float32),(0,0),.6),*[g.astype(np.float32) for g in np.meshgrid(x0+np.arange(ww)*sw/ww,y0+np.arange(hh)*sh/hh)],cv2.INTER_CUBIC); z=np.clip((z-lo)/max(hi-lo,1),0,1)**1.35; c[:]=np.clip(np.dstack([z*240+12,z*230+10,z*222+10]),0,255); V=('a person',GR2,'sees their warmth') if q1 else ('out of view',DIM,'they left the picture') if t>GONE else ('looking',DIM,'nobody warm yet')
            if q1: k=ww/sw; cv2.rectangle(c,(int((tb[0]-x0)*k-5),int((tb[1]-y0)*k-5)),(int((tb[2]-x0)*k+5),int((tb[3]-y0)*k+5)),YEL,3,cv2.LINE_AA)
        elif i in(2,5):
            ox,oy=ww//2-14,hh-24; k=(hh-34)/76
            for r in (20,40,60): cv2.ellipse(c,(ox,oy),(int(r*k),int(r*k)),0,205,335,(92,76,68),2,cv2.LINE_AA)
            if i==2:
                u,z,w=[np.array(v) for v in o['rad']]; px,py=(ox+u*k).astype(int),(oy-z*k).astype(int); ok=(px>2)&(px<ww-3)&(py>2)&(py<oy); s=abs(w)>.5
                for a_,b_ in zip(px[ok&~s],py[ok&~s]): cv2.circle(c,(int(a_),int(b_)),1,(168,148,136),-1)
                for a_,b_,v in list(zip(px[ok&s],py[ok&s],w[ok&s]))[:300]: cv2.circle(c,(int(a_),int(b_)),2,(60,170,255) if v<0 else (255,205,100),-1,cv2.LINE_AA)
                v=min((v for v in o['cars'] if v['v']>2),key=lambda v:v['X'][0],default=None); V='listening',DIM,'no car ahead'
                if v: a_,b_=ox-v['X'][1]*k,oy-v['X'][0]*k; cv2.rectangle(c,(int(a_-10),int(b_-13)),(int(a_+10),int(b_+13)),CY,3,cv2.LINE_AA); V=f"{v['X'][0]:.0f} m",CY,f"car ahead, {abs(v['v'])*3.6:.0f} km/h"
            else:
                a_,b_=ox-Y1*k,oy-X1*k
                if known and q1: dot(c,a_,b_,10,YEL if lit else (190,190,185)); V='in view',INK,f'{d_:.0f} m away'
                elif known and ahead: ring(c,a_,b_,13,AMB,4,.8); V='still there',AMB,f'{d_:.0f} m, out of sight'
                else: V=('passed',DIM,'behind us, let go') if known else ('nobody',DIM,'nothing to keep')
            cv2.rectangle(c,(ox-7,oy-1),(ox+7,oy+22),(235,235,235),-1)
        elif i==3:
            ox,oy=88,hh-22; k=(hh-40)/75.; vis=known and ahead; cv2.rectangle(c,(ox-26,8),(ox+26,hh),(52,42,37),-1); yy=int(oy-ds*k); cv2.rectangle(c,(ox-26,yy),(ox+26,oy),(74,98,74) if not vis or d_>ds else (60,84,110),-1); cv2.line(c,(ox-36,yy),(ox+36,yy),(240,240,240),3,cv2.LINE_AA); T(c,f'{ds:.0f} m',ox+46,yy+9,26,'Bold'); cv2.rectangle(c,(ox-8,oy-4),(ox+8,oy+20),(235,235,235),-1)
            if vis: dot(c,ox,oy-d_*k,11,YEL if lit else (190,190,185))
            V=(f'{d_:.0f} m',YEL if lit else INK,f'we need {ds:.0f} m' if d_>ds else 'light came at 60 m') if vis else ('free',GR2,f'we need {ds:.0f} m')
        else:
            ex,ey,ph=eye(t); k=ww/1300.; f=lambda X_,Y_: ((X_-620)*k,(Y_-600)*k+hh*.5); a_,b_=f(ex,ey)
            if q1 and lit:
                x_,y_=f((q1[0][0]+q1[0][2])/2,(q1[0][1]+q1[0][3])/2)
                if ph<1:
                    for g in (.3,.48,.66,.82): dot(c,a_+(x_-a_)*g,b_+(y_-b_)*g,3+3*g,YEL)
                dot(c,x_,y_,11,YEL if ph<1 else GR2)
            dot(c,a_,b_,19,(255,255,255),3); dot(c,a_,b_,4,(255,255,255)); V=('quiet',DIM,'nothing to show') if not lit else ('look here',YEL,'eye simulated') if ph<1 else ('seen',GR2,'so it goes quiet')
        L=np.empty((CHT,CWD,3),np.uint8); L[:]=CARD; m=rmask(ww,hh,12)[...,None]; r=L[16:16+hh,16:16+ww]; r[:]=(r*(1-m)+c*m).astype(np.uint8); X=16+ww+20; T(L,nm,X,58,29,'SemiBold',(206,196,188)); z=54
        while wid(V[0],z,'Bold',True)>CWD-X-10: z-=2
        T(L,V[0],X,122,z,'Bold',V[1],disp=True); z=25
        while wid(V[2],z,'Medium')>CWD-X-8: z-=1
        T(L,V[2],X,166,z,'Medium',INK); m=rmask(CWD,CHT,20)[...,None]*a*(.86+.14*hot); r=im[y:y+CHT,x:x+CWD]; r[:]=(r*(1-m)+L*m).astype(np.uint8)
        if hot>0: rrect(im,x-3,y-3,CWD+6,CHT+6,22,YEL,hot,line=5)
def eye(t):
    """a played eye: on the road, 0.7 s after the call it goes to the person"""
    a=(860+30*np.sin(t*.21),640+14*np.sin(t*.33)); p=ez((t-LIT-13.)/2.5); q=at(min(max(t,n_[0]),GONE)); b=((q[0][0]+q[0][2])/2,(q[0][1]+q[0][3])/2); p*=1-(ez((t-GONE-1)/3.) if t>GONE else 0); return a[0]*(1-p)+b[0]*p,a[1]*(1-p)+b[1]*p,1 if t>LIT+15.5 else 0
def view_small(im,t,x,y,w,h):
    p=cut('rain','view',t,QX,QY,QW,QW*h/w,int(w),int(h)); lights(p,t,QX,QY,w/QW,.95); m=rmask(int(w),int(h),20)[...,None]; r=im[int(y):int(y)+int(h),int(x):int(x)+int(w)]; r[:]=(r*(1-m)+p*m).astype(np.uint8)
TB=round((1.+sec(KE))*30)/30
def B(ts):
    im=np.empty((H,W,3),np.uint8); im[:]=BG
    if ts<1.:
        e=ez(ts/.85); k0,a0,b0,w0,h0=camA(TA-T1_); k=k0+(KB-k0)*ez(ts/.95); f=lambda a,b: a+(b-a)*e; ow,oh=int(f(W,VW)),int(f(H,VH)); ox,oy=int(f(0,VX)),int(f(0,VY)); p=cut('rain','view',k,f(a0,QX),f(b0,QY),f(w0,QW),f(h0,QW*VH/VW),ow,oh); m=rmask(ow,oh,int(1+19*e))[...,None]; r=im[oy:oy+oh,ox:ox+ow]; r[:]=(r*(1-m)+p[:r.shape[0],:r.shape[1]]*m).astype(np.uint8); T(im,'The same moment, a bit slower',VX+4,78,46,'SemiBold',al=ez((ts-.45)/.4),disp=True); return im
    s=ts-1.; t=min(KB+s*SP,KE); view_small(im,t,VX,VY,VW,VH); T(im,'The same moment, a bit slower',VX+4,78,46,'SemiBold',al=1-ez((s-1.3)/.25),disp=True); T(im,'What works behind it',VX+4,78,46,'SemiBold',al=ez((s-1.5)/.3),disp=True); T(im,f"{num('ego',t)*3.6:.0f} km/h",VX+VW-4,78,46,'Bold',INK,an='r',disp=True); cards(im,t,s)
    for i,(p,q) in enumerate(WHEN):
        al=ez((s-p-.05)/.18)*ez((min(q,20)-s)/.15)
        if al>0: g=np.linspace(0,.85,150)[:,None,None]*al; r=im[VY+VH-150:VY+VH,VX:VX+VW]; keep=rmask(VW,VH,20)[-150:,:,None]>.5; r[:]=np.where(keep,(r*(1-g)).astype(np.uint8),r); T(im,WHAT[i],VX+VW/2,VY+VH-34,40,'SemiBold',al=al,an='c')
    return im
# ------------------------------------------------------------------ C: numbers
TC=8.4
def base():
    im=np.empty((H,W,3),np.uint8); im[:]=BG; return im
def bar(im,y,name,v,c,ts,al,big=False):
    a=ez(ts/.3)*al; x0,w=72,W-144; p=out(ts/1.); T(im,name,x0,y,50 if big else 42,'Bold' if big else 'SemiBold',al=a); T(im,f'{v*p:.0f}%',x0+w,y,112 if big else 66,'Bold',c=c,al=a,an='r',disp=True); hh=34 if big else 22; rrect(im,x0,y+28,w,hh,hh//2,(58,47,42),a); q=w*v/100*p
    if q>36: rrect(im,x0,y+28,q,hh,hh//2,c,a)
GREY=(200,190,182); C1=4.65
def C(ts):
    im=base(); al=1-ez((ts-C1+.25)/.25)
    if al>0:
        T(im,'People found at night',72,140,76,'Bold',al=al*ez(ts/.3),disp=True); T(im,'ten real drives, rain and dry',72,200,38,'Medium',DIM,al=al*ez((ts-.1)/.3))
        bar(im,318,'Normal camera',42,GREY,ts-.25,al); bar(im,452,'Heat camera',81,CY,ts-.5,al); bar(im,626,'Everything together',86,YEL,ts-.75,al,True)
        e=ts-1.75; a=ez(e/.35)*al; T(im,'In falling snow',72,832,62,'Bold',al=a,disp=True); T(im,'drives it had never seen',72,888,38,'Medium',DIM,al=a); T(im,'40%',72,1064,150,'Bold',GREY,al=a,disp=True); T(im,'normal camera',78,1118,36,'Medium',GREY,al=a); b=ez((e-.4)/.35)*al; T(im,'66%',520,1064,150,'Bold',YEL,al=b,disp=True); T(im,'everything together',526,1118,36,'Medium',INK,al=b)
        a=ez((ts-.6)/.4)*al; T(im,'The ten drives were also used while building.',72,1250,28,'Medium',DIM,al=a); T(im,'Snow: one try, 11 people. Same limit for false alarms.',72,1290,28,'Medium',DIM,al=a)
    else:
        u=ts-C1; T(im,'What each part did',72,140,76,'Bold',al=ez(u/.3),disp=True)
        for i,(n,h_,l1,l2,c) in enumerate((('105 m','Radar','found a car hidden behind','headlights, in night rain',CY),('20 of 35','Memory','times the right place of a','person beside the car',AMB),('0.11 s','My laptop','from picture to screen,','with a recorded drive',GR2))):
            e=u-.1-.18*i; a=ez(e/.3); y=214+i*264; rrect(im,48,y,W-96,240,26,CARD,a); T(im,n,84,y+156,104 if i!=1 else 96,'Bold',c,al=a,disp=True); T(im,h_,548,y+80,44,'Bold',al=a); T(im,l1,548,y+134,33,'Medium',INK,al=a); T(im,l2,548,y+178,33,'Medium',INK,al=a)
        T(im,'The quality improves',W/2,1138,60,'Bold',GR2,al=ez((u-1.1)/.4),an='c',disp=True); T(im,'stage by stage.',W/2,1212,60,'Bold',GR2,al=ez((u-1.1)/.4),an='c',disp=True)
    return im
# ------------------------------------------------------------------ D: the eyes
TD=4.6
def Ds(ts):
    t=61+ts*3.; w=520; h=650; pp=[(lambda z:(z[0][0]+z[0][2])/2)(at(v)) for v in(61,68,74.8)]; px=float(np.interp(t,[61,68,74.8],pp)); x0,y0=float(np.clip(px-w*.66,0,1920-w)),270; im=cut('rain','view',t,x0,y0,w,h,W,H); s=W/w; body(im,t,x0,y0,s,.92); g=np.ones((H,1,1),np.float32); g[:430]=np.linspace(.25,1,430)[:,None,None]; g[840:]=np.linspace(1,.12,H-840)[:,None,None]; im=(im*g).astype(np.uint8); q=at(t); b=q[0]; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2-y0)*s; r=(b[3]-b[1])*.72*s+14; on=.6; go,seen=1.45,2.0; a=ez((ts-on)/.3); done=ez((ts-seen)/.35); p=ez((ts-go)/.42); ex,ey=(250+10*np.sin(ts*3))*(1-p)+x*p,(840+6*np.sin(ts*4))*(1-p)+y*p
    if a>0:
        if done<1: ring(im,x,y,r*(1+1.*(1-out((ts-on)/.5))),YEL,5,.8*a*(1-done)) if done<.6 else None; side(im,YEL,.45*a*(1-done),200,y)
        if ts<seen:
            for k,f in enumerate((.2,.35,.5,.65,.8)):
                v=ez((ts-on-.12*k)/.2); fl=.55+.45*np.sin((ts*7-k)*1.1)
                if v>0 and p<.6: dot(im,ex+(x-ex)*f,ey+(y-ey)*f,(4+7*f)*v,tuple(z*fl for z in YEL))
        if done>0: ring(im,x,y,r,tuple(v*done for v in GRN),3,.0); dot(im,x-r*.8,y-r*.8,13*done,GRN); cv2.polylines(im,[np.int32([[x-r*.8-6,y-r*.8],[x-r*.8-1,y-r*.8+5],[x-r*.8+7,y-r*.8-6]])],False,(22,40,20),3,cv2.LINE_AA) if done>.7 else None
    dot(im,ex,ey,30,(255,255,255),4); dot(im,ex,ey,6,(255,255,255)); T(im,'your eyes',ex-62,ey+82,38,'SemiBold',al=1-ez((ts-go+.2)/.2),sh=True)
    T(im,'A soft light guides your eyes.',72,150,66,'Bold',al=ez(ts/.3),disp=True,sh=True); T(im,'Once you have seen it, it goes quiet.',72,218,46,'SemiBold',GR2,al=ez((ts-seen)/.3),sh=True,disp=True)
    a=ez((ts-2.2)/.3); b=ez((ts-2.5)/.3); T(im,'Time until I saw the person',72,1010,38,'SemiBold',al=a,sh=True); T(im,'1.41 s',72,1132,116,'Bold',GREY,al=a,disp=True,sh=True); T(im,'plain camera picture',78,1180,34,'Medium',INK,al=a,sh=True)
    T(im,'0.93 s',540,1132,116,'Bold',YEL,al=b,disp=True,sh=True); T(im,'with the system',546,1180,34,'Medium',INK,al=b,sh=True); T(im,'First small test: only me, 60 night scenes on a screen.',72,1264,28,'Medium',DIM,al=a,sh=True); T(im,'The eye movement here is simulated.',72,1302,28,'Medium',DIM,al=a,sh=True); return im
# ------------------------------------------------------------------ E: the stage
TE=5.7
def E(ts):
    im=base(); t=2+ts*6; p=cut('dry','view',t,480,0,960,1200,W,H).astype(np.float32); im=np.clip(im+p*.24*ez(ts/.6),0,255).astype(np.uint8); a=fade(ts,.1,2.45,.45,.35)
    T(im,'This is not some new invention.',W/2,570,64,'Bold',al=a,an='c',disp=True); b=min(a,ez((ts-.7)/.45)); T(im,'It is about making night drives',W/2,690,58,'SemiBold',INK,al=b,an='c',disp=True); T(im,'safer and more comfortable.',W/2,766,58,'SemiBold',YEL,al=b,an='c',disp=True)
    u=ts-2.45; A_=lambda s_: ez((u-s_)/.4)
    T(im,'Night Confidence',W/2,210,54,'SemiBold',INK,al=A_(0),an='c',disp=True); T(im,'Stage 7',W/2,390,190,'Bold',YEL,al=A_(.05),an='c',disp=True)
    T(im,'The next stages',W/2,520,42,'Medium',GREY,al=A_(.55),an='c',disp=True); T(im,'Animals, and country roads',W/2,600,56,'Bold',al=A_(.6),an='c',disp=True); T(im,'where the eyes are completely blind.',W/2,672,56,'Bold',al=A_(.6),an='c',disp=True)
    for i,q in enumerate(DEERS):
        v=A_(.75+.08*i); x,y=int(72+i*240),744
        if v>0: rm=rmask(216,162,14)[...,None]*v; o=im[y:y+162,x:x+216]; o[:]=(o*(1-rm)+q*rm).astype(np.uint8)
    T(im,'Saga Dileep Sai',W/2,1020,50,'Bold',al=A_(.9),an='c',disp=True); T(im,'M.Sc. student, RWTH Aachen. Independent project.',W/2,1072,33,'Medium',INK,al=A_(.9),an='c')
    for i,l in enumerate(('Recordings: DSERT-RoLL dataset, CC BY 4.0, processed. Deer: Cacophony Project.','Distances recalculated afterwards. Built with the help of AI tools.','Research prototype, not for use on the road.')): T(im,l,W/2,1220+i*38,26,'Medium',DIM,al=A_(.2),an='c')
    return im
DEERS=np.load('deer.npy')
SC=dict(A=(A,TA),B=(B,TB),C=(C,TC),D=(Ds,TD),E=(E,TE))
def soft(f,T_,a,b):
    def g(ts): v=(ez(ts/a) if a else 1)*(ez((T_-ts)/b) if b else 1); im=f(ts); return im if v>.997 else cv2.addWeighted(im,v,base(),1-v,0)
    return g
SC={k:(soft(f,t,*{'A':(0,0),'B':(0,.3),'C':(0,.3),'D':(.35,.3),'E':(.3,.7)}[k]),t) for k,(f,t) in SC.items()}
def cover():
    """the same moment twice: what the normal camera sees, and Night Confidence"""
    k=76; h2=H//2; w=640; h=w*h2/W; x0,y0=1265,385; out=np.zeros((H,W,3),np.uint8); s_=W/w
    out[:h2]=cut('rain','raw',k,x0,y0,w,h,W,h2); b=cut('rain','view',k,x0,y0,w,h,W,h2); lights(b,k,x0,y0,s_,1.2,num_=False); out[h2:]=b; out[h2-3:h2+3]=(235,235,235)
    T(out,'53 km/h. Heavy rain.',72,130,66,'SemiBold',disp=True,sh=True); T(out,'Someone is walking here.',72,212,66,'SemiBold',c=YEL,disp=True,sh=True); T(out,'normal camera',72,h2-46,32,'SemiBold',sh=True); T(out,'the same second, Night Confidence',72,H-52,32,'SemiBold',sh=True); return out
if __name__=='__main__':
    if sys.argv[1]=='still':
        S=[]
        for q in sys.argv[2].split(','): S.append(SC[q[0]][0](float(q[1:])))
        n=int(sys.argv[3]) if len(sys.argv)>3 else 4; S+=[S[0]*0]*(-len(S)%n); S=[cv2.resize(s,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA) for s in S]; cv2.imwrite('st.jpg',np.vstack([np.hstack(S[i:i+n]) for i in range(0,len(S),n)]),[1,90])
    elif sys.argv[1]=='cover': cv2.imwrite('Night_Confidence_Stage_7_Cover.png',cover())
    else:
        for q in sys.argv[1]: f,t=SC[q]; write('sc_'+q,round(t*FPS),f)
