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
    i=int(t); f=t-i; b=q[0]
    for k,v in ((i,1-f),(i+1,f)):
        p=at(min(max(k,n_[0]),n_[-1]))
        if v<.03 or p is None or k-10>=len(V_['rain']['th']): continue
        tb=p[1]; w,h=tb[2]-tb[0],tb[3]-tb[1]; e=np.array([tb[0]-.45*w,tb[1]-.18*h,tb[2]+.45*w,tb[3]+.18*h]); H_=V_['rain']['th'][k-10]; g=np.meshgrid(np.linspace(e[0],e[2],60),np.linspace(e[1],e[3],90)); z=cv2.remap(np.array(H_),g[0].astype(np.float32),g[1].astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); lo,hi=np.percentile(z,25),np.percentile(z,99); m=np.clip((z-lo-.3*(hi-lo))/max(.45*(hi-lo),3),0,1); m*=np.clip(np.minimum(np.linspace(0,8,60),np.linspace(8,0,60)),0,1)[None]*np.clip(np.minimum(np.linspace(0,10,90),np.linspace(10,0,90)),0,1)[:,None]
        W0,H0=b[2]-b[0],b[3]-b[1]; X,Y=(b[0]-.45*W0-x0)*s,(b[1]-.18*H0-y0)*s; ww,hh=max(int(W0*1.9*s),4),max(int(H0*1.36*s),4); put(im,(np.full((hh,ww,3),(214,240,255),np.float32),cv2.resize(m,(ww,hh))),X,Y,al*v)
YEL=(0,205,255); AMB=(40,170,255); CY=(255,205,70); GR2=(120,235,110)
def tag(im,s,x,y,c,al=1.,z=34):
    w=wid(s,z,'Bold')+32; x=float(np.clip(x-w/2,14,im.shape[1]-w-14)); rrect(im,x,y-50,w,52,13,c,al); T(im,s,x+16,y-13,z,'Bold',(22,16,12),al)
def side(im,c,al,w0=230,y=None):
    h,w=im.shape[:2]; y=h*.45 if y is None else y; g=(np.exp(-((np.arange(h)-y)/(h*.23))**2)[:,None]*np.linspace(0,1,w0)[None]**1.8*al).astype(np.float32)[...,None]; r=im[:,-w0:]; r[:]=np.clip(r*(1-g*.75)+np.float32(c)*g,0,255).astype(np.uint8)
def lights(im,t,x0,y0,s,big=1.,on=1.,num_=True,mem=True):
    q=at(t)
    if q:
        b=q[0]; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2-y0)*s; r=max((b[3]-b[1])*.72*s+10*big,20*big); a=ez((t-LIT)/3.)*on; body(im,t,x0,y0,s,.75*ez((t-n_[0])/4.))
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
TA,T1_=10.4,3.4
DV=json.load(open('dry.json'))
def A(ts):
    if ts<T1_:
        k=2+ts*10; w=960-40*ts; h=w*1.25; x0,y0=960-w/2+20,(1200-h)*.5; sw=(ts-1.25)/1.; im=cut('dry','view',k,x0,y0,w,h,W,H) if sw>0 else None; ra=cut('dry','raw',k,x0,y0,w,h,W,H) if sw<1.3 else None
        if ra is not None:
            if im is None: im=ra
            else: e=ez(sw)*(W+520)-260; m=np.clip((e-np.arange(W,dtype=np.float32))/240+.5,0,1)[None,:,None]; im=(ra*(1-m)+im*m).astype(np.uint8)
        shade(im,.35,.4); head(im,'70 km/h.','This is all a camera sees.',fade(ts,-1,1.45,.1,.3)); head(im,'The same road,','with Night Confidence.',fade(ts,1.85,T1_+1,.35)); speedo(im,float(np.interp(k,range(len(DV)),[o['ego']*3.6 for o in DV]))); return im
    u=ts-T1_; k=34+u*10; p=ez((u-1.2)/3.2); w=900-150*ez((u-1.)/2.6)+90*ez((u-4.6)/1.2); h=w*1.25; cx=1090+(1920-w/2-1090)*p; cy=590; x0,y0=float(np.clip(cx-w/2,0,1920-w)),float(np.clip(cy-h/2,0,1200-h)); im=cut('rain','view',k,x0,y0,w,h,W,H); shade(im,.6+.32*ez((u-4.45)/.3),.45); lights(im,k,x0,y0,W/w,1.15)
    head(im,'57 km/h. Heavy rain.','Someone is walking here.',fade(u,.05,1.75,.25,.3),ez((u-.45)/.3)); head(im,'Found at 60 m.','We need 42 m to stop.',fade(u,1.95,4.45,.3,.25),ez((u-2.5)/.3)); T(im,'The normal camera never finds them.',72,H-150,32,'SemiBold',al=fade(u,2.9,4.6,.3,.25),sh=True); head(im,'Out of sight.','Still remembered.',fade(u,4.65,TA+1,.25),ez((u-5.1)/.3),AMB); speedo(im,num('ego',k)*3.6); return im
# ------------------------------------------------------------------ B: what works behind it
VX,VY,VW,VH=24,124,1032,602; GY=772; CWD,CHT,GP=334,268,15; KB,KE,SP=26,100,7.5
sec=lambda k:(k-KB)/SP
NAMES=['Normal camera','Heat camera','Radar','Can we stop?','Your eyes','Memory']; WHAT=['Needs light. In this rain it never finds them.','Needs no light. It sees the warmth of a body.','Measures distance and speed, also in rain and dark.','Compares the distance with our braking distance.','A soft light calls your eyes. Seen it? It goes quiet.','Gone from every camera. The system still knows where.']
WHEN=[(.15,1.55),(1.55,2.95),(5.65,sec(GONE)),(2.95,4.3),(4.3,5.65),(sec(GONE),99)]
def cards(im,t,ts,al=1.,rise=0.):
    n=int(np.clip(round(t),KS[0],KS[-1])); o=D[n]; q1=at(t); p=next((q for q in o['P'] if q['id']==1),None); act=next((i for i,(a,b) in enumerate(WHEN) if a<=ts<b),-1); X1,Y1=place(t); ahead=X1>0 and t<90; known=t>=n_[0]
    for i,nm in enumerate(NAMES):
        a=al*ez((ts+.55-i*.07)/.3); x=VX+(i%3)*(CWD+GP); y=GY+(i//3)*(CHT+GP)+(1-a)*40; hot=ez((ts-WHEN[i][0])/.2)*ez((WHEN[i][1]-ts)/.2); rrect(im,x,y,CWD,CHT,18,CARD,a); X,Y=int(x),int(y); c=im[Y+52:Y+CHT-8,X+8:X+CWD-8]; hh,ww=c.shape[:2]; st,sc='',DIM
        if a>.5 and hh==CHT-60:
            cx=(q1[0][0]+q1[0][2])/2 if q1 else (1290 if t<60 else 1500)
            if i==0: x0=float(np.clip(cx-560,0,920)); c[:]=cut('rain','raw',t,x0,260,1000,1000*hh/ww,ww,hh); st,sc='nothing',RED
            elif i==1:
                h=np.array(V_['rain']['th'][n-10]); tb=q1[1] if q1 else [330,150,345,200] if t<60 else [420,150,440,200]; sw=230; sh=sw*hh/ww; x0=float(np.clip((tb[0]+tb[2])/2-135,0,480-sw)); y0=float(np.clip((tb[1]+tb[3])/2-sh*.5,0,384-sh)); lo,hi=np.percentile(h[90:330],[2,99.8]); z=cv2.remap(h,*[g.astype(np.float32) for g in np.meshgrid(x0+np.arange(ww)*sw/ww,y0+np.arange(hh)*sh/hh)],cv2.INTER_CUBIC); z=np.clip((z.astype(np.float32)-lo)/max(hi-lo,1),0,1)**1.1; c[:]=np.clip(np.dstack([z*240+12,z*230+10,z*222+10]),0,255); st,sc=('sees them',GR2) if q1 else ('left the picture',DIM) if t>GONE else ('nothing yet',DIM)
                if q1: k=ww/sw; cv2.rectangle(c,(int((tb[0]-x0)*k-4),int((tb[1]-y0)*k-4)),(int((tb[2]-x0)*k+4),int((tb[3]-y0)*k+4)),YEL,2,cv2.LINE_AA)
            elif i in(2,5):
                c[:]=(28,21,18); ox,oy=ww//2-20,hh-26; R=82 if i==2 else 72; k=(hh-40)/R
                for r in (20,40,60): cv2.ellipse(c,(ox,oy),(int(r*k),int(r*k)),0,205,335,LINE,1,cv2.LINE_AA); T(c,f'{r} m',ox-int(r*k*.86)-34,oy-int(r*k*.5)+4,13,'Medium',(130,120,112))
                if i==2:
                    u,z,w=[np.array(v) for v in o['rad']]; px,py=(ox+u*k).astype(int),(oy-z*k).astype(int); ok=(px>1)&(px<ww-2)&(py>1)&(py<oy); s=abs(w)>.5; c[py[ok&~s],px[ok&~s]]=(168,148,136)
                    for a_,b_,v in list(zip(px[ok&s],py[ok&s],w[ok&s]))[:300]: cv2.circle(c,(int(a_),int(b_)),2,(60,170,255) if v<0 else (255,205,100),-1,cv2.LINE_AA)
                    v=min((v for v in o['cars'] if v['v']>2),key=lambda v:v['X'][0],default=None)
                    if v: a_,b_=ox-v['X'][1]*k,oy-v['X'][0]*k; cv2.rectangle(c,(int(a_-7),int(b_-10)),(int(a_+7),int(b_+10)),CY,2,cv2.LINE_AA); T(c,f"car {v['X'][0]:.0f} m, {abs(v['v'])*3.6:.0f} km/h",a_+14,b_+5,17,'Bold',CY)
                    st,sc=f"{len(u)} echoes",INK
                cv2.rectangle(c,(ox-5,oy-1),(ox+5,oy+18),(225,225,225),-1)
                if i==5:
                    a_,b_=ox-Y1*k,oy-X1*k
                    if known and q1: dot(c,a_,b_,8,YEL if t>=LIT else (190,190,185)); st,sc='in view',DIM
                    elif known and ahead: ring(c,a_,b_,11,AMB,3,.7); st,sc=f'remembered, {dist(t):.0f} m',AMB
                    else: st,sc=('behind us, let go',DIM) if known else ('nobody yet',DIM)
            elif i==3:
                c[:]=CARD; ds=num('ds',t); d_=dist(t); vis=known and ahead; T(c,f'{d_:.0f} m' if vis else 'free',10,64,58,'Bold',(YEL if t>=LIT else INK) if vis else INK,disp=True); T(c,'to them' if vis else 'nobody ahead',12,92,19,'Medium',DIM); T(c,f'{ds:.0f} m',ww-12,64,58,'Bold',INK,an='r',disp=True); T(c,'we need to stop',ww-12,92,19,'Medium',DIM,an='r'); L_=ww-28; cv2.rectangle(c,(14,130),(14+L_,142),(76,64,58),-1); cv2.rectangle(c,(14,130),(14+int(L_*min(ds/80,1)),142),(225,225,225),-1)
                if vis: dot(c,14+L_*min(d_/80,1),136,11,YEL if t>=LIT else (190,190,185)); T(c,f"{d_/max(num('ego',t),1):.1f} s away at {num('ego',t)*3.6:.0f} km/h",ww/2,180,20,'Medium',INK,an='c')
                st,sc=(('yes',GR2) if d_>ds else ('warned in time',GR2)) if vis else ('',DIM)
            elif i==4:
                c[:]=(28,21,18); ex,ey,ph=eye(t); k=ww/1920; oy=(hh-1200*k)/2
                if q1 and t>=LIT:
                    x_,y_=((q1[0][0]+q1[0][2])/2)*k,((q1[0][1]+q1[0][3])/2)*k+oy
                    if ph<1:
                        for f in (.25,.42,.59,.76): dot(c,ex*k+(x_-ex*k)*f,ey*k+oy+(y_-ey*k-oy)*f,2+3*f,YEL)
                    dot(c,x_,y_,8,YEL if ph<1 else GR2)
                dot(c,ex*k,ey*k+oy,15,(255,255,255),2); dot(c,ex*k,ey*k+oy,3,(255,255,255)); T(c,'eye simulated here',ww-8,hh-8,15,'Medium',(140,130,122),an='r'); st,sc=('nothing to call',DIM) if t<LIT else ('look there',YEL) if ph<1 else ('seen, now quiet',GR2)
            im[Y+CHT-22:Y+CHT,X:X+CWD]=np.where(rmask(CWD,CHT,18)[-22:,:,None]>.5,im[Y+CHT-22:Y+CHT,X:X+CWD],np.uint8(BG))
        T(im,nm,x+16,y+34,21,'Bold',al=a); T(im,st,x+CWD-14,y+34,17,'SemiBold',c=sc,al=a,an='r')
        if hot>0: rrect(im,x-3,y-3,CWD+6,CHT+6,20,YEL,hot,line=4)
def eye(t):
    """a played eye: on the road, 0.7 s after the call it goes to the person"""
    a=(860+30*np.sin(t*.21),640+14*np.sin(t*.33)); p=ez((t-LIT-13.)/2.5); q=at(min(max(t,n_[0]),GONE)); b=((q[0][0]+q[0][2])/2,(q[0][1]+q[0][3])/2); p*=1-(ez((t-GONE-1)/3.) if t>GONE else 0); return a[0]*(1-p)+b[0]*p,a[1]*(1-p)+b[1]*p,1 if t>LIT+15.5 else 0
def view_small(im,t,x,y,w,h):
    y0=(1200-1920*h/w)/2; p=cut('rain','view',t,0,y0,1920,1920*h/w,int(w),int(h)); lights(p,t,0,y0,w/1920,.8); m=rmask(int(w),int(h),20)[...,None]; r=im[int(y):int(y)+int(h),int(x):int(x)+int(w)]; r[:]=(r*(1-m)+p*m).astype(np.uint8)
TB=1.+sec(KE)
def B(ts):
    im=np.empty((H,W,3),np.uint8); im[:]=BG
    if ts<1.:
        e=ez(ts/.85); k=103.7+(KB-103.7)*ez(ts/.95); w0=840; h0=1050; f=lambda a,b: a+(b-a)*e; ow,oh=int(f(W,VW)),int(f(H,VH)); ox,oy=f(0,VX),f(0,VY); p=cut('rain','view',k,f(1080,0),f(65,(1200-1920*VH/VW)/2),f(w0,1920),f(h0,1920*VH/VW),ow,oh); m=rmask(ow,oh,int(1+19*e))[...,None]; r=im[int(oy):int(oy)+oh,int(ox):int(ox)+ow]; r[:]=(r*(1-m)+p[:r.shape[0],:r.shape[1]]*m).astype(np.uint8); T(im,'The same moment, a bit slower.',VX+4,86,40,'SemiBold',al=ez((ts-.45)/.4),disp=True); return im
    s=ts-1.; t=min(KB+s*SP,KE); view_small(im,t,VX,VY,VW,VH); T(im,'The same moment, a bit slower.',VX+4,86,40,'SemiBold',al=1-ez((s-1.3)/.25),disp=True); T(im,'What works behind it.',VX+4,86,40,'SemiBold',al=ez((s-1.5)/.3),disp=True); T(im,f"{num('ego',t)*3.6:.0f} km/h",VX+VW-4,86,40,'Bold',INK,an='r',disp=True); cards(im,t,s)
    for i,(p,q) in enumerate(WHEN):
        al=ez((s-p-.05)/.18)*ez((min(q,20)-s)/.15)
        if al>0: z=30; g=np.linspace(0,.78,130)[:,None,None]*al; r=im[VY+VH-130:VY+VH,VX:VX+VW]; keep=rmask(VW,VH,20)[-130:,:,None]>.5; r[:]=np.where(keep,(r*(1-g)).astype(np.uint8),r); T(im,WHAT[i],VX+VW/2,VY+VH-30,z,'SemiBold',al=al,an='c')
    return im
# ------------------------------------------------------------------ C: numbers
TC=7.8
def base():
    im=np.empty((H,W,3),np.uint8); im[:]=BG; return im
def bar(im,y,name,v,c,ts,big=False):
    a=ez(ts/.3); x0,w=72,W-144; p=out(ts/1.1); z=36 if not big else 44; T(im,name,x0,y,z,'SemiBold' if not big else 'Bold',al=a); T(im,f'{v*p:.0f}%',x0+w,y,z+(10 if not big else 34),'Bold',c=c,al=a,an='r',disp=True); rrect(im,x0,y+22,w,16 if not big else 24,8 if not big else 12,(58,47,42),a); q=w*v/100*p
    if q>26: rrect(im,x0,y+22,q,16 if not big else 24,8 if not big else 12,c,a)
def C(ts):
    im=base(); a=ez(ts/.4); T(im,'The numbers so far',72,146,64,'Bold',al=a,disp=True); T(im,'People found on ten real night drives, rain and dry',72,200,31,'Medium',DIM,al=ez((ts-.2)/.3))
    bar(im,300,'Normal camera',42,(190,180,172),ts-.4); bar(im,404,'Heat camera',81,CY,ts-.8); bar(im,522,'Heat, camera, radar, memory',86,YEL,ts-1.2,True)
    for i,(n,h_,l1,l2) in enumerate((('105 m','Radar','found a car hidden behind','headlights, in night rain'),('20 of 35','Memory','times the right place of','a person beside the car'),('0.11 s','Live on my laptop','from picture to screen,','with a recorded drive'))):
        e=ts-2.3-.25*i; al=ez(e/.4); x=72+i*320; y=622; rrect(im,x,y,296,200,20,CARD,al); T(im,n,x+22,y+80,52,'Bold',(CY,AMB,GR2)[i],al=al,disp=True); T(im,h_,x+22,y+118,21,'Bold',al=al); T(im,l1,x+22,y+148,20,'Medium',DIM,al=al); T(im,l2,x+22,y+174,20,'Medium',DIM,al=al)
    e=ts-3.6; al=ez(e/.4); T(im,'Then a test on 32 drives it had never seen',72,912,36,'SemiBold',al=al,disp=True); T(im,'People found in falling snow',72,958,30,'Medium',DIM,al=al); T(im,'40%',72,1076,104,'Bold',(190,180,172),al=al,disp=True); T(im,'camera alone',76,1116,25,'Medium',DIM,al=al); b=ez((e-.4)/.4); T(im,'66%',400,1076,104,'Bold',YEL,al=b,disp=True); T(im,'everything together',404,1116,25,'Medium',DIM,al=b)
    T(im,'The quality improves stage by stage.',72,1212,40,'Bold',GR2,al=ez((ts-5.)/.5),disp=True)
    T(im,'First ten drives were also used while building. Snow test: rules fixed before, one try, 11 people.',72,1288,21,'Regular',(150,138,130),al=ez((ts-.9)/.4)); T(im,'Same limit for false alarms. Details and failures: GitHub.',72,1316,21,'Regular',(150,138,130),al=ez((ts-.9)/.4)); return im
# ------------------------------------------------------------------ D: the eyes
TD=4.4
def Ds(ts):
    t=LIT+1+ts*4.; w=640; h=800; x0,y0=940+ts*14,170; im=cut('rain','view',t,x0,y0,w,h,W,H); s=W/w; body(im,t,x0,y0,s,.75); g=np.ones((H,1,1),np.float32); g[:430]=np.linspace(.2,1,430)[:,None,None]; g[820:]=np.linspace(1,.12,H-820)[:,None,None]; im=(im*g).astype(np.uint8); q=at(t); b=q[0]; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2-y0)*s; r=(b[3]-b[1])*.72*s+14; on=.6; go,seen=1.45,2.0; a=ez((ts-on)/.3); done=ez((ts-seen)/.35); p=ez((ts-go)/.42); ex,ey=(300+10*np.sin(ts*3))*(1-p)+x*p,(800+6*np.sin(ts*4))*(1-p)+y*p
    if a>0:
        if done<1: ring(im,x,y,r*(1+1.*(1-out((ts-on)/.5))),YEL,5,.8*a*(1-done)) if done<.6 else None; side(im,YEL,.45*a*(1-done),200,y)
        if ts<seen:
            for k,f in enumerate((.2,.35,.5,.65,.8)):
                v=ez((ts-on-.12*k)/.2); fl=.55+.45*np.sin((ts*7-k)*1.1)
                if v>0 and p<.6: dot(im,ex+(x-ex)*f,ey+(y-ey)*f,(4+7*f)*v,tuple(z*fl for z in YEL))
        if done>0: ring(im,x,y,r,tuple(v*done for v in GRN),3,.0); dot(im,x-r*.8,y-r*.8,13*done,GRN); cv2.polylines(im,[np.int32([[x-r*.8-6,y-r*.8],[x-r*.8-1,y-r*.8+5],[x-r*.8+7,y-r*.8-6]])],False,(22,40,20),3,cv2.LINE_AA) if done>.7 else None
    dot(im,ex,ey,24,(255,255,255),3); dot(im,ex,ey,5,(255,255,255)); T(im,'your eyes',ex+36,ey+9,24,'SemiBold',al=1-ez((ts-go+.2)/.2),sh=True)
    T(im,'A soft light guides your eyes.',72,150,60,'Bold',al=ez(ts/.4),disp=True,sh=True); T(im,'Once you have seen it, it goes quiet.',72,208,34,'SemiBold',GRN,al=ez((ts-seen)/.3),sh=True)
    a=ez((ts-2.2)/.4); v=.93; T(im,'1.41 s',72,1108,92,'Bold',(170,160,152),al=a,disp=True,sh=True); T(im,'plain camera picture',76,1150,26,'Medium',DIM,al=a,sh=True); b=ez((ts-2.6)/.4)
    T(im,f'{v:.2f} s',470,1108,92,'Bold',YEL,al=b,disp=True,sh=True); T(im,'with the system, until I saw the person',474,1150,26,'Medium',INK,al=b,sh=True); T(im,'First test: one driver (me), 60 night scenes on a screen. Too early to call it proof.',72,1270,23,'Medium',DIM,al=a,sh=True); T(im,'Eye movement in this clip is simulated.',72,1302,23,'Medium',DIM,al=a,sh=True); return im
# ------------------------------------------------------------------ E: the stage
TE=5.8
def E(ts):
    im=base(); t=2+ts*6; p=cut('dry','view',t,480,0,960,1200,W,H).astype(np.float32); im=np.clip(im+p*.24*ez(ts/.6),0,255).astype(np.uint8); a=fade(ts,.1,2.45,.45,.35)
    T(im,'This is not some new invention.',W/2,600,50,'Bold',al=a,an='c',disp=True); b=min(a,ez((ts-.7)/.45)); T(im,'It is about making night drives',W/2,690,46,'SemiBold',INK,al=b,an='c',disp=True); T(im,'safer and more comfortable.',W/2,752,46,'SemiBold',YEL,al=b,an='c',disp=True)
    u=ts-2.5; A_=lambda s_: ez((u-s_)/.45)
    T(im,'Night Confidence',W/2,300,40,'Medium',DIM,al=A_(0),an='c',disp=True); T(im,'Stage 7',W/2,440,150,'Bold',YEL,al=A_(.1),an='c',disp=True)
    T(im,'The next stages',W/2,560,34,'Medium',DIM,al=A_(.7),an='c',disp=True); T(im,'Animals, and country roads',W/2,626,46,'Bold',al=A_(.8),an='c',disp=True); T(im,'where the eyes are completely blind.',W/2,686,46,'Bold',al=A_(.8),an='c',disp=True)
    for i,q in enumerate(DEERS):
        v=A_(1.+.1*i); x,y=int(72+i*240),760
        if v>0: rm=rmask(216,162,14)[...,None]*v; o=im[y:y+162,x:x+216]; o[:]=(o*(1-rm)+q*rm).astype(np.uint8)
    T(im,'Saga Dileep Sai',W/2,1064,36,'SemiBold',al=A_(1.2),an='c'); T(im,'M.Sc. student, RWTH Aachen. Independent project.',W/2,1108,26,'Medium',DIM,al=A_(1.2),an='c')
    T(im,'Real recordings: DSERT-RoLL dataset, CC BY 4.0, processed. Deer: Cacophony Project.',W/2,1262,22,'Regular',(160,148,140),al=A_(.3),an='c'); T(im,'Distances recalculated afterwards. Research prototype, not for use on the road.',W/2,1292,22,'Regular',(160,148,140),al=A_(.3),an='c'); return im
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
