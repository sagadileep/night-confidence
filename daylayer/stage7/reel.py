import sys; from kit import *
D=json.load(open('c.json')); from scipy.ndimage import gaussian_filter1d as G1
def track(i):
    k=[(n,q['b'],q['dist'],q['tb']) for n,o in enumerate(D) for q in o['P'] if q['id']==i and q['b']]; n=np.array([a for a,*_ in k]); r=np.arange(n[0],n[-1]+1); f=lambda v,s: G1(np.array([np.interp(r,n,v[:,j]) for j in range(v.shape[1])]).T,s,axis=0,mode='nearest'); return n[0],n[-1],f(np.array([a[1] for a in k]),1.6),f(np.array([[a[2]] for a in k]),3.)[:,0],f(np.array([a[3] for a in k]),1.)
TR={i:track(i) for i in (1,6,7)}; LIT=next(n for n,o in enumerate(D) if any(q['id']==1 and q['lit'] for q in o['P'])); GONE=TR[1][1]+.7
MEM={n:q for n,o in enumerate(D) for q in o['P'] if q['id']==1 and not q['b']}; mk=sorted(MEM); print('light',LIT,'gone',GONE,'memory',mk[0],mk[-1],len(D))
def at(i,t):
    a,z,b,d_,tb=TR[i]
    if not a<=t<=z+.7: return None
    x=np.clip(t-a,0,len(b)-1); j=int(min(x,len(b)-2)); e=x-j; return b[j]*(1-e)+b[j+1]*e,float(d_[j]*(1-e)+d_[j+1]*e),tb[j]*(1-e)+tb[j+1]*e
def mem(t): return float(np.interp(t,mk,[MEM[k]['dist'] for k in mk])),np.array([np.interp(t,mk,[MEM[k]['X'][j] for k in mk]) for j in(0,1)])
def num(key,t): n=np.arange(len(D)); return float(np.interp(t,n,G1(np.array([o[key] for o in D],float),2)))
def lamp(c): return AMB
YEL=(0,205,255); AMB=(40,170,255); CY=(255,205,70); GR2=(120,235,110)
def tag(im,s,x,y,c,al=1.,z=34):
    w=wid(s,z,'Bold')+32; x=float(np.clip(x-w/2,14,im.shape[1]-w-14)); rrect(im,x,y-50,w,52,13,c,al); T(im,s,x+16,y-13,z,'Bold',(22,16,12),al)
def side(im,c,al,w0=230,y=None):
    h,w=im.shape[:2]; y=h*.45 if y is None else y; g=(np.exp(-((np.arange(h)-y)/(h*.23))**2)[:,None]*np.linspace(0,1,w0)[None]**1.8*al).astype(np.float32)[...,None]; r=im[:,-w0:]; r[:]=np.clip(r*(1-g*.75)+np.float32(c)*g,0,255).astype(np.uint8)
def lights(im,t,x0,y0,s,big=1.,quiet=True,on=1.):
    """rings and labels on a picture that shows the camera picture from x0,y0 with scale s"""
    for i in (6,7):
        q=at(i,t)
        if q and quiet: b=q[0]; dot(im,((b[0]+b[2])/2-x0)*s,(b[1]-y0)*s-16*big,5*big,(205,205,200))
    q=at(1,t)
    if q:
        b,dist,_=q; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2-y0)*s; r=(b[3]-b[1])*.68*s+8*big; a=ez((t-LIT)/3.)*on
        if a<=0:
            if quiet: dot(im,x,(b[1]-y0)*s-16*big,5*big,(205,205,200))
        else:
            pul=max(0,1-(t-LIT)/7.); ring(im,x,y,r*(1+1.1*(1-out((t-LIT)/4.))),YEL,4*big+1,.8*a)
            if pul>0: ring(im,x,y,r*(1.2+1.9*(1-pul)),tuple(v*pul for v in YEL),2,.0) if False else None
            tag(im,f'{dist:.0f} m',x,y-r-14*big,YEL,a,int(34*big))
    if t>GONE:
        a=ez((t-GONE)/3.)*on; dist,_=mem(t); h,w=im.shape[:2]; side(im,AMB,a*.6,int(w*.2),h*.45); y=h*.45; p=np.int32([[w-46*big,y-34*big],[w-20*big,y],[w-46*big,y+34*big]])
        if a>.5: cv2.polylines(im,[p],False,AMB,int(9*big),cv2.LINE_AA)
        tag(im,f'still there, {dist:.0f} m',w-150*big,y-62*big,AMB,a,int(30*big))
# ------------------------------------------------------------------ A: the ten seconds
TA=10.4
def cam(ts):
    """the window of the film moves with the danger"""
    p=ez((ts-2.6)/5.4); z=ez((ts-5.6)/2.6)*(1-.0*ts); w=960-120*z; h=w*1.25; cx=960+(1920-w/2-960)*p*.97; cy=600+(618-600)*z; y0=float(np.clip(cy-h/2,0,1200-h)); return cx-w/2,y0,w,h
def shade(im,top=.55,bot=.5,a=1.):
    g=np.zeros(H,np.float32); g[:420]=np.linspace(top,0,420)**1.0; g[-360:]=np.maximum(g[-360:],np.linspace(0,bot,360)); im[:]=(im*(1-g[:,None,None]*a)).astype(np.uint8)
def hero(ts,raw=False,clean=False):
    t=ts*10; x0,y0,w,h=cam(ts); sw=(ts-2.35)/1.35; im=cut('view',t,x0,y0,w,h,W,H) if sw>0 else None; ra=cut('raw',t,x0,y0,w,h,W,H) if sw<1.25 else None
    if ra is not None:
        if im is None: im=ra
        else:
            e=ez(sw)*(W+520)-260; m=np.clip((e-np.arange(W,dtype=np.float32))/240+.5,0,1)[None,:,None]; im=(ra*(1-m)+im*m).astype(np.uint8); g=np.exp(-((np.arange(W)-e)/120.)**2).astype(np.float32)[None,:,None]*.10; im=np.clip(im+np.float32((235,225,205))*g,0,255).astype(np.uint8)
    return im,t,(x0,y0,W/w)
def A(ts):
    im,t,(x0,y0,s)=hero(ts); shade(im,.62*(1-ez((ts-3.6)/.8))+.25,.45)
    if ts>3.3: lights(im,t,x0,y0,s,1.15)
    a=fade(ts,-1,2.55,.1,.35); T(im,'Somewhere in this dark,',72,190,62,'SemiBold',al=a,disp=True,sh=True); T(im,'someone is walking.',72,266,62,'SemiBold',c=YEL,al=a*ez((ts-.25)/.35) if ts>.0 else a,disp=True,sh=True)
    a=fade(ts,-1,2.4,.1,.3); T(im,'A real night drive. What a normal camera sees.',72,H-84,32,'Medium',al=a,sh=True)
    a=fade(ts,3.3,6.2); T(im,'The same second. With Night Confidence.',72,H-84,32,'Medium',al=a,sh=True)
    a=fade(ts,LIT/10+.1,GONE/10-.05,.2,.2); T(im,'There.',72,190,62,'SemiBold',al=a,disp=True,sh=True)
    a=fade(ts,GONE/10+.15,TA+1,.25); T(im,'Out of sight.',72,190,62,'SemiBold',al=a,disp=True,sh=True); T(im,'Still remembered.',72,266,62,'SemiBold',c=AMB,al=a*ez((ts-GONE/10-.5)/.3),disp=True,sh=True)
    return im
# ------------------------------------------------------------------ B: what works behind it
VX,VY,VW,VH=24,124,1032,602; GY=772; CWD,CHT,GP=334,268,15
NAMES=['Normal camera','Heat camera','Radar','Can we stop?','Your eyes','Memory']; WHAT=['Needs light. In the dark it finds them late.','Needs no light. It sees the warmth of a body.','Measures distance and speed, also when it is black.','Compares the distance with our braking distance.','A soft light calls your eyes. Seen it? It goes quiet.','Gone from every camera. The system still knows where.']
WHEN=[(.15,1.75),(1.75,3.4),(3.4,5.),(5.,7.3),(7.3,GONE/10),(GONE/10,99)]
def cards(im,t,ts,al=1.,rise=0.):
    n=int(np.clip(round(t),0,len(D)-1)); o=D[n]; p=next((q for q in o['P'] if q['id']==1),None); q1=at(1,t); act=next((i for i,(a,b) in enumerate(WHEN) if a<=ts<b),-1)
    for i,nm in enumerate(NAMES):
        a=al*ez((ts+.55-i*.07)/.3) if rise else al; x=VX+(i%3)*(CWD+GP); y=GY+(i//3)*(CHT+GP)+(1-a)*40; hot=ez((ts-WHEN[i][0])/.2)*ez((WHEN[i][1]-ts)/.2) if act>=0 else 0
        rrect(im,x,y,CWD,CHT,18,CARD,a); X,Y=int(x),int(y); c=im[Y+52:Y+CHT-8,X+8:X+CWD-8]; hh,ww=c.shape[:2]; st,sc='',DIM
        if a>.5 and c.shape[0]==CHT-60:
            if i==0:
                x0=float(np.clip((q1[0][0]+q1[0][2])/2-620 if q1 else 700,0,1920-1000)); c[:]=cut('raw',t,x0,250,1000,1000*hh/ww,ww,hh); v=np.interp(n,np.arange(len(D)),CAMS); st,sc=('sees them',GRN) if v>.5 else ('weak',AMB) if v>.2 else ('nothing',RED)
                if v>.5 and q1: b=q1[0]; k=ww/1000; cv2.rectangle(c,(int((b[0]-x0)*k-4),int((b[1]-250)*k-4)),(int((b[2]-x0)*k+4),int((b[3]-250)*k+4)),GRN,2,cv2.LINE_AA)
            elif i==1:
                h=TH[n]; tb=q1[2] if q1 else [300,150,320,200]; sw=300; sh=sw*hh/ww; x0=float(np.clip((tb[0]+tb[2])/2-170,0,480-sw)); y0=float(np.clip((tb[1]+tb[3])/2-sh*.5,0,384-sh)); lo,hi=np.percentile(h,[2,99.7]); z=cv2.remap(h,*[g.astype(np.float32) for g in np.meshgrid(x0+np.arange(ww)*sw/ww,y0+np.arange(hh)*sh/hh)],cv2.INTER_CUBIC); z=np.clip((z.astype(np.float32)-lo)/max(hi-lo,1),0,1); c[:]=np.clip(np.dstack([z*240+12,z*230+10,z*222+10]),0,255); st,sc=('sees them',GRN) if q1 else ('left the picture',DIM)
                if q1: k=ww/sw; cv2.rectangle(c,(int((tb[0]-x0)*k-4),int((tb[1]-y0)*k-4)),(int((tb[2]-x0)*k+4),int((tb[3]-y0)*k+4)),YEL,2,cv2.LINE_AA)
            elif i in(2,5):
                c[:]=(28,21,18); ox,oy=ww//2-30,hh-26; k=(hh-40)/62
                for r in (20,40,60): cv2.ellipse(c,(ox,oy),(int(r*k),int(r*k)),0,205,335,LINE,1,cv2.LINE_AA); T(c,f'{r} m',ox+6,oy-int(r*k)+14,13,'Medium',(130,120,112))
                if i==2:
                    u,z,w=[np.array(v) for v in o['rad']]; px,py=(ox+u*k).astype(int),(oy-z*k).astype(int); ok=(px>1)&(px<ww-2)&(py>1)&(py<oy); s=abs(w)>.5; c[py[ok&~s],px[ok&~s]]=(168,148,136)
                    for a_,b_,v in list(zip(px[ok&s],py[ok&s],w[ok&s]))[:300]: cv2.circle(c,(int(a_),int(b_)),2,(60,170,255) if v<0 else (255,205,100),-1,cv2.LINE_AA)
                    for v in o['cars']: a_,b_=ox-v['X'][1]*k,oy-v['X'][0]*k; cv2.rectangle(c,(int(a_-6),int(b_-9)),(int(a_+6),int(b_+9)),BLU,2,cv2.LINE_AA); T(c,f"{abs(v['v'])*3.6:.0f} km/h",a_+11,b_+4,14,'SemiBold',BLU)
                    st,sc=(f"{o['P'] and p and p['nr'] or 0} echoes from them" if p and p['b'] and p['nr'] else f"{len(u)} echoes"),INK
                cv2.rectangle(c,(ox-5,oy-1),(ox+5,oy+18),(225,225,225),-1)
                if i==5:
                    for q in o['P']:
                        if q['id']!=1 and q['id'] in(6,7) : dot(c,ox-q['X'][1]*k,oy-q['X'][0]*k,5,(170,170,165))
                    if p:
                        a_,b_=ox-p['X'][1]*k,oy-p['X'][0]*k
                        if p['b']: dot(c,a_,b_,8,YEL if t>=LIT else (190,190,185)); st,sc='in view',DIM
                        else: ring(c,a_,b_,11,AMB,3,.7); st,sc=f'remembered, {mem(t)[0]:.0f} m',AMB
            elif i==3:
                c[:]=CARD; dist=q1[1] if q1 else mem(t)[0]; ds=num('ds',t); T(c,f'{dist:.0f} m',10,64,58,'Bold',YEL if t>=LIT else INK,disp=True); T(c,'to them',12,92,19,'Medium',DIM); T(c,f'{ds:.0f} m',ww-12,64,58,'Bold',INK,an='r',disp=True); T(c,'we need to stop',ww-12,92,19,'Medium',DIM,an='r'); L_=ww-28; cv2.rectangle(c,(14,130),(14+L_,142),(76,64,58),-1); cv2.rectangle(c,(14,130),(14+int(L_*min(ds/60,1)),142),(225,225,225),-1); xx=14+L_*min(dist/60,1); dot(c,xx,136,11,YEL if t>=LIT else (190,190,185)); T(c,f"{dist/max(num('ego',t),1):.1f} s away at {num('ego',t)*3.6:.0f} km/h",ww/2,180,20,'Medium',INK,an='c'); st,sc='yes',GRN
            elif i==4:
                c[:]=(28,21,18); ex,ey,ph=eye(t); q=q1; k=ww/1920; oy=(hh-1200*k)/2
                for a_ in range(3): pass
                if q and t>=LIT: x_,y_=((q[0][0]+q[0][2])/2)*k,((q[0][1]+q[0][3])/2)*k+oy
                else: x_=y_=None
                if x_:
                    if ph<1:
                        for f in (.25,.42,.59,.76): dot(c,ex*k+(x_-ex*k)*f,ey*k+oy+(y_-ey*k-oy)*f,2+3*f,YEL)
                    dot(c,x_,y_,8,YEL if ph<1 else GRN)
                dot(c,ex*k,ey*k+oy,15,(255,255,255),2); dot(c,ex*k,ey*k+oy,3,(255,255,255)); T(c,'eye simulated here',ww-8,hh-8,15,'Medium',(140,130,122),an='r'); st,sc=('nothing to call',DIM) if t<LIT else ('look there',YEL) if ph<1 else ('seen, now quiet',GRN)
            im[Y+CHT-22:Y+CHT,X:X+CWD]=np.where(rmask(CWD,CHT,18)[-22:,:,None]>.5,im[Y+CHT-22:Y+CHT,X:X+CWD],np.uint8(BG))
        T(im,nm,x+16,y+34,21,'Bold',al=a); T(im,st,x+CWD-14,y+34,17,'SemiBold',c=sc,al=a,an='r')
        if hot>0: rrect(im,x-3,y-3,CWD+6,CHT+6,20,YEL,hot,line=4)
        elif act>=0 and 0: pass
    return act
CAMS=G1(np.array([max((q['cam'] for q in o['P'] if q['id']==1 and q['b']),default=0.) for o in D]),0.01); CAMS=np.array([CAMS[max(i-1,0):i+2].max() for i in range(len(CAMS))])
def eye(t):
    """a played eye: on the road, 0.7 s after the call it goes to him"""
    a=(900+30*np.sin(t*.21),640+14*np.sin(t*.33)); p=ez((t-LIT-6.)/2.); q=at(1,min(t,TR[1][1])); b=((q[0][0]+q[0][2])/2,(q[0][1]+q[0][3])/2) if q else a; back=ez((t-GONE-1)/3.) if t>GONE else 0; p=p*(1-back); return a[0]*(1-p)+b[0]*p,a[1]*(1-p)+b[1]*p,1 if t>LIT+8 else 0
def view_small(im,t,x,y,w,h,al=1.):
    p=cut('view',t,0,(1200-1920*h/w)/2+0,1920,1920*h/w,int(w),int(h)); lights(p,t,0,(1200-1920*h/w)/2,w/1920,.8); m=rmask(int(w),int(h),20)[...,None]; r=im[int(y):int(y)+int(h),int(x):int(x)+int(w)]; r[:]=(r*(1-m*al)+p*m*al).astype(np.uint8)
TB=11.6
def B(ts):
    im=np.empty((H,W,3),np.uint8); im[:]=BG
    if ts<1.:                                       # back to the start, and the picture makes room
        e=ez(ts/.85); t=(1-ez(ts/.95))*103; x0,y0,w,h=cam(t/10 if t<103 else 10.3); tx,ty,tw,th_=0,(1200-1920*VH/VW)/2,1920,1920*VH/VW; f=lambda a,b: a+(b-a)*e; ox,oy,ow,oh=f(0,VX),f(0,VY),f(W,VW),f(H,VH); ow,oh=int(ow),int(oh); p=cut('view',t,f(x0,tx),f(y0,ty),f(w,tw),f(h,th_),ow,oh); m=rmask(ow,oh,int(1+19*e))[...,None]; r=im[int(oy):int(oy)+oh,int(ox):int(ox)+ow]; r[:]=(r*(1-m)+p[:r.shape[0],:r.shape[1]]*m).astype(np.uint8)
        T(im,'The same 10 seconds.',VX+4,86,40,'SemiBold',al=ez((ts-.45)/.4),disp=True); return im
    s=ts-1.; t=min(s*10,103); view_small(im,t,VX,VY,VW,VH); T(im,'The same 10 seconds.',VX+4,86,40,'SemiBold',al=1-ez((s-.9)/.25),disp=True); T(im,'And what works behind them.',VX+4,86,40,'SemiBold',al=ez((s-1.1)/.3),disp=True); T(im,f"{num('ego',t)*3.6:.0f} km/h",VX+VW-4,86,34,'SemiBold',DIM,an='r',disp=True)
    a=cards(im,t,s,1.,1.)
    for i,(p,q) in enumerate(WHEN):
        al=ez((s-p-.05)/.18)*ez((min(q,20)-s)/.15)
        if al>0:
            z=30; w=wid(WHAT[i],z,'SemiBold'); g=np.linspace(0,.78,130)[:,None,None]*al; r=im[VY+VH-130:VY+VH,VX:VX+VW]; keep=rmask(VW,VH,20)[-130:,:,None]>.5; r[:]=np.where(keep,(r*(1-g)).astype(np.uint8),r); T(im,WHAT[i],VX+VW/2,VY+VH-30,z,'SemiBold',al=al,an='c')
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
    for i,(n,h_,l1,l2) in enumerate((('2 km/h','Radar','speed of other cars is','typically within this'),('20 of 35','Memory','times the right place of','a person beside the car'),('0.11 s','Live on my laptop','from picture to screen,','with a recorded drive'))):
        e=ts-2.3-.25*i; al=ez(e/.4); x=72+i*320; y=622; rrect(im,x,y,296,200,20,CARD,al); T(im,n,x+22,y+80,52,'Bold',(CY,AMB,GR2)[i],al=al,disp=True); T(im,h_,x+22,y+118,21,'Bold',al=al); T(im,l1,x+22,y+148,20,'Medium',DIM,al=al); T(im,l2,x+22,y+174,20,'Medium',DIM,al=al)
    e=ts-3.6; al=ez(e/.4); T(im,'Then a test on 32 drives it had never seen',72,912,36,'SemiBold',al=al,disp=True); T(im,'People found in falling snow',72,958,30,'Medium',DIM,al=al); T(im,'40%',72,1076,104,'Bold',(190,180,172),al=al,disp=True); T(im,'camera alone',76,1116,25,'Medium',DIM,al=al); b=ez((e-.4)/.4); T(im,'66%',400,1076,104,'Bold',YEL,al=b,disp=True); T(im,'everything together',404,1116,25,'Medium',DIM,al=b)
    T(im,'The quality improves stage by stage.',72,1212,40,'Bold',GR2,al=ez((ts-5.)/.5),disp=True)
    T(im,'First ten drives were also used while building. Snow test: rules fixed before, one try, 11 people.',72,1288,21,'Regular',(150,138,130),al=ez((ts-.9)/.4)); T(im,'Same limit for false alarms. Details and failures: GitHub.',72,1316,21,'Regular',(150,138,130),al=ez((ts-.9)/.4)); return im
# ------------------------------------------------------------------ D: the eyes
TD=4.4
def Ds(ts):
    t=LIT-3+ts*1.7; t=min(t,TR[1][1]-.5); w=1100; h=w*1.25; x0,y0=820,-0; w=960; h=1200; x0=930; im=cut('view',t,x0,0,w,h,W,H); s=W/w; g=np.ones((H,1,1),np.float32); g[:430]=np.linspace(.15,1,430)[:,None,None]; g[820:]=np.linspace(1,.12,H-820)[:,None,None]; im=(im*g).astype(np.uint8); q=at(1,t); b=q[0]; x,y=((b[0]+b[2])/2-x0)*s,((b[1]+b[3])/2)*s; r=(b[3]-b[1])*.68*s+10; on=.6; go,seen=1.45,2.0; a=ez((ts-on)/.3); done=ez((ts-seen)/.35); p=ez((ts-go)/.42); ex,ey=(330+10*np.sin(ts*3))*(1-p)+x*p,(770+6*np.sin(ts*4))*(1-p)+y*p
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
    im=base(); t=60+ts*4; p=cut('view',t,480,0,960,1200,W,H).astype(np.float32); im=np.clip(im+p*.24*ez(ts/.6),0,255).astype(np.uint8); a=fade(ts,.1,2.45,.45,.35)
    T(im,'This is not some new invention.',W/2,600,50,'Bold',al=a,an='c',disp=True); b=min(a,ez((ts-.7)/.45)); T(im,'It is about making night drives',W/2,690,46,'SemiBold',INK,al=b,an='c',disp=True); T(im,'safer and more comfortable.',W/2,752,46,'SemiBold',YEL,al=b,an='c',disp=True)
    u=ts-2.5; A_=lambda s_: ez((u-s_)/.45)
    T(im,'Night Confidence',W/2,300,40,'Medium',DIM,al=A_(0),an='c',disp=True); T(im,'Stage 7',W/2,440,150,'Bold',YEL,al=A_(.1),an='c',disp=True)
    T(im,'The next stages',W/2,560,34,'Medium',DIM,al=A_(.7),an='c',disp=True); T(im,'Animals, and country roads',W/2,626,46,'Bold',al=A_(.8),an='c',disp=True); T(im,'where the eyes are completely blind.',W/2,686,46,'Bold',al=A_(.8),an='c',disp=True)
    for i,q in enumerate(DEERS):
        v=A_(1.+.1*i); x,y=int(72+i*240),760
        if v>0: rm=rmask(216,162,14)[...,None]*v; o=im[y:y+162,x:x+216]; o[:]=(o*(1-rm)+q*rm).astype(np.uint8)
    T(im,'Saga Dileep Sai',W/2,1064,36,'SemiBold',al=A_(1.2),an='c'); T(im,'M.Sc. student, RWTH Aachen. Independent project.',W/2,1108,26,'Medium',DIM,al=A_(1.2),an='c')
    T(im,'Real recordings: DSERT-RoLL dataset, CC BY 4.0, processed. Deer: Cacophony Project.',W/2,1262,22,'Regular',(160,148,140),al=A_(.3),an='c'); T(im,'Research prototype, not for use on the road.',W/2,1292,22,'Regular',(160,148,140),al=A_(.3),an='c'); return im
DEERS=np.load('deer.npy')
SC=dict(A=(A,TA),B=(B,TB),C=(C,TC),D=(Ds,TD),E=(E,TE))
def soft(f,T_,a,b):
    def g(ts): v=(ez(ts/a) if a else 1)*(ez((T_-ts)/b) if b else 1); im=f(ts); return im if v>.997 else cv2.addWeighted(im,v,base(),1-v,0)
    return g
SC={k:(soft(f,t,*{'A':(0,0),'B':(0,.3),'C':(0,.3),'D':(.35,.3),'E':(.3,.7)}[k]),t) for k,(f,t) in SC.items()}
def cover():
    ts=8.25; im,t,(x0,y0,s_)=hero(ts); w,h=W/s_,H/s_; ra=cut('raw',t,x0,y0,w,h,W,H); shade(im,.5,.3); shade(ra,.5,.3); lights(im,t,x0,y0,s_,1.15); m=np.clip((np.arange(W,dtype=np.float32)-560)/6+.5,0,1)[None,:,None]; im=(ra*(1-m)+im*m).astype(np.uint8); im[330:,557:563]=(235,235,235); T(im,'Somewhere in this dark,',72,190,62,'SemiBold',disp=True,sh=True); T(im,'someone is walking.',72,266,62,'SemiBold',c=YEL,disp=True,sh=True); T(im,'normal camera',72,H-76,32,'Medium',sh=True); T(im,'Night Confidence',W-72,H-76,32,'Medium',an='r',sh=True); return im
if __name__=='__main__':
    if sys.argv[1]=='still':
        S=[]
        for q in sys.argv[2].split(','): S.append(SC[q[0]][0](float(q[1:])))
        n=int(sys.argv[3]) if len(sys.argv)>3 else 4; S+=[S[0]*0]*(-len(S)%n); S=[cv2.resize(s,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA) for s in S]; cv2.imwrite('st.jpg',np.vstack([np.hstack(S[i:i+n]) for i in range(0,len(S),n)]),[1,90])
    elif sys.argv[1]=='cover': cv2.imwrite('Night_Confidence_Stage_7_Cover.png',cover())
    else:
        for q in sys.argv[1]: f,t=SC[q]; write('sc_'+q,round(t*FPS),f)
