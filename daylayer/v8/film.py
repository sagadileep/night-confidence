import sys as _s;_ARG=_s.argv[1:]
import subprocess;from comp import *
FT='/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'
import glob as _g
for a,b in((_g.glob('/usr/share/fonts/**/Inter*Regular*',recursive=True),_g.glob('/usr/share/fonts/**/Inter*SemiBold*',recursive=True)),(_g.glob('/usr/share/fonts/**/Roboto-Regular*',recursive=True),_g.glob('/usr/share/fonts/**/Roboto-Bold.*',recursive=True)),(_g.glob('/usr/share/fonts/**/OpenSans-Regular*',recursive=True),_g.glob('/usr/share/fonts/**/OpenSans-Bold.*',recursive=True)),([FT%''],[FT%'-Bold'])):
    if a and b:FR,FB=a[0],b[0];break
VW,VH=1920,1080;INK=(233,239,241);SOFT=(182,173,169);BGC=(28,23,21)
@lru_cache(400)
def txt(s,z,b=False,c=INK,bg=None,pad=0):
    f=ImageFont.truetype(FB if b else FR,z);l=f.getbbox(s);im=Image.new('RGBA',(int(l[2])+2*pad+2,int(z*1.35)+2*pad),(0,0,0,0));d=ImageDraw.Draw(im)
    if bg is not None:d.rounded_rectangle([0,0,im.width-1,im.height-1],10,fill=bg)
    d.text((pad,pad),s,font=f,fill=(c[2],c[1],c[0],255));return np.array(im)[:,:,[2,1,0,3]].astype(np.float32)
def put(fr,t,x,y,o=1.,a='l'):
    h,w=t.shape[:2];x=int(x-(w if a=='r' else w/2 if a=='c' else 0));y=int(y);x0,y0=max(0,x),max(0,y);x1,y1=min(fr.shape[1],x+w),min(fr.shape[0],y+h)
    if o<=0 or x1<=x0 or y1<=y0:return
    t=t[y0-y:y1-y,x0-x:x1-x];r=fr[y0:y1,x0:x1];al=t[...,3:]/255*o;r[:]=(r*(1-al)+t[...,:3]*al).astype(np.uint8)
ez=lambda x:(lambda q:q*q*(3-2*q))(float(np.clip(x,0,1)))
SRC={}
def street(kind,n):
    d='stf' if kind==1 else 's2f';im=cv2.imread(f'{d}/{n:03d}.jpg').astype(np.float32);z=cv2.resize(np.load(f'{d}/{n:03d}.npy').astype(np.float32),(PW,PH),interpolation=1);return im,z
SG=dict(front_camera=np.ones(3),front_left_camera=np.ones(3),front_right_camera=np.ones(3),right_camera=np.ones(3))
def srcg(c,f):return np.clip(raw(c,f)*SG[c].astype(np.float32),0,255).astype(np.uint8)
def match():
    acc={c:[] for c in('front_left_camera','front_right_camera')}
    for n in [q for q in (30,90,150) if os.path.exists(f"stf/{q:03d}.npy")]:
        t=TT[n];E=eye(t);z=street(1,n)[1];f=int(np.argmin(abs(T-t)));a,ta=night(E,z,f,('front_camera',))
        for c in acc:
            b,tb=night(E,z,f,(c,));k=(ta[...,0]>.99)&(tb[...,0]>.99);k[:int(PY)+10]=0
            if k.sum()>500:acc[c].append(np.median(a[k],0)/np.maximum(np.median(b[k],0),2))
    for c,v in acc.items():SG[c]=np.clip(np.mean(v,0),.45,1.8)
    SG['right_camera']=SG['front_right_camera']
def nightpano(E,z,f):
    a,t=night(E,z,f,src_=srcg);s=(PW//8,PH//8);v=cv2.resize(a*t,s,interpolation=3);w=cv2.resize(t[...,0],s,interpolation=3);b=cv2.GaussianBlur(v,(0,0),9)/np.maximum(cv2.GaussianBlur(w,(0,0),9),.03)[...,None];return a*t+cv2.resize(b,(PW,PH))*(1-t)*.85
CARS={c:pickle.load(open(f'car_{c}.pkl','rb')) for c in('front_left_camera','front_right_camera')}
def sidecars(E,z,f,C,near):
    """vehicles beside us, from the front-left and front-right camera"""
    for c in('front_left_camera','front_right_camera'):
        D=CARS[c][f];m=np.zeros((1080,1920),np.uint8)
        for q in D:
            if 1:
                x,y=q['x'];h,w=q['m'].shape;m[y:y+h,x:x+w]|=(q['m']*255).astype(np.uint8)
        if not m.any():continue
        z2=np.minimum(z,14);im,t=night(E,z2,f,(c,),lit);ms,_=night(E,z2,f,(c,),lambda *_:np.repeat(cv2.GaussianBlur(m,(0,0),1.5)[...,None],3,2));a=(ms[...,:1]/255*t);C[:]=C*(1-a)+im*a;near[:]=np.maximum(near,a[...,0]*.5)
def poly(o,p,k,w=2,fill=0,dash=False,glow=0):
    q=np.int32(np.clip(p,-3000,5000)*8)
    if glow:
        x0,y0=np.maximum(0,p.min(0)-30).astype(int);x1,y1=np.minimum([PW,PH],p.max(0)+30).astype(int)
        if x1>x0 and y1>y0:
            g=np.zeros((y1-y0,x1-x0),np.uint8);cv2.polylines(g,[np.int32((p-[x0,y0])*8)],True,255,9,cv2.LINE_AA,3);g=cv2.GaussianBlur(g,(0,0),6)[...,None]/255.*glow;r=o[y0:y1,x0:x1];r[:]=(r*(1-g)+np.array(k)*g).astype(np.uint8)
    if fill:
        l=o.copy();cv2.fillPoly(l,[q],k,cv2.LINE_AA,3);cv2.addWeighted(l,fill,o,1-fill,0,o)
    if not dash:cv2.polylines(o,[q],True,k,w,cv2.LINE_AA,3);return
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.r_[p,p[:1]],axis=0),axis=1))];P=np.r_[p,p[:1]]
    for a in np.arange(0,s[-1],11):
        u=np.linspace(a,min(a+6.5,s[-1]),5);cv2.polylines(o,[np.int32(np.c_[np.interp(u,s,P[:,0]),np.interp(u,s,P[:,1])]*8)],False,k,w,cv2.LINE_AA,3)
def dayview(E,z,t,bg,blend,fnear):
    C=bg.copy();near=np.zeros((PH,PW),np.float32);sidecars(E,z,fnear,C,near);sp=people_at(E,t,blend)
    # two half-visible cut-outs of one person add up to one solid person
    grp={}
    for d,i,q,w,r,m in sp:grp.setdefault((i if i is not None else (id(q))),[]).append((d,q,w,r,m))
    for g in sorted(grp.values(),key=lambda g:-g[0][0]):
        x0=min(r[0] for _,_,_,r,_ in g);y0=min(r[1] for _,_,_,r,_ in g);x1=max(r[0]+r[3].shape[1] for _,_,_,r,_ in g);y1=max(r[1]+r[3].shape[0] for _,_,_,r,_ in g);A=np.zeros((y1-y0,x1-x0,1),np.float32);S=np.zeros((y1-y0,x1-x0,3),np.float32)
        for d,q,w,(x,y,rgb,a),m in g:k=slice(y-y0,y-y0+a.shape[0]),slice(x-x0,x-x0+a.shape[1]);A[k]+=a*w;S[k]+=rgb*a*w
        k=slice(y0,y1),slice(x0,x1);C[k]=C[k]*(1-A)+S;near[k]=np.maximum(near[k],A[...,0]*(1.7 if g[0][1]['c']<2 else .7))
    return C,near,sp
def outlines(E,sp):
    o={}
    for d,i,q,w,r,(f,dd,sh) in sp:
        if i is None or (i in o and o[i][0]>w):continue
        c=max(cv2.findContours(cv2.dilate(np.pad(q['m'].astype(np.uint8),6),np.ones((5,5),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float)-6;K=Kc('063','front_camera');M_=cam('063','front_camera',f);P=np.c_[(c[:,0]+q['x'][0]-K[2])/K[0]*dd,(c[:,1]+q['x'][1]-K[3])/K[1]*dd,np.full(len(c),dd)]@M_[:3,:3].T+M_[:3,3]+sh;o[i]=(w,project(E,P))
    return {i:v[1] for i,v in o.items()}
def smooth(p):
    k=np.ones(5)/5;q=np.r_[p[-2:],p,p[:2]];return np.c_[np.convolve(q[:,0],k,'valid'),np.convolve(q[:,1],k,'valid')] if len(p)>8 else p
def marks(o,E,t,sp,ev,quiet=()):
    """colours: only people our car could still meet; remembered people stay as a dashed ghost"""
    ol=outlines(E,sp);info=[]
    for e in sorted(ev,key=lambda e:-e['L']):
        k=colour(e['T']);i=e['id'];mem=e['lost']>.12 and i not in ol
        if mem:
            if e['L']<-6:continue
            g,bot=ghost(e,E,t);a=np.arctan2(g[:,0].mean()-PX,F)
            if np.ptp(g[:,0])>900 or g[:,0].max()<0 or g[:,0].min()>PW:continue
            al,an=e['area'];R0=np.array(e['R0']);th=np.linspace(0,2*np.pi,48,endpoint=False);el=np.array(e['p'])+(np.c_[np.cos(th)*al,np.sin(th)*an])@R0.T;h=EH=project(E,np.c_[el,np.full(48,bot)]);v=(el-E[:2,3])@E[:2,2]
            kk=k or (235,215,170);fade=float(np.clip(e['lost']/.3,0,1))
            if v.min()>.4 and np.abs(np.diff(h[:,0])).max()<400:poly(o,h,kk,1,.13*fade)
            poly(o,smooth(g),kk,2,.30*fade,True);info.append((i,'memory',g,k))
        elif i in ol:
            p=smooth(ol[i])
            if k:poly(o,p,k,2 if i in quiet else 3,0 if i in quiet else .18 if e['T']<=3 else 0,glow=0 if i in quiet else .7)
            else:poly(o,p,(200,214,214),1)
            info.append((i,'live',p,k))
    return info
def topmap(E,t,ev,truth=None,w=760,h=300,s=12.5):
    """from above, driving to the right"""
    m=np.zeros((h,w,3),np.uint8);m[:]=(40,34,31);c=E0C=E[:2,3];hd=eye(t)[:2,2];hd=hd/np.linalg.norm(hd);n=np.array([hd[1],-hd[0]]);ox,oy=210,96;P=lambda p:(ox+((np.asarray(p)-c)@hd)*s,oy+((np.asarray(p)-c)@n)*s);I=lambda q:(int(round(q[0]*8)),int(round(q[1]*8)))
    for a,b,k in((-5.3,2.0,(58,52,49)),(2.0,3.9,(52,82,56)),(3.9,40,(50,46,46))):cv2.rectangle(m,(0,int(oy+a*s)),(w,int(oy+b*s)),k,-1)
    v=float((c@hd)*s)%75
    for x in np.arange(-v,w,75):cv2.line(m,(int(x),int(oy-1.75*s)),(int(x+28),int(oy-1.75*s)),(150,150,150),2)
    l=m.copy();cv2.fillPoly(l,[np.int32([[ox,oy],[ox+900,oy-900*.487],[ox+900,oy+900*.487]])],(150,140,120),cv2.LINE_AA);cv2.addWeighted(l,.33,m,.67,0,m)
    cv2.rectangle(m,(int(ox-3.1*s),int(oy-1*s)),(int(ox+2*s),int(oy+1*s)),(235,235,235),-1,cv2.LINE_AA);cv2.rectangle(m,(int(ox-.6*s),int(oy-.8*s)),(int(ox+.9*s),int(oy+.8*s)),(90,80,75),-1,cv2.LINE_AA)
    for e in ev:
        q=P(e['p']);k=colour(e['T']) or (225,215,190)
        if e['lost']>.12:
            al,an=e['area'];R0=np.array(e['R0']);th=np.linspace(0,2*np.pi,40,endpoint=False);el=np.array(e['p'])+np.c_[np.cos(th)*al,np.sin(th)*an]@R0.T;cv2.polylines(m,[np.int32([I(P(x)) for x in el])],True,k,1,cv2.LINE_AA,3);cv2.circle(m,I(q),int(5*8),k,2,cv2.LINE_AA,3)
        else:cv2.circle(m,I(q),int(5.5*8),k,-1,cv2.LINE_AA,3)
        if truth and e['id'] in truth:
            z=P(truth[e['id']][:2]);a,b=int(z[0]),int(z[1]);cv2.line(m,(a-5,b-5),(a+5,b+5),(80,220,120),2,cv2.LINE_AA);cv2.line(m,(a-5,b+5),(a+5,b-5),(80,220,120),2,cv2.LINE_AA)
    return m
FR,FB='/usr/share/fonts/opentype/inter/Inter-Regular.otf','/usr/share/fonts/opentype/inter/Inter-SemiBold.otf'
from truth import tru,match as TM
TRU=lambda t,ev:{i:p for i,p in ((e['id'],tru(TM[e['id']][0],t)) for e in ev if TM[e['id']][1]<1.2) if p is not None}
MAN=6;LUM=.32;CRED='Recorded drives, processed afterwards. Not a driving aid. Data: PandaSet by Scale AI and Hesai, CC BY 4.0, modified. Faces and plates blurred.'
def panel(fr,E,t,ev,title,sub,truth=None,f=None,camlost=False):
    fr[PH:]=BGC;f=int(np.clip(np.searchsorted(T,t+1e-6)-1,0,79)) if f is None else f
    put(fr,txt(title,30,True),40,PH+34);[put(fr,txt(s,21,False,SOFT),40,PH+84+31*i) for i,s in enumerate(sub)]
    th=cv2.resize(srcg('front_camera',f),(480,270),interpolation=3);fr[PH+46:PH+316,650:1130]=np.clip(th.astype(np.float32)*1.15,0,255);put(fr,txt('Front camera, tonight',17,False,SOFT),650,PH+16)
    m=topmap(E,t,ev,truth,w=740,h=270);fr[PH+46:PH+316,1150:1890]=m;put(fr,txt('From above: solid = seen now, ring = memory',17,False,SOFT),1150,PH+16)
    if truth:put(fr,txt('Green cross: true position',17,False,(120,220,80)),1886,PH+16,a='r')
    put(fr,txt(CRED,15,False,(150,142,138)),40,VH-30)
def ring(o,x,y):cv2.circle(o,(int(x*8),int(y*8)),20*8,(30,30,30),6,cv2.LINE_AA,3);cv2.circle(o,(int(x*8),int(y*8)),20*8,(255,255,255),3,cv2.LINE_AA,3)
def cue(o,g,p,k,a,ph):
    v=np.array(p)-g;d=np.linalg.norm(v)
    if d<60 or a<=0:return
    v/=d;an=np.degrees(np.arctan2(v[1],v[0]));l=o.copy();cv2.ellipse(l,(int(g[0]),int(g[1])),(36,36),0,an-42,an+42,k,8,cv2.LINE_AA)
    for j in range(3):
        c=np.array(g)+v*(58+20*j+6*ph);n=np.array([-v[1],v[0]])
        if (c-g)@v<d-40:cv2.polylines(l,[np.int32([(c-v*7+n*10)*8,c*8+v*4*8,(c-v*7-n*10)*8])],False,k,5,cv2.LINE_AA,3)
    cv2.addWeighted(l,a,o,1-a,0,o)
def gaze(E,t):
    s=t-T[F0];ah=np.array([PX-.02*F+14*np.sin(s*1.7),PY+34+6*np.sin(s*2.3)]);yaw=np.arctan2(E[:2,2]@np.array([eye(t)[:2,2][1],-eye(t)[:2,2][0]]),E[:2,2]@eye(t)[:2,2]);ah[0]-=yaw*F
    e=[e for e in track_at(t) if e['id']==MAN]
    if not e:return ah,0.
    q=np.r_[e[0]['p'],e[0]['z']];p=project(E,q);w=ez((s-3.68)/.09)*(1-ez((s-4.5)/.12));return ah*(1-w)+p*w,w
def frame_real(n,wipe=None,day_only=False):
    t=TT[n];E=eye(t);bg,z=street(1,n);f=int(np.argmin(abs(T-t)));ev=track_at(t);fr=np.zeros((VH,VW,3),np.uint8);v=None
    if wipe is None or wipe>0:
        C,near,sp=dayview(E,z,t,bg,True,f);v=comfort(C,LUM,cv2.GaussianBlur(near,(0,0),5)).astype(np.uint8);marks(v,E,t,sp,ev)
    if wipe is not None and wipe<1:
        N_=nightpano(E,z,f).clip(0,255).astype(np.uint8);x=int(PW*wipe);fr[:PH]=N_
        if x>0:fr[:PH,:x]=v[:,:x];fr[:PH,max(0,x-2):x+2]=255
    else:fr[:PH]=v
    return fr,E,t,ev
def scene1(n):
    s=n/30;w=ez((s-2.9)/1.3);fr,E,t,ev=frame_real(n,w)
    if s<3.6:panel(fr,E,t,ev,'Tonight, through the car\'s cameras',['San Francisco, about 10 pm. Most people','on the right are hard to see.'])
    else:panel(fr,E,t,ev,'Night Confidence: same street by day',['Street: photos from the same day, about 7 pm.','People and vehicles: tonight.'])
    return fr
def scene2(n):
    fr,E,t,ev=frame_real(n);k=[colour(e['T']) for e in ev];panel(fr,E,t,ev,'Real speed, about 50 km/h',['Red or yellow: could step in front of the car.','Dashed: the camera lost them, the memory','keeps them until they are out of reach.']);return fr
def say3(s):
    if s<3.46:return 'The same moment, slower',['White ring: where the driver looks (simulated).']
    if s<3.68:return 'He was not looked at yet',['The cue leads the driver\'s eyes to him.','White ring: where the driver looks (simulated).']
    if s<3.94:return 'The driver looks at him',['White ring: where the driver looks (simulated).']
    if s<4.075:return 'Seen: the cue stops',['The red outline stays until the danger','is over.']
    if s<5.13:return 'Danger over: colour off',['He can no longer get in front of the car','in time.']
    if s<6.33:return 'Lost by the front camera, remembered',['Dashed: where the memory thinks he is now.','Circle: how unsure it is.','(The film looks to the right here.)']
    return 'Out of reach: memory deleted',['The closest man can no longer reach the car.']
def frame_slow(n,k_=0):
    t=T2[n];s=t-T[F0];E=eye2(t,Y2[n]);bg,z=street(2,n);ev=track_at(t);C,near,sp=dayview(E,z,t,bg,True,int(np.argmin(abs(T-t))));v=comfort(C,LUM,cv2.GaussianBlur(near,(0,0),5)).astype(np.uint8);seen=s>3.94;inf=marks(v,E,t,sp,ev,(MAN,) if seen else ());g,w=gaze(E,t)
    if s<5.0:
        p=[i for i in inf if i[0]==MAN]
        if p and p[0][3] and not seen:cue(v,g,p[0][2].mean(0),p[0][3],ez((s-3.45)/.06)*(1-ez((s-3.86)/.07)),(k_/9)%1)
        if 0<g[0]<PW:ring(v,*g)
    fr=np.zeros((VH,VW,3),np.uint8);fr[:PH]=v;return fr,E,t,ev,inf,z
_i=lambda s:int(round((s-3.2)*90))
HOLD=[(_i(3.57),60),(_i(4.0),40),(_i(5.5),45),(_i(6.36),45)];IDX=[]
for _n in range(len(T2)):
    IDX+=[_n]
    for _a,_b in HOLD:IDX+=[_n]*_b if _n==_a else []
def scene3(k):
    fr,E,t,ev,_,_=frame_slow(IDX[k],k);panel(fr,E,t,ev,*say3(t-T[F0]));put(fr,txt('Slow motion 3x',20,True,INK,(20,22,26,200),10),PW-24,20,a='r');return fr
FC=68;NC=int(np.argmin(abs(T2-T[FC])))
def scene4(k):
    global _S4
    if k==0 or '_S4' not in globals():
        fr,E,t,ev,inf,z=frame_slow(NC);e=[e for e in ev if e['id']==MAN][0];p=tru(TM[MAN][0],t);D=float(np.linalg.norm(p[:2]-E[:2,3]));im,_=night(E,np.full((PH,PW),D,np.float32),FC,('front_right_camera','right_camera'),lit);_S4=(fr,E,t,ev,e,p,D,im,[i for i in inf if i[0]==MAN][0][2],float(np.linalg.norm(p[:2]-np.array(e['p']))))
    fr,E,t,ev,e,p,D,im,g,err=_S4;o=fr.copy();c=project(E,p);a=ez((k-18)/24)
    if a>0:
        yy,xx=np.mgrid[0:PH,0:PW];r=np.sqrt(((xx-c[0])/(D and 1.9/D*F*.75))**2+((yy-c[1])/(1.9/D*F))**2);m=(np.clip((1.05-r)/.08,0,1)*a)[...,None].astype(np.float32);v=o[:PH].astype(np.float32)*(1-m)+np.clip(im*.95,0,255)*m;o[:PH]=v;poly(o[:PH],smooth(g),(235,215,170),3,0,True)
    panel(o,E,t,ev,'Check: where was he really?',['Photo from a side camera the memory never used.',f'The memory was {err:.1f} m off, {e["lost"]:.1f} s after the',"front camera lost him. This is one person."],TRU(t,ev) if a>.3 else None,FC);return o
def scene5(k):
    o=np.zeros((VH,VW,3),np.uint8);o[:]=BGC;a=ez(k/12);put(o,txt('Night Confidence',64,True),VW/2,360,a,'c');put(o,txt('A night drive that looks like day, and remembers the people the camera has lost.',28,False,SOFT),VW/2,460,a,'c');put(o,txt('Research prototype. One street, calculated afterwards, not tested with drivers.',22,False,SOFT),VW/2,540,a,'c');put(o,txt('github.com/sagadileep/night-confidence',24,True),VW/2,610,a,'c');put(o,txt(CRED,16,False,(150,142,138)),VW/2,VH-50,a,'c');return o
SC=[(scene1,len(TT)),(scene2,len(TT)),(scene3,len(IDX)),(scene4,150),(scene5,105)]
match()
if __name__=='__main__':
    import sys;a=_ARG
    if a[0]=='still':
        o=[]
        for q in a[1:]:
            s,n=map(int,q.split(':'));o.append(cv2.resize(SC[s-1][0](n),(1280,720),interpolation=3))
        cv2.imwrite('../dayl/look/f.jpg',np.vstack(o),[1,90])
    else:
        s=int(a[1]);k,m=int(a[2]),int(a[3]);fn,N_=SC[s-1];lo,hi=N_*k//m,N_*(k+1)//m;P_=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {VW}x{VH} -r 30 -i - -c:v libx264 -preset fast -crf 15 -pix_fmt yuv420p part_{s}_{k}.tmp.mp4'.split(),stdin=subprocess.PIPE)
        for n in range(lo,hi):P_.stdin.write(fn(n).tobytes())
        P_.stdin.close();assert P_.wait()==0;os.replace(f'part_{s}_{k}.tmp.mp4',f'part_{s}_{k}.mp4')
