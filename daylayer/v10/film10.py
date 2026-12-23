import subprocess,json;from comp9 import *
FW,FH=1920,1080;TOP=112;N0,N1=11128,11258;NF=781
@lru_cache(2000)
def inf(k):p=f'f/{k:03d}.ok';return json.load(open(p)) if os.path.exists(p) else []
AMB=(31,190,255);OK=(140,200,120)
def base():f=np.zeros((FH,FW,3),np.uint8);f[:]=BGC;return f
def head(f,a,b,o=1.):put(f,txt(a,40,True),56,26,o);put(f,txt(b,28,False,SOFT),FW-56,38,o,'r')
def foot_(f,a,b='',o=1.):put(f,txt(a,34,True),56,TOP+VH+26,o);put(f,txt(b,27,False,SOFT),56,TOP+VH+74,o)
@lru_cache(8)
def camr(n):return cv2.imread(f'{NS}/RGB/{n:06d}.png')
cam=lambda n:cv2.resize(camr(int(round(n))),(VW,VH),interpolation=cv2.INTER_CUBIC)
def thp(t):g=cv2.GaussianBlur(t,(0,0),.7);m=np.median(g);v=np.clip((g-m+110)/330,0,1)**.9;return (v*255).astype(np.uint8)
@lru_cache(8)
def thr_(n):
    v=cv2.resize(thp(th(n)),(1920,774),interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(v,8)
MISS=set(range(11138,11159))
def therm(n,w=940):
    """thermal picture as recorded, with what was found in exactly this picture"""
    n=int(round(n));h=int(w*774/1920)
    if n in MISS:
        f=np.full((h,w,3),30,np.uint8);put(f,txt('no pictures in this recording',28,True,SOFT),w/2,h/2-20,1,'c');return f
    v=cv2.cvtColor(cv2.resize(thp(th(n)),(w,h),interpolation=cv2.INTER_CUBIC),8);e={q['id']:q for q in state(n)};k=w/640
    for q in O.get(n,[]):
        if q['c'] in(0,1) and q.get('id') in e:b=q['b']*k;cv2.rectangle(v,(int(b[0]-3),int(b[1]-3)),(int(b[2]+3),int(b[3]+3)),AMB,2,cv2.LINE_AA)
    return v
def tag(v,k):
    U=[]
    for a,p,c,L in sorted(inf(k),key=lambda t:t[3]):
        if p is None or L<1.5:continue
        p=np.array(p)
        if not 8<p[:,0].mean()<VW-8:continue
        w=tuple(reversed(c)) if c else (216,216,205);t=txt(f'{L:.0f} m',26,True,(20,20,20),(*[int(x) for x in w],255),6);x=float(np.clip(p[:,0].mean(),50,VW-50));y=max(4,p[:,1].min()-52)
        if x<0 or x>VW or any(abs(x-a)<t.shape[1]*.95 and abs(y-b)<46 for a,b in U):continue
        put(v,t,x,y,1,'c');U.append((x,y))
def dayv(k,t=True):v=cv2.imread(f'f/{k:03d}.jpg');(tag(v,k) if t else 0);return v
def above(n,w=1840,h=210,s=20):
    """the street from above, driving to the right"""
    m=np.zeros((h,w,3),np.uint8);m[:]=(36,31,28);E=eye(n);ox,oy=230,118;cv2.rectangle(m,(0,int(oy-5.4*s*.5*1)),(w,int(oy+3.*s*.5)),(56,50,47),-1);z=s*.5
    D=(np.array([np.interp(n,NI,NP[:,1])])[0])%6
    for x in np.arange(-D,w/z,6):cv2.line(m,(int(x*z),int(oy-1.7*z)),(int((x+2.4)*z),int(oy-1.7*z)),(120,140,150),2)
    cv2.rectangle(m,(int(ox-4.4*z),int(oy-.95*z)),(ox,int(oy+.95*z)),(235,235,235),-1,cv2.LINE_AA);v0=speed(n);J=0
    for e in state(n):
        L,S=loc(e['p'],E)
        if L<-18 or L>95:continue
        T0=L/max(v0,1);k=colour(T0,YEL,1.6) if -1<T0<=YEL and (abs(S)-1.35)/1.5<=T0 else (225,215,190);x,y=int((ox+L*z*1.55)*8),int(np.clip(oy+S*z,12,h-12)*8)
        if e['lost']>.12:cv2.circle(m,(x,y),7*8,k,2,cv2.LINE_AA,3)
        else:cv2.circle(m,(x,y),7*8,k,-1,cv2.LINE_AA,3)
    return m
FPS=30
CNT=json.load(open('cam.json'))
def cap(n,col=False):
    if 11138<=n<11159:return('The thermal camera has no pictures for 2 seconds.','Dashed outlines: remembered people. The memory keeps them where they should be.')
    if 11159<=n<11172:return('Seen again, and recognised as the same people.','')
    if n<11138:return('Three people walk on the left.','Thin outline: seen, not in our way.')
    if col:return('Yellow to red: close enough to still step in front of us.','People further away stay in a thin outline.')
    if n<11200:return('More people ahead, on both sides.','Thin outline: seen, not close yet.')
    return('People near the crossing.','The normal camera finds some of them here too, because the crossing has street lights.')
def clip():
    n=390;k=1/3
    for i in range(84):
        f=base();o=ez(i/15)*ez((84-i)/12);put(f,txt('Night Confidence',84,True),FW/2,400,o,'c');put(f,txt('A dark street with many people',38,False,SOFT),FW/2,525,o,'c');put(f,txt('Real recording, Seoul, 1 September 2021',28,False,SOFT),FW/2,600,o,'c');yield f
    for i in range(n):
        x=N0+i*k;f=base();head(f,'What the two cameras see','real speed');r=int(round(x));y=250
        f[y:y+411,14:954]=cv2.resize(camr(r),(940,411),interpolation=3);t=therm(x);f[y+16:y+16+t.shape[0],966:1906]=t;put(f,txt('Normal camera',30,True),14,y-50);put(f,txt('Thermal camera',30,True),966,y-50)
        for b in CNT.get(str(r),[[],[]])[0]:q=np.array(b[1:])*940/1280;cv2.rectangle(f,(int(14+q[0]),int(y+q[1])),(int(14+q[2]),int(y+q[3])),AMB,2,cv2.LINE_AA)
        c=len(CNT.get(str(r),[[],[]])[0]);d=sum(1 for q in O.get(r,[]) if q['c'] in(0,1) and q.get('id') is not None and q['id'] in {e['id'] for e in state(r)}) if r not in MISS else 0
        put(f,txt(f'{c} found',44,True,INK),14,y+440);put(f,txt(f'{d} found',44,True,(31,190,255)),966,y+440);foot_(f,'Yellow boxes: people the computer found in this picture.','',ez(i/12));yield f
    m=NF-1
    for i in range(m):
        f=base();n_=N0+i/6;v=dayv(i)
        if i<75:
            c=int(VW*ez((i-12)/58));g=cv2.resize(camr(int(round(n_))),(VW,VH),interpolation=cv2.INTER_CUBIC);v[:,c:]=g[:,c:]
            if 0<c<VW:cv2.line(v,(c,0),(c,VH),INK,4)
        f[TOP:TOP+VH]=v;head(f,'What the driver would see','half speed');foot_(f,*(('The same moment, as if it were day.','') if i<60 else cap(n_,any(c for _,_,c,_ in inf(i)))));yield f
    for i in range(n):
        x=N0+i*k;f=base();W1=1280;f[TOP:TOP+560,24:24+W1]=cv2.resize(dayv(i*2),(W1,560),interpolation=3);w=568
        for q,(im,l) in enumerate(((camr(int(round(x))),'Normal camera'),(therm(x),'Thermal camera'))):
            h=int(w*im.shape[0]/im.shape[1]);y=TOP+q*292;f[y+34:y+34+h,1328:1328+w]=cv2.resize(im,(w,h),interpolation=3);put(f,txt(l,25,True),1328,y-2)
        head(f,'All together','same seconds, real speed');f[724:934,40:1880]=above(x);put(f,txt('From above. White: our car. Full dot: seen now. Ring: remembered.',25,False,SOFT),56,690);foot_(f,'Driving to the right.' if 0 else 'Everybody the thermal camera found, in one picture for the driver.','');yield f
    for i in range(165):
        f=base();o=ez(i/12)*ez((165-i)/12);put(f,txt('What to know',48,True),160,190,o)
        for j,l in enumerate(('Calculated afterwards from recorded drives. It is not live and not a driving aid.','The daytime pictures were sharpened with an AI tool, which can change small details.','That day\'s cars and people were removed and the gaps painted in.','Distance comes from how tall a person looks, so far away it can be off by several metres.','An alert colour means "could still step out", not "will".')):put(f,txt(l,32),160,300+j*74,o)
        put(f,txt('Data: STheReO (SNU and KAIST), modified. Private version, not for publishing.',25,False,SOFT),160,760,o);put(f,txt('Independent student project by Saga Dileep Sai, made with AI help.',25,False,SOFT),160,804,o);yield f
if __name__=='__main__':
    if sys.argv[1]=='still':
        want=[int(x) for x in sys.argv[2:]];L=[]
        for i,f in enumerate(clip()):
            if i in want:L.append(cv2.resize(f,(960,540),interpolation=3))
            if i>=max(want):break
        while len(L)%2:L.append(L[0]*0)
        cv2.imwrite('st.jpg',np.vstack([np.hstack(L[i:i+2]) for i in range(0,len(L),2)]))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','out.part.mp4'],stdin=subprocess.PIPE);c=0
        for f in clip():p.stdin.write(f.tobytes());c+=1
        p.stdin.close();assert p.wait()==0;os.replace('out.part.mp4','out.mp4');print(c/30,'s')
