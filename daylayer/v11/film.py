import subprocess,sys,json,pickle
from trk import *;from radcar import movers;from functools import lru_cache;from PIL import Image,ImageDraw,ImageFont
_s=open('/home/claude/night-confidence/daylayer/v8/film.py').read();FR,FB='/usr/share/fonts/opentype/inter/Inter-Regular.otf','/usr/share/fonts/opentype/inter/Inter-SemiBold.otf';INK=(233,239,241);SOFT=(182,173,169);BGC=(28,23,21);VW,VH=PW,PH=1920,840;FW,FH,TOP=1920,1080,112;SC=1.5;AMB=(31,190,255);RED=(60,70,240)
exec(_s[_s.index('@lru_cache(400)'):_s.index('SRC={}')]);exec(_s[_s.index('def poly('):_s.index('def dayview(')])
sec=lambda t:(t-t0)/1e9
IDX={t:k for k,t in enumerate(F)}
def frame_at(s):
    """neighbouring recorded pictures and the share between them"""
    q=np.array([sec(t) for t in F]);k=int(np.clip(np.searchsorted(q,s)-1,0,len(q)-2));return F[k],F[k+1],float(np.clip((s-q[k])/max(q[k+1]-q[k],1e-3),0,1))
@lru_cache(6)
def flow(a,b,x):
    A,B=[cv2.cvtColor(cv2.imread(f'e/{t}{x}.jpg'),6) for t in(a,b)];d=cv2.DISOpticalFlow_create(1);d.setFinestScale(1);return cv2.imread(f'e/{a}{x}.jpg'),cv2.imread(f'e/{b}{x}.jpg'),d.calc(A,B,None),d.calc(B,A,None)
YY,XX=np.mgrid[0:560,0:1280].astype(np.float32)
def pic(s,x=''):
    a,b,f=frame_at(s);A,B,u,v=flow(a,b,x)
    if f<.02:o=A
    elif f>.98:o=B
    else:o=cv2.addWeighted(cv2.remap(A,XX-u[...,0]*f,YY-u[...,1]*f,1,borderMode=1),1-f,cv2.remap(B,XX-v[...,0]*(1-f),YY-v[...,1]*(1-f),1,borderMode=1),f,0)
    return cv2.resize(o,(VW,VH),interpolation=cv2.INTER_CUBIC)
# --- people: one track each, remembered for a moment
TK=[];H={}
for t in F:
    P=sorted(ST[t]['people'],key=lambda h:-h['q']);us=set();lv=[k for k in TK if (t-k['t'])/1e9<1.2]
    be=lambda X:np.degrees(np.arctan2(X[1],X[0]))
    for k in lv:
        c=[(abs(be(h['X'])-be(k['X']))/3.5+abs(np.log(h['Z']/k['Z']))*1.2,i) for i,h in enumerate(P) if i not in us]
        if c and min(c)[0]<1.6 and abs(be(P[min(c)[1]]['X'])-be(k['X']))<5:
            h=P[min(c)[1]];us.add(min(c)[1]);dt=(t-k['t'])/1e9;pred=k['Z']-ST[t]['v']*dt;g=.5 if h['laser'] else .15;k['Z']=pred+g*(h['Z']-pred);k.update(t=t,X=h['X']*k['Z']/h['Z'],n=k['n']+1,h=h,f=t)
    for i,h in enumerate(P):
        if i not in us and h['q']>.4:k=dict(id=len(TK),t=t,X=h['X'],Z=h['Z'],n=1,h=h,f=t);TK.append(k)
    H[t]=[dict(id=k['id'],X=k['X'].copy(),Z=k['Z']-ST[t]['v']*(t-k['t'])/1e9,h=k['h'],f=k['f'],seen=k['t']==t,n=k['n']) for k in TK if (t-k['t'])/1e9<1.2]
GOOD={k['id'] for k in TK if k['n']>=40};print('tracks',[(k['id'],k['n'],round(sec(k['t']),1)) for k in TK if k['n']>=6])
@lru_cache(300)
def heat(t,i):
    """warm shape of a person in the thermal picture"""
    h=[e for e in H[t] if e['id']==i][0]['h'];f=t
    T=cv2.imread(f"{n}/ir/{R[f]['ir']}.jpg",0).astype(np.float32);x0,y0,x1,y1=h['b'];w,hh=x1-x0,y1-y0;X0,Y0,X1,Y1=int(max(0,x0-.35*w-2)),int(max(0,y0-.08*hh-2)),int(min(640,x1+.35*w+3)),int(min(512,y1+.08*hh+3));s=cv2.bilateralFilter(T,5,12,1.6)[Y0:Y1,X0:X1];S=cv2.GaussianBlur(cv2.resize(s,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC),(0,0),3.2);ew=max(4,int((x0-X0)*4));sd=np.c_[S[:,:ew],S[:,-ew:]];bg=np.convolve(np.pad(np.percentile(sd,55,axis=1),12,'edge'),np.ones(25)/25,'valid')[:,None];D=S-bg;ins=D[int((y0-Y0)*6):int((y1-Y0)*6),int((x0-X0)*6):int((x1-X0)*6)];pk=max(np.percentile(ins,93),6);m=(D>.36*pk).astype(np.uint8);gx=(np.arange(S.shape[1])>(x0-X0-.08*w)*6)&(np.arange(S.shape[1])<(x1-X0+.08*w)*6);m*=gx[None].astype(np.uint8);r=max(3,int(.07*w*6))|1;m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(2*r+1,2*r+1)));m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(2,(r,r)));k,lb,st,_=cv2.connectedComponentsWithStats(m)
    if k>1:m=np.isin(lb,[j for j in range(1,k) if st[j,4]>.12*st[1:,4].max()]).astype(np.uint8)
    ff=cv2.copyMakeBorder(m,1,1,1,1,0);cv2.floodFill(ff,None,(0,0),2);m=(ff[1:-1,1:-1]!=2).astype(np.uint8)
    return m,np.clip(.42+.6*D/pk,0,1.1),X0,Y0
def col(T,Y=5.,Z_=1.6):
    if T is None or T>Y:return None
    q=float(np.clip((Y-T)/(Y-Z_),0,1));return(int(31+8*q),int(212-140*q),255)
def view(s,ui=True):
    """what the driver would see at second s"""
    v=pic(s);a,b,f=frame_at(s);t=a if f<.5 else b;vs=ST[t]['v'];tags=[]
    A={e['id']:e for e in H[a]};B={e['id']:e for e in H[b]}
    # moving cars, radar decides
    M=CARS.get(IDX[a]),CARS.get(IDX[b])
    if M[0] or M[1]:
        m0=M[0] or M[1];m1=M[1] or M[0];D=m0['D']*(1-f)+m1['D']*f;Yl=m0['Y']*(1-f)+m1['Y']*f;w=m0['w'];X=np.array([[D,Yl+.95,-1.45],[D,Yl-.95,-1.45],[D,Yl-.95,.0],[D,Yl+.95,.0]]);u,_=proj(KC,X);u=u*SC;T=D/max(-w+vs,1);k=col(T,6,1.8) or (205,216,216);c=(M[0] if f<.5 else M[1]) or m0
        if D>4.5:
            if c.get('m') is not None:
                p=c['m'].astype(float)*SC;st=max(1,len(p)//220);p=p[::st];poly(v,p,k,2,0,False,.55);y=p[:,1].min();x=p[:,0].mean()
            else:
                p=np.array([[u[0,0]-6,u[2,1]-6],[u[1,0]+6,u[2,1]-6],[u[1,0]+6,u[0,1]+6],[u[0,0]-6,u[0,1]+6]]);poly(v,p,k,2,0,True,.4);y=p[:,1].min();x=p[:,0].mean()
            tags.append((x,y,f'{D:.0f} m   {-w*3.6:.0f} km/h towards us',k,1))
    for i in sorted(set(A)|set(B)):
        if i not in GOOD:continue
        e0=A.get(i) or B.get(i);e1=B.get(i) or A.get(i);Z=e0['Z']*(1-f)+e1['Z']*f;X=e0['X']/max(e0['Z'],.1)*(1-f)+e1['X']/max(e1['Z'],.1)*f;X=X*Z
        if Z<3:continue
        e,tt=(e0,a) if f<.5 and i in A else (e1,b);al=np.zeros((VH,VW),np.float32);gr=np.zeros((VH,VW),np.float32);c0,_=proj(KC,X)
        m,g,X0,Y0=heat(tt if any(q['id']==i for q in H[tt]) else (a if i in A else b),i);h_,w_=m.shape;bb=e['h']['b'];sc=KC[6]/KT[6]*SC;cx,cy=((bb[0]+bb[2])/2-X0+.4)*6,((bb[1]+bb[3])/2-Y0+.4)*6;zz=sc/6*(e['h']['Z']/Z if e['h']['laser'] else 1);W=np.float32([[zz,0,c0[0]*SC-cx*zz],[0,zz,c0[1]*SC-cy*zz]]);aa=cv2.warpAffine(cv2.GaussianBlur(m.astype(np.float32),(0,0),2.2),W,(VW,VH));gg=cv2.warpAffine(g.astype(np.float32),W,(VW,VH));side=abs(X[1]);Ta=X[0]/max(vs,1.);Ts=max(0,(side-1.35)/1.5);k=col(Ta,5,1.6) if Ta>=Ts else None;seen=e['seen']
        if seen or Z>9:
            if seen:
                cc=np.array([62,66,74],np.float32)*(1-gg[...,None])+np.array([200,226,244],np.float32)*gg[...,None];ys,xs=np.nonzero(aa>.01)
                if len(ys):y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1;q=aa[y0:y1,x0:x1,None]*.94;v[y0:y1,x0:x1]=(v[y0:y1,x0:x1]*(1-q)+np.clip(cc[y0:y1,x0:x1],0,255)*q).astype(np.uint8)
            L=cv2.GaussianBlur(aa,(0,0),2.6);cs=[c for c in cv2.findContours((L>.25).astype(np.uint8),0,cv2.CHAIN_APPROX_NONE)[0] if len(c)>24]
            for c in cs:poly(v,c[:,0].astype(float),k or (210,220,220),2 if k else 1,0,not seen,.7 if k else .3)
            if cs:p=np.vstack(cs)[:,0];tags.append((p[:,0].mean(),p[:,1].min(),f'{Z:.0f} m',k or (205,216,216),0))
    if ui:
        U=[]
        for x,y,tx,k,b_ in sorted(tags,key=lambda q:q[4]):
            w_=190 if b_ else 55
            while any(abs(x-a)<w_+c and abs(y-b)<50 for a,b,c in U):y-=54
            U.append((x,y,w_));put(v,txt(tx,30 if b_ else 28,True,(20,20,20),(k[0],k[1],k[2],255)[2::-1]+(255,),8),float(np.clip(x,90,VW-90)),max(6,y-62),1,'c')
    return v
# --- the oncoming car: radar first, camera outline when the camera shows it
CARS={};last=None
for t in F:
    if not 149.3<=sec(t)<=161:continue
    v,o=movers(t);o=[q for q in o if q[3]>=8 and 0.<q[1]<7.5 and (last is None or abs(q[0]-(last['D']-(vs_:=(-last['w']+last['v'])*(t-last['t'])/1e9)))<6)]
    if o:
        q=min(o,key=lambda q:abs(q[1]-(last['Y'] if last else 5)));D,Y,w=q[0],q[1],q[2]
        if last:g=.45;pred=last['D']-(-last['w']+last['v'])*(t-last['t'])/1e9;D=pred+g*(D-pred);Y=last['Y']+.3*(Y-last['Y']);w=last['w']+.35*(w-last['w'])
        last=dict(D=D,Y=Y,w=w,v=v,t=t,m=None)
    elif last and (t-last['t'])/1e9<.9:last=dict(last,D=last['D']-(-last['w']+last['v'])*(t-last['t'])/1e9,t=t,m=None,miss=1)
    else:continue
    c=[c for c in ST[t]['cars'] if abs(c['Z']-last['D'])<5 and abs(c['X'][1]-last['Y'])<2.2 and c['b'][2]-c['b'][0]>26]
    if c:c=max(c,key=lambda c:c['q']);last['m']=c['m']
    CARS[IDX[t]]=dict(last)
@lru_cache(8)
def ir(t):
    a=cv2.imread(f"{n}/ir/{R[t]['ir']}.jpg",0)[84:412];return cv2.cvtColor(a,8)
def therm(s,w=480,box=True):
    a,b,f=frame_at(s);t=a if f<.5 else b;v=cv2.resize(ir(t),(w,int(w*328/640)),interpolation=cv2.INTER_AREA if w<640 else cv2.INTER_CUBIC);k=w/640
    if box:
        for e in H[t]:
            if e['id'] in GOOD and e['seen']:b_=e['h']['b'];cv2.rectangle(v,(int(b_[0]*k-4),int((b_[1]-84)*k-4)),(int(b_[2]*k+4),int((b_[3]-84)*k+4)),AMB,2,cv2.LINE_AA)
    return v
def base():f=np.zeros((FH,FW,3),np.uint8);f[:]=BGC;return f
def head(f,a,b,o=1.):put(f,txt(a,40,True),56,26,o);put(f,txt(b,28,False,SOFT),FW-56,38,o,'r')
def foot_(f,a,b='',o=1.):put(f,txt(a,34,True),56,TOP+VH+26,o);put(f,txt(b,27,False,SOFT),56,TOP+VH+74,o)
def inset(v,s):
    q=therm(s);h,w=q.shape[:2];cv2.rectangle(v,(VW-w-26,22),(VW-22,h+27),INK,2);v[25:25+h,VW-w-24:VW-24]=q;put(v,txt('Thermal camera',22,True,INK,(21,23,28,190),6),VW-w-16,h-12)
def clip():
    for i in range(84):
        f=base();o=ez(i/15)*ez((84-i)/12);put(f,txt('Night Confidence',84,True),FW/2,390,o,'c');put(f,txt('Rain, headlights and a cyclist',40,False,SOFT),FW/2,515,o,'c');put(f,txt('Real recording, Hamilton, Canada, August 2022',28,False,SOFT),FW/2,600,o,'c');yield f
    a,b=145.0,151.9;N=int((b-a)*30)
    for i in range(N+45):
        s=a+min(i,N-1)/30;f=base();f[TOP:TOP+VH]=pic(s,'.r');head(f,'The normal camera','real speed' if i<N else 'stopped');foot_(f,'Can you see the cyclist?' if i<N else 'On the left, at the kerb, in front of the parked cars.','The headlights of the oncoming car blind the camera.' if i>60 and i<N else '',ez(i/12));yield f
    N=int((b-a)*60)
    for i in range(N):
        s=a+i/60;v=view(s)
        if i<62:
            c=int(VW*ez((i-8)/52));r=pic(s,'.r');v[:,c:]=r[:,c:]
            if 0<c<VW:cv2.line(v,(c,0),(c,VH),INK,4)
        inset(v,s);f=base();f[TOP:TOP+VH]=v;head(f,'What the driver would see','half speed')
        foot_(f,*(('The headlights are dimmed, the dark parts are lifted.','') if i<110 else ('The thermal camera finds the cyclist from about 50 m.','The normal camera does so steadily only from about 18 m.') if s<149.5 else ('Behind the headlights: the radar hears a car, still about 100 m away.','It measures the speed directly, through rain and glare.')));yield f
    a,b=151.9,160.3;N=int((b-a)*30)
    for i in range(N):
        s=a+i/30;v=view(s);inset(v,s);f=base();f[TOP:TOP+VH]=v;head(f,'What the driver would see','real speed');foot_(f,'Dashed: only the radar has it. Full outline: the camera sees the car too.' if s<157.5 else 'Yellow to red: the closer in time, the stronger the colour.','The car slows down. The radar reads it at once.' if 155.5<s<157.5 else '');yield f
    a,b=115.,126.6;N=int((b-a)*30)
    for i in range(N):
        s=a+i/30;v=view(s)
        if i<56:
            c=int(VW*ez((i-8)/46));r=pic(s,'.r');v[:,c:]=r[:,c:]
            if 0<c<VW:cv2.line(v,(c,0),(c,VH),INK,4)
        inset(v,s);f=base();f[TOP:TOP+VH]=v;head(f,'A minute earlier: someone in dark clothes','real speed');foot_(f,'Walking on the road, away from us, at about 4 km/h.' if s<121 else 'Yellow to red: this person could still step in front of us.','Distance from the laser, walking speed from the radar.' if s<121 else '');yield f
    for i in range(225):
        f=base();o=ez(i/12);head(f,'What the radar can do in the rain','measured on three rainy night drives',o)
        for j,(x,l,m) in enumerate((('95 %','of labelled cars seen, up to 40 m','1,365 labelled moments; about 30 % would be hit by luck. In dry dusk: 98 %.'),('0.6 km/h','typical error of the measured speed','For cars that move against us faster than 7 km/h, compared with the laser labels.'),('105 m','first echo of the oncoming car','Hidden in its own headlights for the camera.'))):
            q=ez((i-12-j*14)/14);y=220+j*230;put(f,txt(x,104,True,AMB),120,y,q);put(f,txt(l,40,True),760,y+16,q);put(f,txt(m,29,False,SOFT),760,y+74,q)
        yield f
    for i in range(170):
        f=base();o=ez(i/12)*ez((170-i)/12);put(f,txt('What to know',48,True),160,190,o)
        for j,l in enumerate(('Calculated afterwards from recorded drives. It is not live and not a driving aid.','No daytime recording of this street exists, so this is tonight\'s picture, brightened.','Pictures between the recorded ones (10 per second) are calculated.','One chosen street. The radar numbers come from all three rainy drives.','An alert colour means "could still happen", not "will happen".')):put(f,txt(l,32),160,300+j*74,o)
        put(f,txt('Data: CMHT Autonomous Dataset, McMaster University (Zhang et al. 2025), CC0. Number plates blurred.',25,False,SOFT),160,760,o);put(f,txt('Independent student project by Saga Dileep Sai, made with AI help.',25,False,SOFT),160,804,o);yield f
if __name__=='__main__':
    print({round(sec(F[k]),1):(round(c['D']),round(c['w']*3.6),c['m'] is not None) for k,c in CARS.items() if k%5==0})
    if sys.argv[1]=='v':
        L=[cv2.resize(view(float(s)),(960,420),interpolation=3) for s in sys.argv[2:]]
        while len(L)%2:L.append(L[0]*0)
        cv2.imwrite('y.jpg',np.vstack([np.hstack(L[i:i+2]) for i in range(0,len(L),2)]))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-crf','18','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','out.part.mp4'],stdin=subprocess.PIPE);c=0
        for f in clip():p.stdin.write(cv2.cvtColor(f,4).tobytes());c+=1
        p.stdin.close();assert p.wait()==0;import os;os.replace('out.part.mp4','out.mp4');print(c/30,'s')
