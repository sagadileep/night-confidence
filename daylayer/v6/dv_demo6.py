"""the same view as a plain film, with a scripted head turn (normal setting: yellow 5 s, red 3 s)"""
import cv2,numpy as np,json,subprocess
exec(open('dv_final.py').read().split('n1=tag(')[0].split('W,H=1280,720')[1])
from PIL import Image,ImageDraw,ImageFont
FW,FH=1280,720;HALFA=np.radians(78);D_=760;UP=.46;Y,R=5.,3.;hx=.835;hy=hx*FH/FW;J=json.load(open('eye/eye5.json'));c=cv2.VideoCapture('eye/eye5.mp4');vh=int(c.get(4));PH=vh-384;PW=int(c.get(3))
X,Y_=np.meshgrid(((np.arange(FW)+.5)/FW*2-1)*hx,((np.arange(FH)+.5)/FH*2-1)*hy+.03);r=np.sqrt(1+X*X);TH=np.arctan(X).astype(np.float32);EY=(Y_/r).astype(np.float32);LIM=HALFA-np.arctan(hx)
def col(T):
    if T is None or T>Y:return None
    if T<=R:return (43,58,255)
    q=(Y-T)/(Y-R)*.75;return (int(31+12*q),int(210-152*q),255)
t0=tag('Night Confidence: night comfort setting');cr=tag('Recorded drive, processed afterwards. Not a driving aid. Data: Oxford RobotCar (CC BY-NC-SA 4.0)',14,False,7);ti=tag("Tonight's camera",15,True,7);cache={}
def T_(s,*a):
    k=(s,*a);cache.setdefault(k,None)
    if cache[k] is None:cache[k]=tag(s,*a)
    return cache[k]
p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {FW}x{FH} -r 30 -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart Night_Confidence_night_comfort.mp4'.split(),stdin=subprocess.PIPE)
yaw=0.;vel=0.;ease=lambda x:(lambda q:q*q*(3-2*q))(np.clip(x,0,1));gone=0;seen=False
for n,j in enumerate(J):
    ok,f=c.read()
    if not ok:break
    c0=next((e for e in j['p'] if e['id']==0),None);tg=np.clip(c0['th']*(1 if abs(c0['th'])>.22 else .3),-LIM,LIM) if c0 else 0;vel+=((tg-yaw)*.012-vel*.2);yaw+=vel;th=TH+yaw
    day=cv2.remap(f[:PH],((th+HALFA)*D_-.5).astype(np.float32),((EY+UP)*D_-.5).astype(np.float32),cv2.INTER_CUBIC,borderMode=1);nt=f[PH:,:640];w=ease((n/30-2.2)/1.3);o=day
    lin=(day.astype(np.float32)/255.)**2.2;L_=lin@np.array([.0722,.7152,.2126],np.float32);k_=(1.55/(L_+.55))[...,None]*np.array([.86,.95,1.],np.float32);near=0
    if c0 and 'pts' in c0:
        a_=np.array(c0['pts']);mid=(a_.min(0)+a_.max(0))/2;sz=(a_.max(0)-a_.min(0))*np.array([.75,.65])+.01;q_=np.hypot((th-mid[0])/sz[0],(EY-mid[1])/sz[1]);q_=np.clip((q_-.75)/.75,0,1);near=1-q_*q_*(3-2*q_)
    br=.12*(1+2.2*near) if np.ndim(near) else np.full(L_.shape,.12,np.float32)
    day=(np.clip(lin*k_*br[...,None],0,1)**(1/2.2)*255).astype(np.uint8);o=day
    if w<1:
        nx=(np.tan(np.clip(th,-1.2,1.2))*491.522+322.07).astype(np.float32);ny=(491.522*EY/np.maximum(np.cos(th),.05)+246.94).astype(np.float32);ng=cv2.remap(nt,nx,ny,cv2.INTER_CUBIC,borderMode=0);x=int(FW*(1-w));o=day.copy();o[:,:x]=ng[:,:x]
        if 2<x<FW-2:o[:,x-1:x+2]=255
    say=''
    for e in j['p']:
        k=col(e['T']);hot=e['T'] is not None and e['T']<=R
        if 'pts' in e and w>=1:
            a=np.array(e['pts']);d=a[:,0]-yaw
            if np.abs(d).max()<1.3:
                x=np.tan(d);yv=a[:,1]*np.sqrt(1+x*x);q=np.stack([(x/hx+1)*FW/2,((yv-.03)/hy+1)*FH/2],1);qi=np.int32(q*8)
                if hot:l=o.copy();cv2.fillPoly(l,[qi],k,cv2.LINE_AA,3);o=cv2.addWeighted(o,.8,l,.2,0)
                gl=np.zeros((FH,FW),np.uint8);cv2.polylines(gl,[qi],True,255,9,cv2.LINE_AA,3);gl=cv2.GaussianBlur(gl,(0,0),7)[...,None]/255.*.7
                kk=np.array(k or (235,235,235),float);o=(o*(1-gl)+kk*gl).astype(np.uint8) if k else o;cv2.polylines(o,[qi],True,tuple(int(v) for v in kk),(4 if hot else 3) if k else 1,cv2.LINE_AA,3)
                if e['T'] is not None:
                    tt=T_('%.1f s'%e['T'],19,True,8);xx=int(np.clip(q[:,0].mean()-tt.shape[1]/2,6,FW-tt.shape[1]-6));yy_=int(np.clip(q[:,1].min()-tt.shape[0]-8,6,FH-60));put(o,tt,xx,yy_)
        if e['id']==0:say='Memory: the camera lost him %d s ago'%round(e['lost']) if e.get('m') else ('Cyclist close: slow down' if hot else 'Cyclist ahead' if k else 'Cyclist seen')
    if c0:seen=True;gone=0
    elif seen:gone+=1;say='No danger any more: memory deleted' if gone<75 else ''
    if w>=1:
        put(o,t0,22,22)
        if say:put(o,T_(say,22,True,12),22,74)
        sm=cv2.resize(nt,(360,216),interpolation=3);o[22:238,FW-382:FW-22]=sm;cv2.rectangle(o,(FW-383,21),(FW-22,238),(235,235,235),1);put(o,ti,FW-374,30)
    else:put(o,T_("Tonight's camera"),22,22,1-w)
    put(o,cr,22,FH-38);p.stdin.write(o.tobytes())
p.stdin.close();p.wait()
