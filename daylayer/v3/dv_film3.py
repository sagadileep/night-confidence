import sys
from dv_view3 import *
from PIL import Image,ImageDraw,ImageFont
exec(open('dv_final.py').read().split('n1=tag(')[0].split('W,H=1280,720')[1])   # font, tag, put
FW,FH=1280,720
n_=lambda a:min(30,max(1,round((ts[a+1]-ts[a])*30)))
SEQ=[(a,k/n_(a)) for a in range(146,234) for k in range(n_(a))]
A0=next(i for i,x in enumerate(SEQ) if x[0]==153);A1=next(i for i,x in enumerate(SEQ) if x[0]==232)
N_=A1-A0;ease=lambda x:(lambda q:q*q*q*(q*(6*q-15)+10))(np.clip(x,0,1));PA=int(cv2.VideoCapture('pA.mp4').get(7))
t0=tag("Tonight's camera");t1=tag('Night Confidence');t2=tag('Street: real daytime photos of this road',19,False);t3=tag("Orange: tonight's people and bikes",19,False);t4=tag("Sketched cars: placed where tonight's camera saw them",19,False)
cr=tag('Recorded drive, processed afterwards. Seen from a virtual camera. Data: Oxford RobotCar (CC BY-NC-SA 4.0)',14,False,7);ti=tag("Tonight's camera",15,True,7)
def main(lo,hi,out):
    p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {FW}x{FH} -r 30 -i - -c:v libx264 -preset medium -crf 17 -threads 1 -pix_fmt yuv420p {out}.tmp.mp4'.split(),stdin=subprocess.PIPE)
    cap=None
    for i in range(lo,hi):
        g=A0+i;f,q=('pA.mp4',g) if g<PA else ('pB.mp4',g-PA)
        if cap is None or cap[0]!=f:
            c=cv2.VideoCapture(f);[c.grab() for _ in range(q)];cap=(f,c)
        _,fr=cap[1].read();fr=fr[40:760];night_,drv=fr[:,:1280],fr[:,1280:];t=i/30;a,s=SEQ[g];end=N_/30
        w=ease((t-2.4)/1.5);L=(t-4.3)/3.4
        if L<=0:
            x=int(FW*(1-w));o=drv.copy();o[:,:x]=night_[:,:x]
            if 2<x<FW-2:o[:,x-1:x+2]=255
        else:
            b=10.3*ease((L-.12)/.88);u=2.7*ease(L/.75);pi=13*ease((L-.1)/.9);e=float(np.clip((b-3.6)/1.6,0,1))
            v=view(a,s,b,u,pi,ego=1 if e>=1 else 0)
            if 0<e<1:v=cv2.addWeighted(v,1-e,view(a,s,b,u,pi,ego=1),e,0)
            o=v[40:760].copy();k=ease(L/.3)
            if k<1:o=cv2.addWeighted(drv,1-k,o,k,0)
        out_=ease((t-(end-2.6))/1.0);ins=np.clip((L-.75)/.25,0,1)
        put(o,t0,22,22,1-ease((t-2.6)/.6))
        on=ease((t-3.7)/.6);put(o,t1,22,22,on*(1-out_));put(o,t2,22,72,on*(1-out_));put(o,t3,22,116,on*(1-out_));put(o,t4,22,160,ins*(1-out_))
        if ins>0:
            sc=.3+.7*out_;iw,ih=int(FW*sc)//2*2,int(FH*sc)//2*2;m=int(22*(1-out_));x0,y0=FW-iw-m,m;sm=cv2.resize(night_,(iw,ih),interpolation=cv2.INTER_AREA)
            r=o[y0:y0+ih,x0:x0+iw];o[y0:y0+ih,x0:x0+iw]=cv2.addWeighted(r,1-ins,sm,ins,0)
            if out_<1:
                cv2.rectangle(o,(x0-1,y0-1),(x0+iw,y0+ih),(235,235,235),1,cv2.LINE_AA);put(o,ti,x0+8,y0+8,ins*(1-out_))
            else:put(o,t0,22,22)
        put(o,cr,22,FH-38);p.stdin.write(o.tobytes())
        if i%50==0:print(i,flush=True)
    p.stdin.close();p.wait();os.replace(out+'.tmp.mp4',out)
if __name__=='__main__':
    if sys.argv[1]=='n':print(N_)
    else:main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
