import cv2,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
W,H=1280,720
def font(s,b=False): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf'%('-Bold' if b else ''),s)
def tag(t,s=23,b=True,pad=12):
    f=font(s,b);l=f.getbbox(t);im=Image.new('RGBA',(l[2]+2*pad,l[3]+2*pad));d=ImageDraw.Draw(im);d.rounded_rectangle([0,0,im.width-1,im.height-1],9,fill=(12,14,18,190));d.text((pad,pad-2),t,font=f,fill=(255,255,255,255));return np.array(im)[:,:,[2,1,0,3]].astype(np.float32)
def put(fr,t,x,y,o=1.):
    if o<=0:return
    h,w=t.shape[:2];r=fr[y:y+h,x:x+w].astype(np.float32);a=t[...,3:]/255*o;fr[y:y+h,x:x+w]=(r*(1-a)+t[...,:3]*a).astype(np.uint8)
n1=tag('What the camera sees tonight');d1=tag('Night Confidence day view');d2=tag('Street: daytime photos.  Cars, bikes, people: tonight.',19,False);d3=tag('Orange outline: person or bike found by the AI',19,False)
c=tag('Recorded drive, processed afterwards. Data: Oxford RobotCar (CC BY-NC-SA 4.0)',14,False,7)
caps=[cv2.VideoCapture(f) for f in('pA.mp4','pB.mp4')];T=sum(int(k.get(7)) for k in caps);dur=T/30;print('seconds',dur)
kx=[0,3.2,5.0,13.5,15.0,dur-4.2,dur-2.6,dur];ky=[1,1,.5,.5,0,0,1,1]
p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {W}x{H} -r 30 -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart Night_Confidence_day_view.mp4'.split(),stdin=subprocess.PIPE)
i=0
for k in caps:
    while True:
        ok,f=k.read()
        if not ok:break
        f=f[40:760];n,d=f[:,:W],f[:,W:];t=i/30;j=np.searchsorted(kx,t,'right')-1;j=min(j,6);u=(t-kx[j])/(kx[j+1]-kx[j]);u=u*u*(3-2*u);x=int(W*(ky[j]*(1-u)+ky[j+1]*u))
        o=d.copy();o[:,:x]=n[:,:x]
        if 2<x<W-2:o[:,x-1:x+2]=255
        put(o,n1,22,22,np.clip((x-460)/80,0,1));on=np.clip((W-560-x)/80,0,1)
        for tg,y in((d1,22),(d2,72),(d3,116)):put(o,tg,W-22-tg.shape[1],y,on)
        put(o,c,22,H-40);p.stdin.write(o.tobytes());i+=1
p.stdin.close();p.wait()
