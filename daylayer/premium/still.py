import sys,os,json,numpy as np,cv2
sys.path.insert(0,'/home/claude/night-confidence/daylayer/live'); os.environ['LIVE_FAKE']='/home/claude/jn'; sys.argv=['x','/home/claude/et']+sys.argv[1:]
import live; live.CW,live.CH=1920,1200; from brain import Drive
drv,k,out,src=sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5]
d=Drive(drv); J=json.load(open(f'/home/claude/ck/{src}/cabin.json')); s=cv2.imread(f'/home/claude/ck/{src}/body.png',-1).shape[1]/J['w']
W,H=1920,1080; Z=W/1600; f=J['f']*Z
def rot(y,p): y,p=np.radians(y),np.radians(p); Ry=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); Rx=np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]]); return Ry@Rx      # x right, y down, z ahead
K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1.]]); Kc=d.Kc; v=live.View(d); 
for q in range(max(k-6,0),k+1): m,_=v.make(cv2.imread(d.file('rgb',q)),cv2.imread(d.file('thermal',q),0))
pit=np.degrees(np.arcsin(d.Lc[2,2]*-1)); R=rot(J['yaw'],-J['pitch']*-1*-1)
view=rot(J['yaw'],J['pitch']*1.); view=rot(J['yaw'],-J['pitch']*-1.) if 0 else rot(J['yaw'],-(-J['pitch'])) 
cam=rot(0,float(sys.argv[6]) if len(sys.argv)>6 else 3.3)
# y points down: looking down by 7 degrees tilts the axis towards +y
def look(y,down): y,dn=np.radians(y),np.radians(down); z=np.array([np.sin(y)*np.cos(dn),np.sin(dn),np.cos(y)*np.cos(dn)]); x=np.cross([0,1,0],z); x/=np.linalg.norm(x); return np.stack([x,np.cross(z,x),z],1)
A=look(J['yaw'],-J['pitch']); B=look(0,float(sys.argv[6]) if len(sys.argv)>6 else 3.3)
Hm=Kc@B.T@A@np.linalg.inv(K); wide=cv2.copyMakeBorder(cv2.GaussianBlur(m,(0,0),1),0,0,500,500,cv2.BORDER_REPLICATE); g=np.clip(np.r_[np.linspace(0,1,500),np.ones(1920),np.linspace(1,0,500)],0,1)**3
wide[:,500:2420]=m; wide=(cv2.GaussianBlur(wide,(0,0),14)*(1-np.clip((np.r_[np.linspace(0,1,540)**8,np.ones(1840),np.linspace(1,0,540)**8]),0,1))[None,:,None]+wide*np.clip((np.r_[np.linspace(0,1,540)**8,np.ones(1840),np.linspace(1,0,540)**8]),0,1)[None,:,None])*g[None,:,None]
Hm=np.array([[1,0,500],[0,1,0],[0,0,1.]])@Hm; im=cv2.warpPerspective(wide.astype(np.float32),Hm,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)*1.25
C=np.array([[s*Z**-1,0,(J['w']-1600)/2*s],[0,s*Z**-1,(J['h']-900)/2*s],[0,0,1.]])
def disp(q,t):   # a small picture on one of the car's own screens
    P=np.array(t); V=np.stack([P[:,0],-P[:,2],P[:,1]],1)@A; uv=np.float32([[f*a/c+W/2,f*b/c+H/2] for a,b,c in V]); h,w=q.shape[:2]; return cv2.warpPerspective(q,cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),uv),(W,H),flags=cv2.INTER_AREA)
sp=np.zeros((370,1230,3),np.uint8); live.T(sp,615,210,f'{d.speed(k)*3.6:.0f}',190,(240,240,235),500,'c'); live.T(sp,615,275,'km/h',44,(170,170,165),400,'c')
md=np.zeros((370,1230,3),np.uint8); c=(615,330)
for r in(110,200,290): cv2.ellipse(md,c,(r*2,r),0,200,340,(90,84,78),3,16)
cv2.ellipse(md,c,(300,150),0,215,325,(0,190,255),6,16); cv2.rectangle(md,(595,300),(635,360),(235,235,230),-1,16)
for g_ in('body','mirror','wheel'):
    q=cv2.imread(f'/home/claude/ck/{src}/{g_}.png',-1).astype(np.float32)/65535; q[...,:3]=q[...,:3]*q[...,3:]; q=cv2.warpPerspective(q,C,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP); a=q[...,3:]; im=im*(1-a)+np.clip(q[...,:3]*(1.9 if g_=='wheel' else 1.35),0,1)*255
    if g_=='body': im+=disp(sp,J['screens']['speed'])*.8+disp(md,J['screens']['middle'])*.8
if len(sys.argv)>7:
    from brain import *; DD={n:json.load(open(f'/home/claude/jn/{n}.json')) for n in('old','rain','cam')}; B_,V_=Joined(d),Places(d); cc=[]
    for q in range(k+1): t_=f'{d.name}/{q}'; cc=DD['cam'][t_] if q%2==0 else cc; r_=d.radar(q); x_=B_.step(q,cv2.imread(d.file('thermal',q),0),dict(old=DD['old'][t_],rain=DD['rain'][t_],cam=cc),r_); p_,_=V_.step(q,x_,r_,cc,d.m['limit'])
    Hi=np.linalg.inv(Hm)
    for p in p_:
        if p['a'] and p['n']>2: b=d.th2cam(p['a']['b']); u=Hi@np.array([(b[0]+b[2])/2+500,b[1]-14,1]); u=u[:2]/u[2]; print('person',np.linalg.norm(p['X']).round(1),u); cv2.circle(im,(int(u[0]),int(u[1])),6,(215,240,255),-1,16)
cv2.imwrite(out,np.clip(im,0,255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,93]); print(d.name,pit)
