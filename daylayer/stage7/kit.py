import numpy as np,cv2,pickle,functools,subprocess,os,json; from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1080,1350,30; FD='/usr/share/fonts/opentype/inter/'; BG=(20,14,11); INK=(246,244,240); DIM=(172,160,150); AMB=(60,190,255); RED=(84,84,255); BLU=(240,190,120); GRN=(140,220,130); CARD=(38,29,25); LINE=(74,60,54)
@functools.lru_cache(None)
def font(z,w,disp): return ImageFont.truetype(FD+('InterDisplay-' if disp else 'Inter-')+w+'.otf',z)
@functools.lru_cache(600)
def text(s,z,w='SemiBold',c=INK,disp=False,sh=False):
    """-> bgr, alpha"""
    f=font(z,w,disp); x0,y0,x1,y1=f.getbbox(s); a_,d_=f.getmetrics(); p=24 if sh else 4; im=Image.new('L',(x1+2*p,a_+d_+2*p),0); ImageDraw.Draw(im).text((p,p),s,font=f,fill=255); a=np.asarray(im,np.float32)/255; bgr=np.empty(a.shape+(3,),np.float32); bgr[:]=c
    if sh: s_=np.clip(cv2.GaussianBlur(a,(0,0),9)*1.1+cv2.GaussianBlur(a,(0,0),2.5)*.6,0,.75); A=a+s_*(1-a); bgr=bgr*(a/np.maximum(A,1e-4))[...,None]; a=A
    return bgr,a,p,x1,a_
def put(im,L,x,y,al=1.):
    """x,y: top left"""
    if al<=.004: return
    bgr,a=L; h,w=a.shape; x,y=int(round(x)),int(round(y)); X0,Y0,X1,Y1=max(x,0),max(y,0),min(x+w,im.shape[1]),min(y+h,im.shape[0])
    if X1<=X0 or Y1<=Y0: return
    s=np.s_[Y0-y:Y1-y,X0-x:X1-x]; q=a[s][...,None]*al; r=im[Y0:Y1,X0:X1]; r[:]=np.clip(r*(1-q)+bgr[s]*q+.5,0,255).astype(np.uint8)
def T(im,s,x,y,z,w='SemiBold',c=INK,al=1.,an='l',disp=False,sh=False):
    """y: baseline"""
    if al<=.004 or not s: return 0
    b,a,p,wd,asc=text(s,z,w,c,disp,sh); xx=x-(wd if an=='r' else wd/2 if an=='c' else 0); put(im,(b,a),xx-p,y-asc-p,al); return wd
def wid(s,z,w='SemiBold',disp=False): return font(z,w,disp).getlength(s)
ez=lambda t: float(np.clip(t,0,1)**2*(3-2*np.clip(t,0,1)))
out=lambda t: float(1-(1-np.clip(t,0,1))**3)
fade=lambda t,a,b,i=.35,o=.35: ez((t-a)/i)*ez((b-t)/o)
def rrect(im,x,y,w,h,r,c,al=1.,line=0):
    x,y,w,h=[int(round(v)) for v in(x,y,w,h)]; k=4; m=rmask(w,h,r,line); X0,Y0=max(x,0),max(y,0); X1,Y1=min(x+w,im.shape[1]),min(y+h,im.shape[0])
    if X1<=X0 or Y1<=Y0: return
    q=m[Y0-y:Y1-y,X0-x:X1-x][...,None]*al; r_=im[Y0:Y1,X0:X1]; r_[:]=(r_*(1-q)+np.float32(c)*q+.5).astype(np.uint8)
@functools.lru_cache(200)
def rmask(w,h,r,line=0):
    im=Image.new('L',(w*3,h*3),0); ImageDraw.Draw(im).rounded_rectangle((0,0,w*3-1,h*3-1),r*3,fill=0 if line else 255,outline=255,width=line*3 or 1); return cv2.resize(np.asarray(im),(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
def ring(im,x,y,r,c,th=5,glow=.8):
    h,w=im.shape[:2]; R=int(r*1.9+40); X0,Y0,X1,Y1=int(max(x-R,0)),int(max(y-R,0)),int(min(x+R,w)),int(min(y+R,h))
    if X1-X0<8 or Y1-Y0<8: return
    o=im[Y0:Y1,X0:X1]
    if glow>0:
        q=np.zeros(((Y1-Y0)//4+1,(X1-X0)//4+1),np.float32); cv2.circle(q,(int((x-X0)*4),int((y-Y0)*4)),int(r*4),1.,max(int(th*.9),3),cv2.LINE_AA,4); q=cv2.GaussianBlur(q,(0,0),5)*1.0*glow; q=cv2.resize(np.clip(q,0,1),(o.shape[1],o.shape[0]))[...,None]; o[:]=np.clip(o+np.float32(c)*q*.75,0,255).astype(np.uint8)
    cv2.circle(im,(int(x*16),int(y*16)),int(r*16),c,int(th),cv2.LINE_AA,4)
def dot(im,x,y,r,c,th=-1): cv2.circle(im,(int(x*16),int(y*16)),int(r*16),c,th,cv2.LINE_AA,4)
V_={c:{w:np.load(f'/home/claude/reel/{c}_{w}.npy',mmap_mode='r') for w in('raw','view','th')} for c in('rain','dry')}; DIS=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); K0=dict(rain=10,dry=0)
GRD={'rain':np.clip(255*(np.clip((np.arange(256)-16)/239.,0,1)**1.05)*1.38,0,255).astype(np.uint8),'dry':np.clip(255*(np.clip((np.arange(256)-9)/246.,0,1)**1.0)*1.35,0,255).astype(np.uint8)}
@functools.lru_cache(8)
def small(c,i): return cv2.cvtColor(cv2.resize(V_[c]['view'][i],(480,300),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
@functools.lru_cache(8)
def flow(c,i): a,b=small(c,i),small(c,i+1); return [cv2.GaussianBlur(DIS.calc(p,q,None),(0,0),2.5) for p,q in((a,b),(b,a))]
# the rain picture: calmer sky (lamps shine in the drops on the lens) and less green
_g=GRD['rain'].astype(np.float32); LR=np.clip(np.dstack([_g*1.27,_g*1.22,_g*1.23]),0,255).astype(np.uint8).reshape(1,256,3)
_v=np.interp(np.arange(1200),[0,400,540],[.42,.60,1.]); SKY=np.repeat(np.repeat((_v*255).astype(np.uint8)[:,None],1920,1)[...,None],3,2)
@functools.lru_cache(4)
def fr(c,what,i):
    if what=='raw': return np.array(V_[c]['raw'][i])
    if c=='dry': return cv2.LUT(np.array(V_[c]['view'][i]),GRD[c])
    return cv2.multiply(cv2.LUT(np.array(V_[c]['view'][i]),LR),SKY,scale=1/255)
def cut(c,what,k,x0,y0,w,h,ow,oh):
    """clip c at picture number k (may lie between two), a part of it, at any size"""
    N=len(V_[c]['raw']); t=float(np.clip(k-K0[c],0,N-1)); i=min(int(t),N-2); f=t-i; u=np.dstack(np.meshgrid(x0+(np.arange(ow,dtype=np.float32)+.5)*w/ow-.5,y0+(np.arange(oh,dtype=np.float32)+.5)*h/oh-.5)).astype(np.float32)
    if w/ow>=1.6: big=lambda A,m: cv2.remap(cv2.resize(A,(960,600),interpolation=cv2.INTER_AREA),m/2,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    else: big=lambda A,m: cv2.remap(A,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if f<.03: return big(fr(c,what,i),u)
    if f>.97: return big(fr(c,what,i+1),u)
    F,G=[cv2.remap(q,u/4,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*4 for q in flow(c,i)]; return cv2.addWeighted(big(fr(c,what,i),u-F*f),1-f,big(fr(c,what,i+1),u-G*(1-f)),f,0)
def write(name,n,draw,start=0):
    p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-crf','16','-preset','medium','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-vf','scale=out_color_matrix=bt709:out_range=tv',f'{name}.part.mp4'],stdin=subprocess.PIPE)
    for i in range(n): p.stdin.write(cv2.cvtColor(draw(i/FPS),cv2.COLOR_BGR2RGB).tobytes())
    p.stdin.close(); assert p.wait()==0; os.replace(f'{name}.part.mp4',f'{name}.mp4'); print(name,n,flush=True)
