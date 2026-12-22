import sys,pickle,json,os;sys.argv=['x'];from street2 import *;from people import lift;from prep import Kc;import copy
from PIL import Image,ImageDraw,ImageFont
CR={'front':'front_camera','fl':'front_left_camera','fr':'front_right_camera','r':'right_camera'}
OBS,OUT,DEAD=pickle.load(open('mem.pkl','rb'))
@lru_cache(4)
def det(c):return pickle.load(open(f'n_{c}.pkl','rb')) if os.path.exists(f'n_{c}.pkl') else [[]]*80
@lru_cache(24)
def raw(c,f):
    """tonight's picture; faces and number plates blurred first"""
    im=cv2.imread(f'D/063/camera/{c}/{f:02d}.jpg');im=cv2.bilateralFilter(im,5,16,3)
    for q in det(c)[f] if f<len(det(c)) else []:
        x0,y0,x1,y1=[int(v) for v in q['b']];h=y1-y0
        if q['c']==0:a,b,l,r=y0,y0+int(h*.22),x0,x1
        elif q['c'] in(2,5,7) and h>45:a,b,l,r=y0+int(h*.45),y0+int(h*.95),x0+int((x1-x0)*.02),x1
        else:continue
        s=im[max(0,a):b,max(0,l):r]
        if min(s.shape[:2])>2:
            if q['c']==0:k=max(2.,(r-l)*.12);im[max(0,a):b,max(0,l):r]=cv2.GaussianBlur(s,(0,0),k)
            else:     # small bright patch that looks like a plate
                g=s.astype(np.float32).mean(2);m=cv2.morphologyEx((g>max(70,np.percentile(g,90))).astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,5),np.uint8));n,_,st_,_=cv2.connectedComponentsWithStats(m)
                for t in st_[1:]:
                    if 1.2<t[2]/max(1,t[3])<6 and t[2]<.45*(r-l) and t[2]>6:
                        yy,xx=max(0,t[1]-3),max(0,t[0]-3);p=s[yy:t[1]+t[3]+3,xx:t[0]+t[2]+3];s[yy:t[1]+t[3]+3,xx:t[0]+t[2]+3]=cv2.GaussianBlur(p,(0,0),max(2,t[2]*.2))
    return im
@lru_cache(24)
def lit(c,f):return lift(raw(c,f))
AZ=(np.arange(PW,dtype=np.float32)-PX)/F;EL=((np.arange(PH,dtype=np.float32)-PY)/F)[:,None];DIR=np.stack([np.broadcast_to(np.sin(AZ),(PH,PW)),np.broadcast_to(EL,(PH,PW)),np.broadcast_to(np.cos(AZ),(PH,PW))],-1).astype(np.float32)
def project(E,X):
    q=(np.asarray(X)-E[:3,3])@E[:3,:3];d=np.hypot(q[...,0],q[...,2]);return np.stack([np.arctan2(q[...,0],q[...,2])*F+PX,q[...,1]/np.maximum(d,.3)*F+PY],-1)
def night(E,z,f,cams=('front_left_camera','front_right_camera','front_camera'),src_=raw,own=None):
    """tonight's cameras in the same wide view; the shape of the street comes from the daytime measurement"""
    X=(DIR*z[...,None])@E[:3,:3].T.astype(np.float32)+E[:3,3].astype(np.float32);out=np.zeros((PH,PW,3),np.float32);t=np.zeros((PH,PW,1),np.float32)
    for c in cams:
        C=cam('063',c,f);K=Kc('063',c);q=(X-C[:3,3].astype(np.float32))@C[:3,:3].astype(np.float32);zz=np.maximum(q[...,2],.2);u=K[0]*q[...,0]/zz+K[2];v=K[1]*q[...,1]/zz+K[3];w=np.clip(np.minimum(np.minimum(u,1919-u),np.minimum(v,1079-v))/70,0,1)*(q[...,2]>.3);w=np.where(w>0,w*w*(3-2*w),0)[...,None].astype(np.float32)
        im=cv2.remap(src_(c,f),u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR).astype(np.float32);out=out*(1-w)+im*w;t=np.maximum(t,w)
    return out,t
def sprite(E,c,f,q,d,shift=np.zeros(3)):
    """one cut-out of tonight, standing at its measured distance -> (x0,y0,rgb,alpha) in the view"""
    C=cam('063',c,f);K=Kc('063',c);x0,y0=q['x'];h,w=q['m'].shape;cs=np.array([[x0,y0],[x0+w,y0],[x0+w,y0+h],[x0,y0+h]],float);P=np.c_[(cs[:,0]-K[2])/K[0]*d,(cs[:,1]-K[3])/K[1]*d,np.full(4,d)]@C[:3,:3].T+C[:3,3]+shift;p=project(E,P)
    if np.ptp(p[:,0])>1500:return None
    a0,b0=np.floor(p.min(0)-3).astype(int);a1,b1=np.ceil(p.max(0)+3).astype(int);a0,b0,a1,b1=max(0,a0),max(0,b0),min(PW,a1),min(PH,b1)
    if a1-a0<2 or b1-b0<2:return None
    D=DIR[b0:b1,a0:a1]@(E[:3,:3].T@C[:3,:3]).astype(np.float32);o=(E[:3,3]-C[:3,3]-shift)@C[:3,:3];s=(d-o[2])/np.where(D[...,2]>.02,D[...,2],1e9);u=(K[0]*(o[0]+s*D[...,0])/d+K[2]).astype(np.float32);v=(K[1]*(o[1]+s*D[...,1])/d+K[3]).astype(np.float32)
    m=cv2.copyMakeBorder(q['m'].astype(np.float32),8,8,8,8,cv2.BORDER_CONSTANT);m=cv2.GaussianBlur(m,(0,0),1.3);return a0,b0,cv2.remap(lit(c,f),u,v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32),cv2.remap(m,u-x0+8,v-y0+8,cv2.INTER_LINEAR)[...,None]
def gdist(q,c):K=Kc('063',c);return float(np.clip(1.78*K[1]/max(3.,q['b'][3]-K[3]),2,120))
LAST={}
def items(f):
    """what the front camera shows at picture f: (track id or None, detection, distance, position)"""
    o=[];ids={(a,b):i for i,t in enumerate(OBS) for a,b in t};D=det('front_camera')[f]
    for k,q in enumerate(D):
        i=ids.get((f,k))
        if i is None and q['cf']<(.3 if q['c'] else .35):continue
        d=q['p'][3] if q['p'] is not None else gdist(q,'front_camera')
        o.append((i,q,d,None if q['p'] is None else q['p'][:3]))
    for i,t in enumerate(OBS):   # a tracked person the detector missed in this one picture: reuse his outline where he must be
        fs=[a for a,_ in t]
        if fs[0]<f<fs[-1] and f not in fs:
            a=max(x for x in fs if x<f);b=min(x for x in fs if x>f);qa=det('front_camera')[a][dict(t)[a]];qb=det('front_camera')[b][dict(t)[b]];s=(f-a)/(b-a);p=qa['p'][:3]*(1-s)+qb['p'][:3]*s;r=qa if s<.5 else qb;C=cam('063','front_camera',f);K=Kc('063','front_camera');z=(p-C[:3,3])@C[:3,:3];g=r['p'][3]/z[2]
            C2=cam('063','front_camera',a if s<.5 else b);z2=(r['p'][:3]-C2[:3,3])@C2[:3,:3];u0,v0=K[0]*z2[0]/z2[2]+K[2],K[1]*z2[1]/z2[2]+K[3];u1,v1=K[0]*z[0]/z[2]+K[2],K[1]*z[1]/z[2]+K[3];h,w=r['m'].shape;nw,nh=max(2,int(w*g)),max(2,int(h*g));x=int(u1+(r['x'][0]-u0)*g);y=int(v1+(r['x'][1]-v0)*g)
            if x<0 or y<0 or x+nw>1920 or y+nh>1080:continue
            o.append((i,dict(c=0,cf=.3,b=[x,y,x+nw,y+nh],x=(x,y),m=cv2.resize(r['m'].astype(np.uint8),(nw,nh))>0,p=np.r_[p,z[2],0]),float(z[2]),p))
    return sorted(o,key=lambda a:-a[2])
def comfort(im,lum,near):
    lin=(im/255.)**2.2;L=lin@np.array([.0722,.7152,.2126],np.float32);k=(1.55/(L+.55))[...,None]*np.array([.86,.95,1.],np.float32);return np.clip(lin*k*(lum*(1+near))[...,None],0,1)**(1/2.2)*255
def colour(T,Y=5.,R_=3.):
    if T is None or T>Y:return None
    if T<=R_:return (43,58,255)
    q=(Y-T)/(Y-R_)*.75;return (int(31+12*q),int(210-152*q),255)
def people_at(E,t,blend):
    """cut-outs for this moment; between two pictures they are cross-faded at the right place"""
    f=int(np.clip(np.searchsorted(T,t+1e-6)-1,0,78));a=float(np.clip((t-T[f])/(T[f+1]-T[f]),0,1));A_,B_=items(f),items(f+1);pa={i:p for i,_,_,p in A_ if i is not None};pb={i:p for i,_,_,p in B_ if i is not None};out=[]
    if not blend:a=round(a)
    for S,w,fr,oth in((A_,1-a,f,pb),(B_,a,f+1,pa)):
        for i,q,d,p in S:
            if w<=0 and not(i is not None and i not in oth):continue
            sh=np.zeros(3);ww=w
            if i is not None and p is not None and i in oth and oth[i] is not None:
                s=a if fr==f else 1-a;sh=(oth[i]-p)*s;sh[2]*=.3
            r=sprite(E,'front_camera',fr,q,d,sh)
            if r:out.append((d,i,q,ww,r,(fr,d,sh)))
    return sorted(out,key=lambda a:-a[0])
def track_at(t):
    x=(t-T[F0])*30;n=int(np.clip(np.floor(x),0,len(OUT)-1));m=min(n+1,len(OUT)-1);s=np.clip(x-n,0,1);b={e['id']:e for e in OUT[m]};o=[]
    for e in OUT[n]:
        e=dict(e);g=b.get(e['id'])
        if g is not None:e['p']=[u*(1-s)+v*s for u,v in zip(e['p'],g['p'])];e['lost']=e['lost']*(1-s)+g['lost']*s if g['lost']>=e['lost'] else e['lost']
        o.append(e)
    return o
def contour(i,E,t):
    """outline of a remembered person: the last complete outline, standing where the memory puts him"""
    if i not in LAST:
        for f,k in OBS[i][::-1]:
            q=det('front_camera')[f][k]
            if q['b'][2]<1912 and q['b'][3]-q['b'][1]>1.6*(q['b'][2]-q['b'][0])*.8:break
        c=max(cv2.findContours(cv2.GaussianBlur(q['m'].astype(np.uint8)*255,(5,5),0)//128,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=len)[:,0].astype(float);K=Kc('063','front_camera');d=q['p'][3];h,w=q['m'].shape;C=cam('063','front_camera',f);bot=((np.array([0,(q['x'][1]+c[:,1].max()-K[3])/K[1]*d,d])@C[:3,:3].T)+C[:3,3])[2];LAST[i]=((c[:,0]-c[:,0].mean())/K[0]*d,(c[:,1].max()-c[:,1])/K[1]*d,bot)
    return LAST[i]
def ghost(e,E,t):
    x,y,bot=contour(e['id'],E,t);p=np.array(e['p']);v=p-E[:2,3];v/=np.linalg.norm(v);r=np.array([v[1],-v[0]]);X=np.c_[p[0]+r[0]*x,p[1]+r[1]*x,bot+y];return project(E,X),bot
