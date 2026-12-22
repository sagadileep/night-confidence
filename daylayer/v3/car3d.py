"""a plain, brand-less 3D car, and the function that draws it into any camera"""
import numpy as np,cv2,ctypes
lib=ctypes.CDLL('./raster.so')
sm=lambda x,xs,ys:np.interp(x,xs,ys)
def grid(P,C,close=False):
    n,m,_=P.shape;i=np.arange(n*m).reshape(n,m);a,b,c,d=i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]
    F=np.concatenate([np.stack([a,b,c],-1).reshape(-1,3),np.stack([a,c,d],-1).reshape(-1,3)]);return P.reshape(-1,3),F,C.reshape(-1,4)
def smooth(a,k=5):
    q=np.pad(a,k,'edge');w=np.hanning(2*k+3)[1:-1];return np.convolve(q,w/w.sum(),'valid')
def car(color,L=4.25,Wd=1.78,Hh=1.47,lamps=0.):
    """x right, y down, z forward; origin on the ground under the middle"""
    col=np.array(color,float);parts=[];N=90;z=np.linspace(-L/2,L/2,N);u=(z+L/2)/L
    belt=smooth(sm(u,[0,.02,.06,.2,.62,.72,.9,.97,1],[.74,.86,.92,.94,.9,.88,.77,.7,.58]))
    hw=smooth(sm(u,[0,.03,.1,.3,.7,.9,.97,1],[.76,.83,.87,.89,.89,.85,.77,.68]))*Wd/1.78;sill=smooth(sm(u,[0,.05,.12,.88,.95,1],[.3,.26,.24,.24,.25,.28]))
    a=np.linspace(0,1,15);half=[]
    for k in a:  # sill to belt then over to the middle
        if k<.6: q=k/.6;half.append((hw*(.93+.07*np.sin(np.pi*min(1,q*1.15))-.05*max(0,q-.6)/.4),sill+(belt-sill)*q))
        else: q=(k-.6)/.4;half.append((hw*.95*(1-q),belt+.035*np.sin(q*np.pi/2)))
    pts=half+[(-x,y) for x,y in half[::-1]]
    P=np.stack([np.stack([x,-y,z],-1) for x,y in pts],1);C=np.zeros(P.shape[:2]+(4,));C[...,:3]=col;C[...,3]=.8
    low=(-P[...,1]<.36);C[low]=[28,28,30,.15]
    uu=np.repeat(u[:,None],P.shape[1],1);yy=-P[...,1];xx=np.abs(P[...,0])
    C[(uu<.05)&(yy>.6)&(yy<.86)&(xx>.42)]=[40+60*lamps,25+10*lamps,205+50*lamps,.6]
    C[(uu>.93)&(yy>.5)&(yy<.75)&(xx>.4)]=[245,245,240,.9]
    for e in(0,-1):  # close both ends
        Q=np.stack([P[e]*np.array([k,1,1])+np.array([0,0,(-1 if e==0 else 1)*.05*(1-k)]) for k in(1,.6,0)],0);q=np.zeros(Q.shape[:2]+(4,));q[...,:3]=col;q[...,3]=.6
        y=-Q[...,1];q[y<.42]=[30,30,32,.2]
        if e==0:
            q[(y>.6)&(np.abs(Q[...,0])>.42)]=[40+60*lamps,25+10*lamps,205+50*lamps,.6]
        parts.append(grid(Q,q))
    parts.append(grid(P,C))
    # cabin
    M=60;zc=np.linspace(-L*.47,L*.24,M);v=np.linspace(0,1,M);rf=smooth(sm(v,[0,.06,.17,.3,.55,.72,.9,1],[.0,.22,.46,.54,.56,.5,.2,.0]),4);b2=np.interp(zc,z,belt)
    rows_=[];cc=[];cw=np.interp(zc,z,hw)*.93;H0=(Hh-.92)/.56
    prof=[(1.,0),(.985,.2),(.95,.5),(.9,.78),(.84,.9),(.7,.975),(.45,1.),(0.,1.02)]
    full=prof+[(-x,y) for x,y in prof[-2::-1]]
    for x,y in full:
        rows_.append(np.stack([cw*x*(1-.06*0),-(b2-.01+rf*H0*y),zc],-1));c=np.zeros((M,4));glass=[34,30,26,1.]
        top=y>.86;c[:]=[*col,.8] if top else glass
        if top: c[(v<.19)|(v>.70)]=glass
        if not top:
            pil=(np.abs(v-.47)<.022)|(np.abs(v-.2)<.025);c[pil]=[*(col*.35),.5]
        c[(v<.02)|(v>.98)]=[*col,.8];cc.append(c)
    parts.append(grid(np.stack(rows_,1),np.stack(cc,1)))
    for zz in(-L*.31,L*.32):  # wheels
        for s in(-1,1):
            th=np.linspace(0,2*np.pi,29);R=.325;rr=np.array([R,R,R*.96,R*.64,R*.6,0.01]);xx_=np.array([.62,.875,.9,.903,.88,.875])*Wd/1.78
            P=np.stack([np.stack([np.full(29,s*x_),-(R+r*np.cos(th)),zz+r*np.sin(th)],-1) for x_,r in zip(xx_,rr)],1);C=np.zeros((29,6,4));C[:,:3]=[26,25,24,.1];C[:,3:]=[150,148,145,.6]
            C[(np.arange(29)//2)%3==0,4]=[60,60,60,.3];parts.append(grid(P,C))
    V=[];F=[];C=[];n=0
    for v_,f,c in parts:V.append(v_);F.append(f+n);C.append(c);n+=len(v_)
    V=np.concatenate(V);F=np.concatenate(F);C=np.concatenate(C)
    fn=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]);nr=np.zeros_like(V)
    for k in range(3):np.add.at(nr,F[:,k],fn)
    return V.astype(np.float32),F.astype(np.int32),C.astype(np.float32),(nr/(np.linalg.norm(nr,axis=1,keepdims=True)+1e-9)).astype(np.float32)
def draw(items,inv,K,W,H,ss=2,up_world=None):
    """items: (mesh, 4x4 placement in world). returns bgr, alpha, depth, ground shadow mask"""
    w,h=W*ss,H*ss;rgb=np.zeros((h,w,3),np.float32);z=np.full((h,w),1e9,np.float32);k=np.array([K[0,0]*ss,(K[0,2]+.5)*ss-.5,(K[1,2]+.5)*ss-.5],np.float32);sh=np.zeros((H,W),np.float32)
    p=lambda a,t=ctypes.c_float:a.ctypes.data_as(ctypes.POINTER(t))
    for (V,F,C,N),M in items:
        A=inv@M;v=(V@A[:3,:3].T+A[:3,3]).astype(np.float32);n=(N@A[:3,:3].T).astype(np.float32)
        if v[:,2].max()<.5:continue
        up=(-A[:3,1]).astype(np.float32);v=np.ascontiguousarray(v);n=np.ascontiguousarray(n)
        lib.draw(len(F),p(F,ctypes.c_int),p(v),p(n),p(C),p(k),p(up),w,h,p(rgb),p(z))
        g=np.array([[sx*(V[:,0].max()+.12),0,sz*(V[:,2].max()+.12)] for sx,sz in((-1,-1),(1,-1),(1,1),(-1,1))])@A[:3,:3].T+A[:3,3]
        if g[:,2].min()>.4:
            q=np.stack([K[0,0]*g[:,0]/g[:,2]+K[0,2],K[1,1]*g[:,1]/g[:,2]+K[1,2]],-1);cv2.fillPoly(sh,[np.int32(q*8)],1.,cv2.LINE_AA,3)
    a=(z<1e8).astype(np.float32);r=lambda x:cv2.resize(x,(W,H),interpolation=cv2.INTER_AREA);al=r(a);return r(rgb)/np.maximum(al,1e-3)[...,None],al,cv2.resize(z,(W,H),interpolation=0),sh
if __name__=='__main__':
    K=np.array([[983,0,640],[0,983,384],[0,0,1.]]);o=[]
    for yaw,c in((15,(60,50,170)),(160,(215,215,215)),(80,(120,70,35)),(0,(60,58,55))):
        t=np.radians(yaw);p=np.radians(16);Ry=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]]);Rx=np.array([[1,0,0],[0,np.cos(p),-np.sin(p)],[0,np.sin(p),np.cos(p)]])
        M=np.eye(4);M[:3,:3]=Rx@Ry;M[:3,3]=[0,.7,7];im,a,z,s=draw([(car(c),M)],np.eye(4),K,1280,768);bg=np.full((768,1280,3),(160,150,150),np.float32);bg*=(1-.6*cv2.GaussianBlur(s,(0,0),10))[...,None];o.append((bg*(1-a[...,None])+im*a[...,None]).astype(np.uint8))
    cv2.imwrite('look/car.jpg',cv2.resize(np.vstack([np.hstack(o[:2]),np.hstack(o[2:])]),None,fx=.5,fy=.5,interpolation=3))
