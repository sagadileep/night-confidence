"""eye view: street (day photos) + tonight's cars and people (real pictures while the camera sees them, sketch/ghost when it no longer does)"""
import sys,json,subprocess,os,ctypes
from dv_pano import *
from dv_hazard import timeline,persons,to2,ego,FW_,RT
import car3d
A_,B_=int(os.environ.get('A0',160)),int(os.environ.get('B0',216))
n_=lambda a:min(30,max(1,round((ts[a+1]-ts[a])*30)))
SEQ=[(a,k/n_(a)) for a in range(A_,B_) for k in range(n_(a))];TIMES=[ts[a]*(1-s)+ts[a+1]*s for a,s in SEQ];LINE=timeline(TIMES);OBS=persons()
TH2=(np.arange(PW)+.5)/D_-HALFA;Y2=(np.arange(PH)+.5)/D_-UP;TT,YY2=np.meshgrid(TH2,Y2);cs=np.maximum(np.cos(TT),.05)
LX=((K[0,0]*np.tan(np.clip(TT,-1.2,1.2))+K[0,2]+.5)*S2-.5).astype(np.float32);LY=((K[1,1]*YY2/cs+K[1,2]+.5)*S2-.5).astype(np.float32)
ed=np.minimum(np.minimum(LX/S2-3,W-4-LX/S2)/46,(H-2-LY/S2)/30);LIVE=np.clip(np.where(np.abs(TT)<1.1,ed,0),0,1).astype(np.float32);LIVE=LIVE*LIVE*(3-2*LIVE)
hard=((LX>2)&(LX<W*S2-3)&(LY<H*S2-3)&(np.abs(TT)<1.1)).astype(np.float32)
@lru_cache(4)
def ghost_tex(i,box):
    x,y,w,h=box;x0,x1,y0,y1=max(0,(x-6)*S2),min(W*S2,(x+w+6)*S2),max(0,(y-6)*S2),min(H*S2,(y+h+6)*S2);return night(i)[2][y0:y1,x0:x1].astype(np.float32),pmask(i)[y0:y1,x0:x1]/255.
def sketch_old(T,t,ss=2):
    inv=np.linalg.inv(T);w,h=PW*ss,PH*ss;rgb=np.zeros((h,w,3),np.float32);z=np.full((h,w),1e9,np.float32);sh=np.zeros((PH,PW),np.float32);p=lambda a,c=ctypes.c_float:a.ctypes.data_as(ctypes.POINTER(c));any_=False;ids=np.zeros((h,w),np.uint8);wt=[0.]
    for c,(V,F,C,N),M in CARS:
        if t<c['first']:continue
        A=inv@M;d=A[:3,3];r=np.hypot(d[0],d[2]);tc=np.arctan2(d[0],d[2])
        if r>16 or abs(tc)>np.radians(128):continue
        v=V@A[:3,:3].T+A[:3,3];rr=np.hypot(v[:,0],v[:,2]);a=np.arctan2(v[:,0],v[:,2])-tc;a=(a+np.pi)%(2*np.pi)-np.pi
        if rr.min()<.55 or np.abs(a).max()>2.2:continue
        out_=np.abs(a+tc).max();we=float(np.clip((out_-.47)/.16,0,1));we=we*we*(3-2*we)   # whole car: photo while fully in the camera's picture, sketch when it is leaving
        if we<=0:continue
        ca,sa=np.cos(tc),np.sin(tc);Rm=np.array([[ca,0,-sa],[0,1,0],[sa,0,ca]]);n=(N@A[:3,:3].T@Rm.T).astype(np.float32);up=(Rm@(-A[:3,1])).astype(np.float32)
        vv=np.ascontiguousarray(np.stack([a*rr,v[:,1],rr],1).astype(np.float32));k=np.array([D_*ss,(tc+HALFA)*D_*ss-.5,UP*D_*ss-.5],np.float32);n=np.ascontiguousarray(n)
        zb=z.copy();car3d.lib.draw(len(F),p(F,ctypes.c_int),p(vv),p(n),p(C),p(k),p(up),w,h,p(rgb),p(z));any_=True;wt.append(we);ids[z<zb]=len(wt)-1
        g=np.array([[sx*.98,0,sz*2.2] for sx,sz in((-1,-1),(-1,0),(-1,1),(1,1),(1,0),(1,-1))])@A[:3,:3].T+A[:3,3];gr=np.maximum(np.hypot(g[:,0],g[:,2]),.8);ga=np.arctan2(g[:,0],g[:,2])
        if np.ptp(ga)<2.5:cv2.fillPoly(sh,[np.int32(np.stack([(ga+HALFA)*D_,(g[:,1]/gr+UP)*D_],1)*8)],float(we),cv2.LINE_AA,3)
    if not any_:return None
    a=(z<1e8).astype(np.float32);R_=lambda x:cv2.resize(x,(PW,PH),interpolation=cv2.INTER_AREA);al=R_(a);W_=np.array(wt,np.float32)[ids];wa=R_(W_*a);keep=cv2.GaussianBlur(cv2.dilate(cv2.resize(wa,(PW//2,PH//2)),np.ones((31,31))),(0,0),5);return R_(rgb*a[...,None])/np.maximum(al,1e-3)[...,None],wa,cv2.GaussianBlur(sh,(0,0),6),cv2.resize(keep,(PW,PH))
def cached_plate(n,T):
    f=f'plates/{n:04d}.jpg'
    if os.path.exists(f):
        x=cv2.imread(f)
        if x is not None:return x.astype(np.float32)
    D,_=plate(T);os.makedirs('plates',exist_ok=True);cv2.imwrite(f'plates/t{n:04d}.jpg',np.clip(D,0,255).astype(np.uint8),[1,96]);os.replace(f'plates/t{n:04d}.jpg',f);return D
def eye(n):
    from dv_car2 import night3,texcars
    a,s=SEQ[n];t=TIMES[n];T=Tego(a,s);inv=np.linalg.inv(T);D=cached_plate(n,T);w=s*s*(3-2*s);info=[]
    L=np.zeros_like(D);C=np.zeros((PH,PW),np.float32);Nn=np.zeros((H*S2,W*S2,3),np.float32)
    for i,q in((a,1-w),(a+1,w)):
        if q<.01:continue
        im,z,lift,car,_=night3(i);m=flow(z,inv@pose(i));Nn+=q*rm(im,m)       # first in tonight's own picture, then around the eye
        c=rm(car,m,0)/255.*q;c=cv2.remap(c,LX,LY,1)*hard;l=cv2.remap(rm(lift,m),LX,LY,1).astype(np.float32);L+=l*c[...,None];C+=c
    r=texcars(T,t,a);al=k_(C)[...,0]*LIVE
    if r is not None:al=al*(1-np.clip(r[3],0,1))
    sh=np.roll(cv2.GaussianBlur(al,(0,0),6),9,0);sh[:9]=0;out=D*(1-.4*(sh*(1-al)))[...,None]
    if r is not None:
        im,sa,ss,_=r;out=out*(1-.45*ss)[...,None];sa=(sa*.97)[...,None];out=out*(1-sa)+im*sa
    out=out*(1-al[...,None])+L/np.maximum(C,.05)[...,None]*al[...,None]
    LP=np.zeros((H*S2,W*S2,3),np.float32);P=np.zeros((H*S2,W*S2),np.float32);wp=np.clip((s-.35)/.3,0,1)
    for i,qp in((a,1-wp),(a+1,wp)):
        if qp<.01:continue
        lift=night(i)[2];m=move(i,i==a,s if i==a else 1-s) if 0<s<1 else (up(U,1)*S2+.5,up(V,1)*S2+.5);p=rm(pmask(i),m,0)/255.*qp;LP+=rm(lift,m)*p[...,None];P+=p
    pp=cv2.remap(P,LX,LY,1)*hard;ob=cv2.remap(LP/np.maximum(P,.05)[...,None],LX,LY,1);ap=k_(pp);out=out*(1-ap)+ob*ap
    cn,_=cv2.findContours((ap[...,0]>.5).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cn=[c for c in cn if cv2.contourArea(c)>110]
    used=set()
    for k,x,wn,lost,rad,Ln,Nn_ in LINE[n]:
        thp=np.arctan2(Nn_,Ln);e=dict(id=k,T=None if wn is None else round(wn,2),lost=round(lost,2),th=round(float(thp),4),d=round(float(np.hypot(Ln,Nn_)),1))
        best=None
        for q,c in enumerate(cn):
            b=cv2.boundingRect(c);tq=(b[0]+b[2]/2)/D_-HALFA;dd=abs(tq-thp)
            if q not in used and dd<(.12 if Ln>9 else .4) and b[3]>b[2]*.55 and (best is None or cv2.contourArea(c)>cv2.contourArea(cn[best])):best=q
        lu=t-max([o['t'] for o in OBS[k] if o['t']<=t and not o['cut']],default=t);gh=np.clip((lu-.40)/.42,0,1);gh=gh*gh*(3-2*gh)
        if best is not None and lost<1.2:
            used.add(best);sm=cn[best][:,0,:].astype(np.float32);kk=max(3,len(sm)//60)|1;q_=np.pad(sm,((kk,kk),(0,0)),'wrap');sm=np.stack([np.convolve(q_[:,j],np.ones(kk)/kk,'same')[kk:-kk] for j in(0,1)],1)[::max(1,len(sm)//44)]
            e['pts']=[[round(float(u/D_-HALFA),4),round(float(v/D_-UP),4)] for u,v in sm]
        if gh>0 and abs(thp)<HALFA+.2:
            o=[o for o in OBS[k] if o['t']<=t and not o['cut']][-1];tx,ta=ghost_tex(o['i'],tuple(int(v) for v in o['box']));dist=max(1.6,np.hypot(Ln,Nn_));hh=1.85*D_/dist;sc=hh/tx.shape[0];ww=max(4,int(tx.shape[1]*sc));hh=int(hh)
            cx=(thp+HALFA)*D_;by=(HC/dist+UP)*D_;M=np.float32([[ww/tx.shape[1],0,cx-ww/2],[0,hh/tx.shape[0],by-hh]]);gi=cv2.warpAffine(tx,M,(PW,PH),flags=1);ga=cv2.warpAffine(ta.astype(np.float32),M,(PW,PH))
            ga=(k_(ga)*.55*gh);tint=gi*.55+np.array([255,235,215],np.float32)*.38;out=out*(1-ga)+tint*ga
            e['ghost']=round(float(gh),2);bi=(cv2.warpAffine(ta.astype(np.float32),M,(PW+400,PH))>.5).astype(np.uint8);c2,_=cv2.findContours(bi,0,1)
            if c2 and (gh>.5 or 'pts' not in e):c2=max(c2,key=cv2.contourArea)[:,0,:];e['pts']=[[round(float(u/D_-HALFA),4),round(float(v/D_-UP),4)] for u,v in c2[::max(1,len(c2)//44)]]
        info.append(e)
    v_=ego(t)[2]
    return np.clip(out,0,255).astype(np.uint8),np.clip(cv2.resize(Nn,(W,H),interpolation=3),0,255).astype(np.uint8),dict(t=round(t-TIMES[0],3),v=round(v_*3.6,1),p=info)
def main():
    if sys.argv[1]=='n':print(len(SEQ),TIMES[-1]-TIMES[0]);sys.exit()
    if sys.argv[1]=='look':
        r=[]
        for w in((172,.5),(176,.5),(178,.5),(181,.5),(189,.5),(193,.5),(195,.8),(197,.5),(199,.0),(206,.5)):
            n=next(i for i,q in enumerate(SEQ) if q[0]==w[0] and q[1]>=w[1]-1e-6);im,ni,j=eye(n)
            for e in j['p']:
                if 'pts' in e:cv2.polylines(im,[np.int32([[(x+HALFA)*D_,(y+UP)*D_] for x,y in e['pts']])],True,(0,120,255),3,cv2.LINE_AA)
            print(w,j['v'],[{k:v for k,v in e.items() if k!='pts'} for e in j['p']]);r.append(im)
        cv2.imwrite('look/eye.jpg',cv2.resize(np.vstack(r),None,fx=.6,fy=.6,interpolation=3));sys.exit()
    lo,hi,name=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3];os.makedirs('eye',exist_ok=True);J=[]
    p=subprocess.Popen(f'ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s {PW}x{PH+H} -r 30 -i - -c:v libx264 -preset veryfast -crf 14 -threads 1 -pix_fmt yuv420p eye/{name}.tmp.mp4'.split(),stdin=subprocess.PIPE)
    for n in range(lo,hi):
        im,ni,j=eye(n);f=np.zeros((PH+H,PW,3),np.uint8);f[:PH]=im;f[PH:,:W]=ni;p.stdin.write(f.tobytes());J.append(j)
        if n%10==0:print(n,flush=True)
    p.stdin.close();p.wait();json.dump(J,open(f'eye/{name}.json','w'));os.replace(f'eye/{name}.tmp.mp4',f'eye/{name}.mp4')

if __name__=='__main__':
    import dv_eye;dv_eye.main()
