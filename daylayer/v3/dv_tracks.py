"""where does each of tonight's cars stand? one entry per real car, in street coordinates"""
import pickle,numpy as np,cv2
from dv_render import rows,pose,K,H,W
I=pickle.load(open('prep/inst.pkl','rb'));tr=[];ts=lambda i:int(rows[i]['timestamp'])/1e6
hs=[]
for i in I:
    z=np.load(f'prep/n{i}.npz')['z'];v,u=np.mgrid[320:365,250:400];hs.append(np.median((v-K[1,2])/K[1,1]*z[320:365,250:400]))
h=float(np.median(hs));print('camera height %.2f m'%h)
for i,(o,st) in I.items():
    T=pose(i);st=st.astype(np.float32);im=np.load(f'prep/n{i}.npz')['im'].astype(np.float32);wb=im*(im.mean()/im.reshape(-1,3).mean(0))**.75
    for c,cf,b,m in o:
        if c not in(2,5,7) or cf<.3:continue
        m=np.unpackbits(m)[:H*W].reshape(H,W)>0;m=cv2.erode(m.astype(np.uint8),np.ones((3,3)))>0
        if m.sum()>.35*H*W:continue
        ok=m&(st>2)&(st<38);
        if ok.sum()<60:continue
        v,u=np.nonzero(ok);z=st[ok];x=(u-K[0,2])/K[0,0]*z;y=(v-K[1,2])/K[1,1]*z
        q=np.abs(z-np.median(z))<4;x,y,z=x[q],y[q],z[q]
        if len(z)<50 or np.percentile(y,95)<h*.35:continue
        zn=np.percentile(z,8);right=np.median(x)>0;xi=np.percentile(x,8) if right else np.percentile(x,92)
        cut=b[0]<4 or b[2]>W-4
        xc=xi+(.89 if right else -.89);p=(T@np.array([xc,h,zn+2.1,1]))[:3]
        fwd=T[:3,2]*1.;px=wb[m];lum=px.mean(1);px=px[(lum>np.percentile(lum,35))&(lum<np.percentile(lum,85))]
        ob=dict(i=i,t=ts(i),p=p,f=fwd,right=bool(right),w=1/max(zn,3)**1.5*(.15 if cut else 1),z=zn,x=xc,cut=cut,cf=cf,c=c,col=np.median(px,0),hgt=(b[3]-b[1])*zn/K[1,1],wd=(b[2]-b[0])*zn/K[0,0])
        best=None
        for t in tr:
            l=t[-1]
            if ob['t']-l['t']>4 or l['i']==i:continue
            d=p-np.average([a['p'] for a in t[-4:]],0,weights=[a['w'] for a in t[-4:]]);al=d@fwd;la=np.linalg.norm(d-al*fwd)
            if abs(al)<2.6 and la<1.5 and (best is None or abs(al)+la<best[0]):best=(abs(al)+la,t)
        (best[1].append(ob) if best else tr.append([ob]))
out=[]
for t in tr:
    if len(t)<3:continue
    w=np.array([a['w'] for a in t]);P=np.array([a['p'] for a in t]);f=t[len(t)//2]['f'];al=(P-P[0])@f;tt=np.array([a['t'] for a in t]);tt-=tt[0]
    sp=np.polyfit(tt,al,1,w=np.sqrt(w))[0] if tt[-1]>.5 else 0
    ps=np.average(P,0,weights=w*(np.linalg.norm(P-np.median(P,0),axis=1)<2)+1e-9)
    c=np.array([a['col'] for a in t]);col=np.average(c,0,weights=w)
    out.append(dict(p=ps,f=f,n=len(t),first=t[1]['t'],i0=t[0]['i'],i1=t[-1]['i'],sp=sp,right=t[-1]['right'],w=w.sum(),col=col,zmin=min(a['z'] for a in t),h=np.average([a['hgt'] for a in t],weights=w),cls=max(set(a['c'] for a in t),key=[a['c'] for a in t].count)))
out.sort(key=lambda o:-o['w']);keep=[]
for o in out:
    d=[np.linalg.norm((o['p']-k['p'])) for k in keep if abs((o['p']-k['p'])@o['f'])<4.35 and np.linalg.norm((o['p']-k['p'])-((o['p']-k['p'])@o['f'])*o['f'])<1.6]
    if not d: keep.append(o)
keep.sort(key=lambda o:o['i0'])
for o in keep:print(o['i0'],o['i1'],'n',o['n'],'R' if o['right'] else 'L','speed %.1f'%o['sp'],'near %.1f'%o['zmin'],'h %.1f'%o['h'],o['cls'],o['col'].round())
pickle.dump(dict(cars=keep,h=h),open('prep/cars.pkl','wb'));print(len(tr),len(out),len(keep))
