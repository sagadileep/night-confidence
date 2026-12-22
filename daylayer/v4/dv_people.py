"""temporary memory: one entry per person, with position and speed on the street"""
import pickle,numpy as np,cv2
from dv_view3 import pmask,INST,HC,rows,pose,K,H,W,ts
tr=[]
for i in range(146,236):
    m=cv2.resize(pmask(i),(W,H));z=np.load(f'prep/n{i}.npz')['z'];st=INST[i][1].astype(np.float32);n,l,s,_=cv2.connectedComponentsWithStats((m>110).astype(np.uint8));T=pose(i)
    for q in range(1,n):
        x,y,w,h,a=s[q]
        if a<50 or h<12:continue
        k=l==q;zs=st[k&(st>2)&(st<45)];zm=float(np.median(z[k]));zst=float(np.median(zs)) if len(zs)>25 else np.nan;yb=y+h;zg=HC*K[1,1]/max(yb-K[1,2],4)
        hs=1.78*K[1,1]/h;c=np.sqrt(zst*hs) if zst==zst and .5<zst/hs<2 else (zst if zst==zst else np.median([zm,zg]));u=x+w/2;p=(T@np.array([(u-K[0,2])/K[0,0]*c,HC,c,1]))[:3]
        per=max([cf for cl,cf,b,_ in INST[i][0] if cl in(0,1) and b[0]<u<b[2] and b[1]<y+h/2<b[3]],default=0)
        o=dict(i=i,t=ts[i],p=p,z=c,zz=(round(zm,1),round(zst,1),round(zg,1)),u=u,box=(x,y,w,h),per=per,cut=x<3 or x+w>W-3);best=None
        for t in tr:
            e=t[-1];dt=o['t']-e['t']
            if e['i']==i or dt>1.9:continue
            d=np.linalg.norm((p-e['p'])[[0,1,2]]);du=abs(u-e['u'])
            if du<(35 if e['z']>12 else 110) and .5<c/e['z']<2 and dt<1.9 and (best is None or du<best[0]):best=(du,t)
        (best[1] if best else tr.append([]) or tr[-1]).append(o)
tr=[t for t in tr if len(t)>=3]
for t in tr:
    P=np.array([o['p'] for o in t]);tt=np.array([o['t'] for o in t]);v=np.linalg.norm(P[-1]-P[0])/(tt[-1]-tt[0]);print('TRACK',t[0]['i'],t[-1]['i'],len(t),'speed %.1f'%v,'person %.2f'%np.mean([o['per']>.2 for o in t]))
    if len(t)>8:
        for o in t[::3]:print('  ',o['i'],'z %.1f'%o['z'],o['zz'],'u %d'%o['u'],o['box'],round(o['per'],2))
pickle.dump(tr,open('prep/people.pkl','wb'))
print('own speed m/s',[round(float(np.linalg.norm(pose(i+1)[:3,3]-pose(i)[:3,3])/(ts[i+1]-ts[i])),1) for i in range(150,234,6)])
