"""people from the thermal camera, distance from the laser, speed from the radar; cars from the camera, speed from the radar"""
import json,pickle,numpy as np,cv2
from cal import pose
from rad import load
from meas import ego
n='night_rain_1';O,TR,RP=load(n);R=pickle.load(open('det.pkl','rb'));PC=np.array(O['pcl']);KC=json.load(open('cal_n_l2.json'));KT=json.load(open('cal_n_lt.json'));t0=O['cam'][0];F=sorted(R)
def proj(K,p):
    Rm,t=pose(K);q=np.asarray(p)@Rm.T+t;return np.stack([q[...,0]/np.maximum(q[...,2],.1)*K[6]+K[8],q[...,1]/np.maximum(q[...,2],.1)*K[7]+K[9]],-1),q[...,2]
def lift(K,u,z):
    Rm,t=pose(K);q=np.stack([(u[...,0]-K[8])/K[6]*z,(u[...,1]-K[9])/K[7]*z,np.full(u.shape[:-1],z)],-1);return (q-t)@Rm
def depth(z,lo=2.5):
    z=np.sort(z[z>lo])
    if len(z)<2:return None
    # nearest compact group
    g=np.split(z,np.nonzero(np.diff(z)>max(.6,.03*z[0]))[0]+1);g=[q for q in g if len(q)>=max(2,.12*len(z))];return float(np.median(g[0])) if g else None
def iou(a,b):i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
ST={}
for t in F:
    d=R[t];p=np.load(f"{n}/pcl/{PC[np.argmin(abs(PC-t))]}.npz")['p'].astype(np.float32)/100;p=p[p[:,0]>1];r=RP[int(np.argmin(abs(TR-t)))];v=ego(r);ra=np.degrees(np.arctan2(r[:,1],r[:,0]));rr=np.hypot(r[:,0],r[:,1]);res=r[:,3]+v*r[:,0]/np.maximum(np.linalg.norm(r[:,:3],axis=1),.1)
    def radar(X,w):
        a=np.degrees(np.arctan2(X[1],X[0]));D=np.hypot(X[0],X[1]);k=(abs(ra-a)<np.degrees(w/2/D)+.7)&(abs(rr-D)<1.2+w/2);k2=k&(abs(res)>.35);q=k2 if k2.sum()>=1 else k;return (float(-np.median(r[q,3])),float(np.median(res[q])),int(k.sum()),int(k2.sum())) if q.any() else None
    H=[];B=[(max(q*1.0 if s=='old' else q*2.2,0),k,b) for s in('old','rain') for q,k,b in d[s]];B.sort(key=lambda x:-x[0])
    for q,k,b in B:
        if q<.28 or (b[3]-b[1])<12 or any(iou(b,h['b'])>.35 or (min(b[2],h['b'][2])-max(b[0],h['b'][0])>.6*(b[2]-b[0]) and min(b[3],h['b'][3])-max(b[1],h['b'][1])>.5*(b[3]-b[1])) for h in H):continue
        u,z=proj(KT,p);c=[b[0]+.2*(b[2]-b[0]),b[1]+.08*(b[3]-b[1]),b[2]-.2*(b[2]-b[0]),b[3]-.12*(b[3]-b[1])];k_=(u[:,0]>c[0])&(u[:,0]<c[2])&(u[:,1]>c[1])&(u[:,1]<c[3]);hd=1.72*KT[7]/(b[3]-b[1]);z_=z[k_];D=depth(z_[abs(np.log(z_/hd))<.5]) if k_.any() else None;Z=D or hd;X=lift(KT,np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]),Z)
        H.append(dict(kind='person' ,q=q,b=b,Z=Z,laser=D is not None,X=X,rad=radar(X,.8)))
    C=[]
    for q,k,b,m in d['cam']:
        if k==0 or k==1 or q<.35:
            continue
        if b[3]>640 and b[2]-b[0]>600:continue
        u,z=proj(KC,p);M=np.zeros((720,1280),np.uint8);cv2.fillPoly(M,[m.astype(np.int32)],1);i=(u[:,0]>=0)&(u[:,0]<1280)&(u[:,1]>=0)&(u[:,1]<720);i[i]&=M[u[i][:,1].astype(int),u[i][:,0].astype(int)]>0;D=depth(z[i]);w=1.85
        if D is None:continue
        X=lift(KC,np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]),D);C.append(dict(kind='car',q=q,b=b,m=m,Z=D,X=X,rad=radar(X,max(1.8,(b[2]-b[0])/KC[6]*D))))
    ST[t]=dict(v=v,people=H,cars=C,campeople=[(q,b) for q,k,b,m in d['cam'] if k==0])
pickle.dump(ST,open('st.pkl','wb'))
if __name__=='__main__':
    for t in F[::6]:
        s=ST[t];print(round((t-t0)/1e9,1),'v',round(s['v']*3.6),'P',[(round(h['q'],2),round(h['Z'],1),h['laser'],round(float(h['X'][1]),1),h['rad'] and (round(h['rad'][1],1),h['rad'][3])) for h in s['people']],'camP',[round(q,2) for q,_ in s['campeople']],'C',[(round(c['Z']),round(float(c['X'][1])),c['rad'] and (round(c['rad'][0]*3.6),round(c['rad'][1]*3.6))) for c in s['cars'] if c['rad'] and abs(c['rad'][1])>1])
