import json,numpy as np,cv2
from scipy.optimize import least_squares
def corners(x):
    _,k,cx,cy,cz,oz,ow,l,w,h=x;a=2*np.arctan2(oz,ow);R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]);c=np.array([[sx*l/2,sy*w/2,sz*h/2] for sx in(-1,1) for sy in(-1,1) for sz in(-1,1)]);return c@R.T+[cx,cy,cz]
A0=np.array([[0,-1,0],[0,0,-1],[1,0,0.]])
def pose(p):return cv2.Rodrigues(np.asarray(p[:3],float))[0]@A0,np.asarray(p[3:6],float)
def project(p,X):R,t=pose(p);q=X@R.T+t;return np.stack([q[...,0]/q[...,2]*p[6]+p[8],q[...,1]/q[...,2]*p[7]+p[9]],-1),q[...,2]
if __name__=='__main__':
    for sets,key,W,H,f0 in((('night_rain_0','night_rain_1'),'l2',1280,720,900),(('dusk_clear_0',),'l2',1280,720,900),(('night_rain_0','night_rain_1'),'lt',640,512,550),(('dusk_clear_0',),'lt',640,512,550)):
        C=[];B=[]
        for n in sets:
            O=json.load(open(n+'/o.json'));T3=np.array([t for t,_ in O['l3']])
            for t,l in O[key][::3]:
                j=int(np.argmin(abs(T3-t)))
                if abs(T3[j]-t)>6e7:continue
                d={x[0]:x for x in O['l3'][j][1]}
                for x in l:
                    if x[0] in d and x[2]-x[4]/2>8 and x[2]+x[4]/2<W-8 and x[3]-x[5]/2>5 and x[3]+x[5]/2<H-5 and d[x[0]][2]>6:C.append(corners(d[x[0]]));B.append([x[2]-x[4]/2,x[3]-x[5]/2,x[2]+x[4]/2,x[3]+x[5]/2])
        C,B=np.array(C),np.array(B)
        if len(C)>1500:k=np.random.default_rng(0).choice(len(C),1500,False);C,B=C[k],B[k]
        def f(p):u,z=project(p,C);z=np.maximum(z,.5);return np.concatenate([(np.c_[u.min(1),u.max(1)]-B).ravel(),(z.min()<1)*np.ones(1)*0])
        best=None
        for g in(f0*.8,f0,f0*1.3):
            r=least_squares(f,[0,0,0,0,-.3,0,g,g,W/2,H/2],loss='soft_l1',f_scale=3,x_scale=[.01,.01,.01,.1,.1,.1,50,50,20,20],max_nfev=300)
            if best is None or r.cost<best.cost:best=r
        e=np.abs(f(best.x)[:-1]);print(sets,key,len(C),'median px',e and 0 if False else round(float(np.median(e)),2),'90%',round(float(np.percentile(e,90)),1),best.x.round(3).tolist(),flush=True);json.dump(best.x.tolist(),open(f"cal_{'n' if 'night' in sets[0] else 'd'}_{key}.json",'w'))
