"""fast film: are the shown distances and speeds right? usage: python check_fast.py <data> <detections> <readings>"""
import sys;sys.argv=['x',*sys.argv[1:3],'o',sys.argv[3]]
import fast as X,numpy as np,json,os
R={}
for n,a,b,m,nm,*_ in X.SC:
    X.prepare(n);d=X.D[n];e=[];er=[];dv=[];vv=[];T={};shown=[]
    for k in range(d.n):
        an=d.F[k]['annos']
        for c,i,q in zip(an['name'],an['obj_ids'],an['gt_boxes_livox']):T.setdefault((str(c),str(i)),{})[k]=np.array(q[:3],float)
    w=lambda t,k:(d.pose[k]@np.append(t[k],1))[:2]
    for k in range(a,b):
        i,s=X.main_person(n,k);g=[np.linalg.norm(t[k][:2]) for (c,_),t in T.items() if c!='Vehicle' and k in t];G=[t[k][:2] for (c,_),t in T.items() if c!='Vehicle' and k in t]
        if i and G:P=X.DATA[n][k]['pl'][i][0];q=min(G,key=lambda q:abs(np.arctan2(q[1],q[0])-np.arctan2(P[1],P[0])));x=float(np.linalg.norm(P)-np.linalg.norm(q));(e if s else er).append(abs(x));shown.append((k,round(float(np.linalg.norm(P))),round(float(np.linalg.norm(q)))))
        for v in X.CARS[n][k].values():
            c=[(np.linalg.norm(t[k][:2]-v['X']),t) for (c_,_),t in T.items() if c_=='Vehicle' and k in t]
            if not c or min(c,key=lambda c:c[0])[0]>8:continue
            t=min(c,key=lambda c:c[0])[1];dv.append(abs(np.linalg.norm(t[k][:2])-np.linalg.norm(v['X'])));ks=[z for z in(k-4,k+4) if z in t]
            if len(ks)==2:z=(w(t,ks[1])-w(t,ks[0]))/(d.t[ks[1]]-d.t[ks[0]]);vv.append(abs(np.linalg.norm(z)-abs(v['v']))*3.6)
    f=lambda z:[round(float(np.median(z)),1),round(float(np.percentile(z,90)),1),len(z)] if z else None
    F={}
    for i,v in X.FIRST[n].items():
        G=[t[v['k']][:2] for (c,_),t in T.items() if c!='Vehicle' and v['k'] in t];P=X.DATA[n][v['k']]['pl'][i][0];q=min(G,key=lambda q:abs(np.arctan2(q[1],q[0])-np.arctan2(P[1],P[0])),default=None);F[i]=dict(picture=v['k'],shown=round(v['r']),label=None if q is None or abs(np.arctan2(q[1],q[0])-np.arctan2(P[1],P[0]))>.06 else round(float(np.linalg.norm(q))),camera=v['cam'],km_h=round(X.DATA[n][v['k']]['ego']*3.6),stop=round(float(X.stop(n,X.DATA[n][v['k']]['ego']))))
    R[nm]=dict(person_seen=f(e),person_remembered=f(er),vehicle_distance=f(dv),vehicle_speed_km_h=f(vv),first=F);print(nm,{q:v for q,v in R[nm].items() if q!='first'});print('   first',F);print('   ',shown[::4])
json.dump(R,open(os.path.join(X.H1,'fast_check.json'),'w'),indent=1)
