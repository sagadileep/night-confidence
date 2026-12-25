"""is the distance shown in the film right? Compared with the labelled place of the same person"""
import sys;sys.argv=['x',sys.argv[1],sys.argv[2],'o',sys.argv[3]]
import film as X, numpy as np, json, os
R={}
for n,a,b,m,_ in X.SC:
    X.prepare(n);d=X.D[n];S=[];M=[];print(n[-8:],[(k,i,round(float(np.linalg.norm(X.DATA[n][k]['pl'][i][0]))) if i else 0,int(s)) for k in range(a,b,4) for i,s in [X.main_person(n,k)]],'eyes',X.E_[n])
    for k in range(a,b):
        i,s=X.main_person(n,k)
        if i is None:continue
        P=X.DATA[n][k]['pl'][i][0];an=d.F[k]['annos'];g=[np.array(q[:2],float) for c,q in zip(an['name'],an['gt_boxes_livox']) if str(c) in('Pedestrian','Bike')]
        if not g:continue
        e=min(g,key=lambda q:np.linalg.norm(q-P));(S if s else M).append((float(np.linalg.norm(P)),float(np.linalg.norm(e)),float(np.linalg.norm(e-P))))
    f=lambda Z:dict(moments=len(Z),distance_error_m=round(float(np.median([abs(x-y) for x,y,_ in Z])),1),largest=round(max(abs(x-y) for x,y,_ in Z),1),place_error_m=round(float(np.median([z for *_,z in Z])),1)) if Z else None
    R[n]=dict(seen=f(S),remembered=f(M));print('   ',R[n])
json.dump(R,open(os.path.join(X.H1,'distance_check.json'),'w'),indent=1)
