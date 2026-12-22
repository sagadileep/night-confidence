from comp9 import *;import time,json
part=int(sys.argv[1]);t0=time.time();INF={}
N=[10296+k/6 for k in range(517)]
for k,n in enumerate(N):
    if k%1:continue
    v,inf,E=dayframe(n);cv2.imwrite(f'f/{k:03d}.jpg',v,[1,95]);INF[k]=[(a,None if p is None else p.tolist(),c,float(L)) for a,p,c,L in inf]
    if k%60==0:print(k,round(time.time()-t0),flush=True)
json.dump(INF,open('inf.json','w'))
