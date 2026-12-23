from comp9 import *;import time,json
part=int(sys.argv[1]);t0=time.time();INF={}
N=[11128+k/6 for k in range(781)]
for k,n in enumerate(N):
    if k%2!=part or os.path.exists(f'f/{k:03d}.ok'):continue
    v,inf,E=dayframe(n);cv2.imwrite(f'f/{k:03d}.jpg',v,[1,95]);json.dump([(a,None if p is None else p.tolist(),c,float(L)) for a,p,c,L in inf],open(f'f/{k:03d}.ok','w'))
    if k%60==0:print(k,round(time.time()-t0),flush=True)

