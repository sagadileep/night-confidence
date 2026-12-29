"""only the films, into the cache, for a shell that stops after three minutes"""
import sys,time,os; t=time.time(); sys.argv=['x','road_data','/dev/null']; src=open('far_run/road_prep.py').read(); exec(src[:src.index('for w in WHICH')]); Z=names('rwth_roadside'); N=[n for n in sorted(Z) if n.endswith(('.mp4','.mov')) and '/xt_B2/' not in n]; me,of=int(os.environ['ME']),int(os.environ['OF'])
for n in N[me::of]:
    c=CACHE+'/'+os.path.basename(n)+'.npy'
    if os.path.exists(c): continue
    if time.time()-t>140: break
    np.save(c,film(Z,n))
print(sum(os.path.exists(CACHE+'/'+os.path.basename(n)+'.npy') for n in N),'of',len(N))
