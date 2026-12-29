"""wrong finds on two of the four exam places of xt_B2 (loc1, loc2; loc3 and loc4 stay closed), and the nine pictures with the real dog. usage: python newroads.py detector.onnx out.json"""
import sys,json; A=sys.argv[:]; sys.argv=['x',A[1],A[2]]; sys.path.insert(0,'/home/claude/night-confidence/daylayer/animals'); import far as F,numpy as np,cv2
z=np.load('/mnt/user-data/uploads/Documents/NightConfidence/road_data/b2.npz'); e=np.cumsum(z['n']); J=json.loads(str(z['J'])); R=dict(road=[],dog=[])
for i,(k,n,j) in enumerate(zip(e,z['n'],J)):
    if j[1] not in('loc1','loc2'): continue
    im=cv2.imdecode(z['b'][k-n:k],0); R['road'].append([i,j[1],[list(map(float,d)) for d in F.warm(im,F.net(im))]])
q=np.load('/home/claude/an/inp/roads4.npz'); e=np.cumsum(q['n']); b=q['b']; I=json.load(open('/home/claude/an/r8/drop_info.json'))['dogs']
for i in I: im=cv2.imdecode(b[e[i]-q['n'][i]:e[i]],0); R['dog'].append([i,[list(map(float,d)) for d in F.net(im)]])
json.dump(R,open(A[2],'w')); m=np.array([max([d[0] for d in r[2]] or [0]) for r in R['road']]); l=np.array([r[1] for r in R['road']]); print(A[1].split('/')[-1],len(m),'pictures of new roads, wrong finds in',{t:[int((m[l==p]>t).sum()) for p in('loc1','loc2')] for t in(.1,.18,.25,.4)})
