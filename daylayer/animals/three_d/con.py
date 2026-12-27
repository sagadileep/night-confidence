import sys,json,numpy as np,cv2; A=sys.argv; sys.path[:0]=['/home/claude/night-confidence/daylayer/animals']; sys.argv=['x',A[1],A[2],'.35','.25','/tmp/none.json','']; import exam2 as E
V=np.load(E.P+'w/vid.npy'); B=json.load(open(E.P+'w/vid.json'))
def flat(a,k,s): a=a.astype(np.float32); m=cv2.GaussianBlur(cv2.resize(a,(240,185),interpolation=cv2.INTER_AREA),(0,0),s); return np.clip(95+(a-cv2.resize(m,a.shape[::-1]))*k,0,255).astype(np.uint8)
F={'as it is':lambda a:a,'contrast x2':lambda a:np.clip(90+(a.astype(np.float32)-np.median(a))*2,0,255).astype(np.uint8),'contrast x3':lambda a:np.clip(90+(a.astype(np.float32)-np.median(a))*3,0,255).astype(np.uint8),'flat background x3':lambda a:flat(a,3,25)}
for n,f in F.items():
    q=[];h=[];fa=0
    for im,(i,bb) in zip(V,B):
        D=E.look(f(im),.05); fa+=sum(d[0]>=.25 and all(not E.near(d,b) for b in bb) for d in D)
        for b in bb: q.append(max([e[0] for e in D if E.iou(e[1:],b)>.25] or [0])); h.append(b[3]-b[1])
    q=np.array(q);h=np.array(h); print(f'{A[3]:5s} {n:20s} found {int((q>=.25).sum()):3d} of {len(q)}, 40 or more high {int((q[h>=40]>=.25).sum())} of {int((h>=40).sum())}, other finds {fa} in {len(V)} pictures',flush=True)
