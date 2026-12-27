import sys,json,numpy as np; A=sys.argv; sys.path[:0]=['/home/claude/night-confidence/daylayer/animals']; sys.argv=['x',A[1],A[2],'.35','.25','/tmp/none.json','']; import exam2 as E
V=np.load(E.P+'w/vid.npy'); B=json.load(open(E.P+'w/vid.json')); X=[]
for im,(i,bb) in zip(V,B):
    if bb: D=E.look(im,.05); X+=[(b[3]-b[1],max([e[0] for e in D if E.iou(e[1:],b)>.25] or [0])) for b in bb]
h=np.array([x[0] for x in X]); q=np.array([x[1] for x in X]); print(A[3],'Illinois at 0.25:',int((q>=.25).sum()),'of',len(q),'|',{f'{a}-{b} high':f'{int((q[(h>=a)&(h<b)]>=.25).sum())} of {int(((h>=a)&(h<b)).sum())}' for a,b in((0,25),(25,50),(50,90),(90,400))},flush=True)
