"""Does it help to look at several pictures in a row? No teaching: finds of the frozen detector (eval/MULTICAM.md) on the Berlin night drives (ZUT), never taught on them,
people marked in the heat picture itself, about 3 pictures a second. Written before counting: settings are chosen on the first part (drive 23:08 and the first half of 23:14),
the result is counted on the rest (second half of 23:14 and Berlin-Szczecin); both ways at exactly 1 false find in 10 pictures; it helps if small people gain at least 3 points
and the range of the difference (whole minutes drawn again) stays above 0.
usage: python in_a_row.py zut_mc.json out.json"""
import sys,json,numpy as np,itertools
R=json.load(open(sys.argv[1])); D=[]
for d in sorted(R):
    r=sorted(R[d],key=lambda x:x['frame']); h=len(r)//2
    if '23.08' in d: D.append(('choose',r))
    elif '23.14' in d: D+= [('choose',r[:h]),('result',r[h:])]
    else: D.append(('result',r))
B=[(0,12),(12,16),(16,24),(24,40),(40,999),(0,24)]
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1])
    return 0. if w<=0 or h<=0 else w*h/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)
lo=lambda p: np.log(p/(1-p))
def score(rows,g,b,gate):                                # evidence of the same thing in earlier pictures is added, fading by g each picture
    out=[]; prev=[]; pf=None
    for r in rows:
        if pf is None or r['frame']-pf>30: prev=[]
        now=[]
        for q,*x in r['det']:
            s=lo(min(max(q,.01),.99)); h=x[3]-x[1]; c=((x[0]+x[2])/2,(x[1]+x[3])/2); e=0.
            for S,y,cy,hy in prev:
                if .6<h/hy<1.7 and abs(c[0]-cy[0])<gate*h+3 and abs(c[1]-cy[1])<.5*gate*h+3: e=max(e,S)
            now.append((s+b+g*e if g else s,x,c,h))
        prev=[(max(n[0],0.),n[1],n[2],n[3]) for n in now]; pf=r['frame']; out.append([(n[0],n[1]) for n in now])
    return out
def count(part,g,b,gate):
    P,F,n=[],[],0
    for w,rows in D:
        if w!=part: continue
        for r,X in zip(rows,score(rows,g,b,gate)):
            G=[x[1:] for x in r['gt'] if x[0] in(0,'0','person')]; X=sorted(X,key=lambda x:-x[0]); used=set()
            st=[-99.]*len(G)
            for s,x in X:
                o=[(iou(x,y),i) for i,y in enumerate(G)]; m=max(o,default=(0,0))
                f=[(v,i) for v,i in o if v>=.3 and i not in used]
                if f: i=max(f)[1]; used.add(i); st[i]=s
                elif m[0]<.1: F.append(s)
            for y,s in zip(G,st): P.append((n//180,y[3]-y[1],s))
            n+=1
    t=sorted(F,reverse=True)[int(.1*n)]; P=np.array(P); return n,t,P
def rate(P,t,a,b): k=(P[:,1]>=a)&(P[:,1]<b); return round(float((P[k,2]>t).mean()*100),1),int(k.sum())
best=max(((rate(P,t,0,24)[0]+rate(P,t,24,999)[0],s) for s in itertools.product((.3,.5,.7,.9),(1.,1.5,2.,2.5,3.,3.5),(.5,1.,1.5)) for n,t,P in[count('choose',*s)]))
print('chosen',best); O={'chosen':best}
for part in('choose','result'):
    n,t0,P0=count(part,0,0,1); _,t1,P1=count(part,*best[1]); g=np.random.default_rng(0); m=P0[:,0].astype(int); print(part,'pictures',n)
    for a,b in B:
        k=(P0[:,1]>=a)&(P0[:,1]<b); d=((P1[k,2]>t1)*1.-(P0[k,2]>t0)); u=m[k]; M=m.max()+1; v=[]
        for _ in range(3000): w=np.bincount(g.integers(0,M,M),minlength=M)[u]; v.append((d*w).sum()/max(w.sum(),1)*100)
        r=dict(people=int(k.sum()),minutes=len(set(u)),one=rate(P0,t0,a,b)[0],row=rate(P1,t1,a,b)[0],any=round(float((P0[k,2]>-90).mean()*100),1),gain=[round(float(x),1) for x in(d.mean()*100,*np.percentile(v,[2.5,97.5]))]); print(f'{a}-{b}',r); O[f'{part} {a}-{b}']=r
json.dump(O,open(sys.argv[2],'w'),indent=1)
