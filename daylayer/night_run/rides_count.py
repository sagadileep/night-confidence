"""usage: python rides_count.py path | count. Rules: RULES_NIGHT_RIDES.md"""
import sys,os,json,math,collections; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import numpy as np; import teach_night as T; RES=os.environ['RES']; NAMES=('old','all1','all2','med1'); FX=1200*1.8
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n')); lo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(T.iou(x[1:],a[1:])<.5 for a in R): R.append(x)
    return R
def join(D,k):
    C=[]
    for n in NAMES:
        for x in slim(D[n][k]):
            m=max(((T.iou(x[1:],c['b']),i) for i,c in enumerate(C) if n not in c),default=(0,0))
            if m[0]>=.45: C[m[1]][n]=x[0]
            else: C.append({'b':x[1:],n:x[0]})
    return [[1/(1+math.exp(-sum(lo(c.get(n,.02)) for n in NAMES)/len(NAMES))),*c['b']] for c in C],None,[c['b'] for c in C if sum(n in c for n in NAMES)>=3]
S={n:rd(f'{RES}/rides/look_{n}.jsonl') for n in NAMES}; KEYS=sorted(S['old']); J={k:join(S,k) for k in KEYS}; RIDE=collections.defaultdict(list); [RIDE['/'.join(k.split('/')[3:5])+'/'+k.split('/')[6][len('no_dog_bike_no_obstruction_man'):]+'|'+k.split('/')[7]].append(k) for k in KEYS]; no=lambda k:int(k[-12:-4])
def path(r):
    K=RIDE[r]; a,b=[int(v) for v in r.split('|')[1].replace('m','').split(' to ')]; P=np.array([(no(k),FX/(q[3]-q[1]),(q[0]+q[2])/2,(q[1]+q[3])/2) for k in K for q in JJ[k]]); t,d=P[:,0],P[:,1]; g=np.random.default_rng(0); best=(0,None); L=no(K[-1])-no(K[0]); sgn=np.sign(b-a); big=np.where(d<=FX/25)[0]
    for _ in range(6000):
        i,j=big[g.integers(len(big),size=2)]
        if abs(t[i]-t[j])<.1*L: continue
        s=(d[j]-d[i])/(t[j]-t[i])
        if s*sgn<=0 or not .3*abs(b-a)<abs(s)*L<3*abs(b-a): continue
        ok=(abs(d-(d[i]+s*(t-t[i])))<.1*d)&(d<=FX/25); n=len(set(t[ok]))
        if n>best[0]: best=(n,ok)
    q=np.where(best[1])[0]; q=q[np.argsort(t[q])]; use=[]; m=len(q)
    for i in q:                                          # the near part: one find a picture, close to the middle of its neighbours
        w=q[abs(t[q]-t[i])<=45]
        if abs(d[i]-np.median(d[w]))<.12*d[i] and abs(P[i,2]-np.median(P[w,2]))<max(.5*FX/d[i],6) and not any(t[i]==t[j] for j in use[-3:]): use.append(i)
    far=sorted(use,key=lambda i:t[i]); far=far if sgn>0 else far[::-1]      # outwards: away in time from the near end
    T_=sorted(set(t)); T_=T_ if sgn>0 else T_[::-1]; mid=far[len(far)//2]; chain=[i for i in far[:len(far)//2+1]]
    for x in T_:
        if (x-t[mid])*sgn<=0: continue
        w=chain[-15:]; dd,uu,vv=[float(np.median(P[w,c])) for c in(1,2,3)]; k=0.
        if len(w)>=8: k=np.polyfit(t[w],d[w],1)[0]; k=max(k*sgn,0)*sgn; dd=float(np.median(d[w]-k*t[w])+k*x); uu=float(np.median(P[w[-5:],2])); vv=float(np.median(P[w[-5:],3]))
        dd=min(dd,float(np.median(P[w,1]))*1.4); C=[i for i in np.where(t==x)[0] if abs(d[i]-dd)<.2*dd and abs(P[i,2]-uu)<=max(.5*FX/dd,6) and abs(P[i,3]-vv)<=max(.5*FX/dd,6)]
        if C: chain.append(min(C,key=lambda i:abs(d[i]-dd)))
    chain=np.array(sorted(set(chain),key=lambda i:t[i])); tt=t[chain]; sm=np.array([[np.median(P[chain[max(i-7,0):i+8],c]) for c in(1,2,3)] for i in range(len(chain))]); z=sm[:,0]; z=np.maximum.accumulate(z) if sgn>0 else np.maximum.accumulate(z[::-1])[::-1]
    gap=float(np.max(np.diff(tt))) if len(tt)>1 else 9e9; return dict(t=tt.tolist(),d=z.tolist(),u=sm[:,1].tolist(),v=sm[:,2].tolist(),told=[a,b],points=len(chain),pictures=len(K),near=float(z.min()),far=float(z.max()),longest_gap_pictures=gap,good=bool(z.max()>=97))
JJ={k:[c for c in join(S,k)[2]] for k in KEYS}
W={r:path(r) for r in RIDE}
def show():
    for r,p in W.items():
        i=[int(np.argmin(abs(np.array(p['d'])-x))) for x in(20,50,100,130) if x<=p['far']+3]; T.say(r,'| followed from %.0f to %.0f m, told %s, %d points in %d pictures, longest gap %d frames'%(p['near'],p['far'],p['told'],p['points'],p['pictures'],p['longest_gap_pictures']),'| frame and place at 20/50/100/130 m',[(int(p['t'][j]),round(p['u'][j]),round(p['v'][j])) for j in i],'| OK' if p['good'] else '| LEFT OUT')
def at(r,k):
    p=W[r]; x=no(k)
    if not p['t'][0]<=x<=p['t'][-1]: return None
    d,u,v=[float(np.interp(x,p['t'],p[c])) for c in('d','u','v')]; return d,u,v,FX/d
def on(x,u,v,h): return abs((x[0]+x[2])/2-u)<=max(.5*h,6) and abs((x[1]+x[3])/2-v)<=max(.5*h,6) and .5<=(x[3]-x[1])/h<=2
def count():
    _,Q=T.traffic(); N={n:rd(f'{RES}/look_{n}.jsonl') for n in NAMES}; M={n:(N[n],S[n]) for n in NAMES}; M['four']=({q[3]:join(N,q[3])[0] for q in Q},{k:J[k][0] for k in KEYS}); O={}; need=lambda v:v/3.6*1.5+(v/3.6)**2/14; GOOD=[r for r in W if W[r]['good']]; FAR={r:W[r]['far'] for r in GOOD}
    for n,(A,B) in M.items():
        F=[]
        for _,s,_,k,G in Q:
            K=[]
            for q,*b in sorted(A[k],reverse=True):
                if any(T.iou(b,a)>.5 for a in K): continue
                K.append(b)
                if not any(T.iou(b,g)>.1 or T.on(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G): F.append(q)
        F.sort(reverse=True); o={}; g=np.random.default_rng(0); X={}
        for r in GOOD: X[r]=[(a[0],max([q for q,*x in B[k] if on(x,*a[1:])],default=0.)) for k in RIDE[r] for a in [at(r,k)] if a]
        for nm,rate in(('strict',.01),('loose',.1)):
            t=F[int(rate*len(Q))] if len(F)>int(rate*len(Q)) else .02; o[nm]=dict(limit=round(t,3),one_look={d:round(100*float(np.mean([np.mean([s>t for z,s in X[r] if d<=z<d+20]) for r in GOOD if any(d<=z<d+20 for z,_ in X[r])]))) for d in range(20,241,20) if any(d<=z<d+20 for r in GOOD for z,_ in X[r])})
            for v in(50,80,100,120):
                st=v/3.6/3; y={}
                for r in GOOD:
                    if v==120 and FAR[r]<129: continue
                    z,s=np.array(X[r]).T; ix=[np.where((z>=i/2)&(z<i/2+10))[0] for i in range(520)]; c=0
                    for _ in range(2000):
                        x=250-g.random()*st; last=False; got=0.
                        while x>0:
                            I=ix[int(x*2)]; hit=len(I)>0 and s[I[g.integers(len(I))]]>t
                            if hit and last: got=x; break
                            last=hit; x-=st
                        c+=got>=need(v)
                    y[r]=round(c/20,1)
                o[nm][str(v)]=dict(mean=round(float(np.mean(list(y.values()))),1),by_ride=y)
        O[n]=o; T.say(f"{n:5s} strict: 50 {o['strict']['50']['mean']:.0f}, 80 {o['strict']['80']['mean']:.0f}, 100 km/h {o['strict']['100']['mean']:.0f} {list(o['strict']['100']['by_ride'].values())}, 120 {o['strict']['120']['mean']:.0f} {list(o['strict']['120']['by_ride'].values())}; loose 100: {o['loose']['100']['mean']:.0f}, 120: {o['loose']['120']['mean']:.0f}\n      one look, strict {o['strict']['one_look']}")
    a,b=O['four']['strict']['100'],O['old']['strict']['100']; O['marks']=dict(m1=bool(a['mean']>=b['mean']+(10 if b['mean']<=85 else 0)),m2=all(a['by_ride'][s]>=b['by_ride'][s]-5 for s in b['by_ride']),goal90=bool(a['mean']>=90)); O['rides']={r:{k:(v if not isinstance(v,np.ndarray) else v.tolist()) for k,v in p.items()} for r,p in W.items()}; T.say('marks',O['marks']); json.dump(O,open(RES+'/rides.json','w'),indent=1)
dict(path=show,count=count)[sys.argv[1]]()
