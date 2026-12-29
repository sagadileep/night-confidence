"""One of the two frozen people detectors (`rain`) sees far people better than the pair joined as until now (taught_before.py, learning recordings only). Can the joining be mended? Nothing is taught.
usage: python join_better.py <NightConfidence folder> <folder with small_*.jsonl> <out.json>
Written before counting on the result recordings (21:25 h UTC, 29 December 2026):
- the way of joining is chosen on the LEARNING recordings only: most people found at 60-100 m, while 15-30 and 30-50 m lose at most 1 point against the pair;
- counted once on the RESULT recordings (4,437 pictures), both ways at exactly 1 false find in 10 pictures. PASSED if 60-100 m gains at least 3 points with the range above 0, and 15-30 and 30-50 m do not lose more than 1 point;
- the same choice is made separately for our own camera's sharpness and reported in the same way.
Ways: a) finds shorter than H picture points only from `rain`, taller ones from both; b) weighted sum of the two strengths (log-odds, matched by place, missing = 0.02) with weight w for `rain`; c) b with one weight below H and another above."""
import sys,os; H_=os.path.dirname(os.path.abspath(__file__)); H_=H_ if os.path.exists(H_+'/count_people.py') else H_+'/..'; s=open(H_+'/count_people.py').read(); OO=sys.argv[3]; sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],'x']; exec(s[:s.index('BANDS=')])
B=[(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]; lo=lambda p: float(np.log(p/(1-p))); g=np.random.default_rng(1); O={}
def pairs(cam):
    """each place once: strength of old and rain there"""
    M={}
    for k in K:
        X=slim(TH_[cam][k]['rain']); Y=slim(TH_[cam][k]['old']); u=set(); r=[]
        for q,b in X:
            m=max(((iou(b,y[1]),j) for j,y in enumerate(Y) if j not in u),default=(0,0)); v=.02
            if m[0]>=.45: u.add(m[1]); v=Y[m[1]][0]
            r.append((v,q,b))
        M[k]=r+[(q,.02,b) for j,(q,b) in enumerate(Y) if j not in u]
    return M
c_=lambda p: lo(min(max(p,.01),.99))
def way(cam,M,tab,w):
    if w[0]=='a': rare=lambda m,q:1/(1+10*((len(tab[m])-np.searchsorted(tab[m],q,'left'))+.5)/len(LE))+1e-4*q; return {k:slim([(rare(m,q),b) for m in('old','rain') for q,b in TH_[cam][k][m] if m=='rain' or b[3]-b[1]>=w[1]]) for k in K}
    return {k:slim([(1/(1+np.exp(-((1-v)*c_(o)+v*c_(r)))),b) for o,r,b in M[k] for v in[w[2] if b[3]-b[1]<w[1] else w[3]]]) for k in K}
def found(FD,keys):
    P,Q=count(FD,keys); Q=sorted((q for q,_ in Q),reverse=True); t=Q[int(.1*len(keys))]; P=[p for p in P if p[3]==0]; return np.array([p[2]>t for p in P]),np.array([p[1] for p in P]),[p[0][:19] for p in P]
def tell(a,b,r,rec):
    u=sorted(set(rec)); ix={x:i for i,x in enumerate(u)}; I=np.array([ix[x] for x in rec]); W=[np.bincount(g.integers(0,len(u),len(u)),minlength=len(u)) for _ in range(2000)]; R={}
    for x,y in B:
        m=(r>=x)&(r<y); d=(b*1.-a)[m]; i=I[m]; v=[(d*w[i]).sum()/max(w[i].sum(),1)*100 for w in W]; R[f'{x}-{y}']=dict(before=round(100*float(a[m].mean()),1),now=round(100*float(b[m].mean()),1),gain=[round(float(q),1) for q in(d.mean()*100,*np.percentile(v,[2.5,97.5]))],people=int(m.sum()))
    return R
for cam in('sharp','ours'):
    M=pairs(cam); tab={m:np.array(sorted(q for k in LE for q,b in slim(TH_[cam][k][m]) if truth(k,b)==0)) for m in('old','rain')}; base=join(cam); a,r,rec=found(base,LE); f=lambda z,x,y:100*float(z[(r>=x)&(r<y)].mean()); hs=(0,30,45,60,80,120,999)
    W=[('a',h) for h in hs]+[('b',999,v,v) for v in(.3,.5,.7,.85,1.)]+[('c',h,v,u) for h in hs[1:-1] for v in(.5,.7,.85,1.) for u in(0.,.3,.5,.7) if u<v]; TT=[]
    for w in W:
        b,_,_=found(way(cam,M,tab,w),LE); TT.append((f(b,60,100),f(b,15,30)-f(a,15,30),f(b,30,50)-f(a,30,50),w))
    ok=[t for t in TT if t[1]>=-1 and t[2]>=-1]; best=max(ok,key=lambda t:(t[0],t[1]+t[2])); print(cam,'pair on learning 60-100',round(f(a,60,100),1),'chosen',best,'allowed',len(ok),'of',len(TT)); print('   best five',sorted(ok,key=lambda t:-t[0])[:5])
    a2,r2,rc=found(base,TE); F_=way(cam,M,tab,best[3]); b2,_,_=found(F_,TE); R=tell(a2,b2,r2,rc); print('   RESULT recordings',R); wx={}
    for w in('clear','light fog','dense fog','snow'): k=[x for x in TE if A.when[x]==w]; a3,r3,_=found(base,k); b3,_,_=found(F_,k); m=(r3>=60)&(r3<100); wx[w]=[round(100*float(a3[m].mean()),1),round(100*float(b3[m].mean()),1),int(m.sum())]
    print('   weather 60-100',wx); c,_,_=found({k:slim(TH_[cam][k]['rain']) for k in K},TE); only=tell(a2,c,r2,rc); print('   rain alone',only); O[cam]=dict(chosen=[best[3],best[0]],result=R,weather=wx,rain_alone=only)
json.dump(O,open(OO,'w'),indent=1)
