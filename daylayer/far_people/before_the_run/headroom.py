"""how much does teaching bring at most and how much has it brought already? Finds that exist, nothing taught. Every method: exactly 1 false find in 10 pictures on the result recordings.
usage: python headroom.py <NightConfidence folder> <folder with small_*.jsonl> <out.json>"""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); H=H if os.path.exists(H+'/count_people.py') else H+'/..'; s=open(H+'/count_people.py').read(); OO=sys.argv[3]; sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],'x']; exec(s[:s.index('BANDS=')])
B=[(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]; g=np.random.default_rng(1); rec=sorted({k[:19] for k in TE}); ix={r:i for i,r in enumerate(rec)}; W=[np.bincount(g.integers(0,len(rec),len(rec)),minlength=len(rec)) for _ in range(2000)]
N={k:[(q,b) for q,c,*b in A.D['new'][k] if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW] for k in K}; S1=TH_['sharp']
def joined(ds):                                           # tables from the learning recordings; for `new` these were seen in teaching, so its table is from there only as a scale
    src=lambda m,k: N[k] if m=='new' else S1[k][m]; ref=TE[::2] if 'new' in ds else LE; tab={m:np.array(sorted(q for k in ref for q,b in slim(src(m,k)) if truth(k,b)==0)) for m in ds}
    return {k:slim([(1/(1+10*((len(tab[m])-np.searchsorted(tab[m],q,'left'))+.5)/len(ref))+1e-4*q,b) for m in ds for q,b in src(m,k)]) for k in K}
R={}; by={}; [by.setdefault(A.when[k],[]).append(k) for k in TE if P_[k]]; oth={k:next((x for x in (by[w][i] for i in np.random.default_rng(5).integers(0,len(by[w]),30)) if x[:19]!=k[:19]),k) for w in by for k in by[w]}
M=dict(pair=joined(['old','rain']),taught={k:slim(N[k]) for k in K},all3=joined(['old','rain','new'])); Z={}
for n,F_ in M.items():
    P,Q=count(F_,TE); t=sorted((q for q,_ in Q),reverse=True)[int(.1*len(TE))]; L,_=count(F_,list(oth),oth); P=[p for p in P if p[3]==0]; L=[p for p in L if p[3]==0]; Z[n]=np.array([p[2]>t for p in P]); I=np.array([ix[p[0][:19]] for p in P]); r=np.array([p[1] for p in P]); lr=np.array([p[1] for p in L])
    any_=lambda X,q,a,b: 100*float(np.mean([p[2]>0 for p,z in zip(X,q) if a<=z<b])); R[n]={f'{a}-{b}':dict(found=round(100*float(Z[n][(r>=a)&(r<b)].mean()),1),weak=round(any_(P,r,a,b),1),weak_by_luck=round(any_(L,lr,a,b),1),n=int(((r>=a)&(r<b)).sum())) for a,b in B}; print(n,R[n])
for x,y in(('taught','pair'),('all3','pair'),('all3','taught')):
    for a,b in B:
        m=(r>=a)&(r<b); d=(Z[x]*1.-Z[y])[m]; i=I[m]; v=[(d*w[i]).sum()/max(w[i].sum(),1)*100 for w in W]; R[f'{x}-{y} {a}-{b}']=[round(float(q),1) for q in(d.mean()*100,*np.percentile(v,[2.5,97.5]))]
    print(x,'minus',y,{k.split()[1]:R[k] for k in R if k.startswith(f'{x}-{y} ')})
json.dump(R,open(OO,'w'),indent=1)
