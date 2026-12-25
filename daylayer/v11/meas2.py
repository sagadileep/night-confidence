from rad import load;import numpy as np,collections,json
def box(p,x,m=.3,dy=0):
    g=2*np.arctan2(x[5],x[6]);q=p[:,:2]-np.array([x[2],x[3]+dy]);return (abs(q@[np.cos(g),np.sin(g)])<x[7]/2+m)&(abs(q@[-np.sin(g),np.cos(g)])<x[8]/2+m)
def ego(p):
    """own speed from the echoes of things that stand still: v = -doppler / cos(angle)"""
    r=np.linalg.norm(p[:,:3],axis=1);c=p[:,0]/r;w=-p[:,3]/np.maximum(c,.3);best=(0,0.)
    for v in np.random.default_rng(0).choice(w,60):
        k=abs(p[:,3]+v*c)<.35
        if k.sum()>best[0]:best=(k.sum(),v)
    k=abs(p[:,3]+best[1]*c)<.35;return float(-(p[k,3]*c[k]).sum()/(c[k]**2).sum()) if k.sum()>10 else np.nan
if __name__=='__main__':
    ALL={}
    for n in('dusk_clear_0','night_rain_0','night_rain_1','night_rain_2'):
        O,t,P=load(n);T=collections.defaultdict(list);pc=np.array(O['l3'],dtype=object)
        for a,l in O['l3']:
            for x in l:T[x[0]].append((a,x))
        R=collections.defaultdict(list);E=[]
        L3=O['l3'][::4];E0={}
        for a,l in L3:
            j=int(np.argmin(abs(t-(a))));p=P[j]
            if abs(t[j]-a)>8e7 or len(p)<100:continue
            v=E0[a]=ego(p)
            for x in l:
                d=np.hypot(x[2],x[3])
                if not(x[2]>4 and abs(np.arctan2(x[3],x[2]))<np.radians(45) and d<60):continue
                kind='people' if x[1] in('Pedestrian','BicycleRider') else 'cars' if x[1] in('Car','Van','Truck','Bus') else None
                if not kind:continue
                h=box(p,x);c=np.mean([box(p,x,dy=s).sum()>=2 for s in(-6,-4,4,6)]);g=(kind,'0-20' if d<20 else '20-40' if d<40 else '40-60');R[g].append((h.sum()>=2,c))
                if kind=='cars' and h.sum()>=3:
                    q=[y for b,y in T[x[0]] if abs(b-a)<=5e8];b=[b for b,_ in T[x[0]] if abs(b-a)<=5e8]
                    if len(q)>=6:
                        s=np.array([y[2:4] for y in q]);w=(np.array(b)-a)/1e9;V=[np.polyfit(w,s[:,k],1)[0] for k in(0,1)];u=np.array(x[2:4])/d;E.append((float(np.median(p[h,3])),float(V@u),d))
        print(n,{'/'.join(k):(len(v),round(np.mean([a for a,_ in v]),2),'luck',round(np.mean([b for _,b in v]),2)) for k,v in sorted(R.items())})
        e=np.array(E);g=ALL.setdefault(n[:4],dict(c=[],p=[],e=[]));g['c']+=sum((v for k,v in R.items() if k[0]=='cars' and k[1]!='40-60'),[]);g['p']+=sum((v for k,v in R.items() if k[0]=='people' and k[1]=='0-20'),[]);g['e']+=E
        if len(e):print('   closing speed radar - labels: median error %.2f m/s, half within %.2f, 90%% within %.2f (n=%d); own speed'%(np.median(e[:,0]-e[:,1]),np.median(abs(e[:,0]-e[:,1])),np.percentile(abs(e[:,0]-e[:,1]),90),len(e)),np.nanpercentile(list(E0.values()),[5,50,95]).round(1))
    for n,g in ALL.items():print(n,{k:(len(g[k]),round(float(np.mean([a for a,_ in g[k]])),3),'luck',round(float(np.mean([b for _,b in g[k]])),3)) for k in 'cp'},'speed error km/h half within, 90% within',(np.percentile(np.abs(np.array(g['e'])[:,0]-np.array(g['e'])[:,1]),[50,90])*3.6).round(2),len(g['e']),'moving only',(lambda q:(len(q),(np.percentile(np.abs(q[:,0]-q[:,1]),[50,90])*3.6).round(2)))(np.array([x for x in g['e'] if abs(x[1])>2])))
    raise SystemExit
    for n in('night_rain_0','night_rain_1'):
        O=json.load(open(n+'/o.json'));t0=O['cam'][0];S=collections.defaultdict(lambda:collections.defaultdict(set))
        for a,l in O['l3']:
            for x in l:S[int((a-t0)/1e10)*10][x[1]].add(x[0])
        print(n,{k:{a[:4]:len(b) for a,b in v.items()} for k,v in sorted(S.items())})
