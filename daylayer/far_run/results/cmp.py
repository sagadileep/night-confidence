import json,numpy as np; O={'35 % new':'/home/claude/an/r9/farb35.json','65 % new':'/home/claude/an/r9/farb65.json','now':'/home/claude/an/r8/far.json','4000':'/home/claude/an/r9/far4000.json','6000':'/home/claude/an/r9/far6000.json'}
D={k:json.load(open(f)) for k,f in O.items()}; Z=('40','50','60','75')
a=[np.array(D[k]['far'][z])[:,0] for k in('now','6000') for z in Z]; print('same animals',all(np.allclose(a[i],a[i+4]) for i in range(4)))
def rec(R,f,z): v=np.array([f(np.array(x[1:3])) for q in z for x in R['far'][q]]); return v
for name,w in(('whole picture',lambda v:v[0]),('whole + middle, best of both',lambda v:v.max()),('middle only counts a quarter less',lambda v:max(v[0],v[1]*.75))):
    print(name)
    for k,R in D.items():
        r=np.array([w(np.array(x)) for x in R['road']]); q=rec(R,w,Z); n=rec(R,w,('20','30')); o=[]
        for fr in(.005,.01,.025,.05):
            t=np.sort(r)[::-1][int(fr*len(r))]; o.append(f'at {fr*100:.1f} wrong in 100: {np.mean(q>t)*100:.0f} % far, {np.mean(n>t)*100:.0f} % near (strength {t:.2f})')
        print('  ',k,'|',' | '.join(o),f'| at .18: {np.mean(q>.18)*100:.0f} %, wrong {np.mean(r>.18)*100:.1f}')
q={k:rec(R,lambda v:v[0],Z) for k,R in D.items()}; g=np.random.default_rng(0)
for k in('6000','35 % new','65 % new'):
    t=[np.sort([x[0] for x in D[j]['road']])[::-1][int(.025*len(D[j]['road']))] for j in('now',k)]; d=(q[k]>t[1]).astype(float)-(q['now']>t[0]); b=[d[g.integers(len(d),size=len(d))].mean() for _ in range(4000)]; print(k,'minus now at 2.5 wrong in 100:',round(d.mean()*100,1),'points, 95 % range',np.percentile(np.array(b)*100,[2.5,97.5]).round(1),'n',len(d))
