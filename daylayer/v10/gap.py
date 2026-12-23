"""how good was the memory over gaps: where it expected people against where they were seen again"""
import comp9 as c,numpy as np,copy,json
R=[]
for hide in(1.,2.):
    for i,t in enumerate(c.TK):
        ob=[(n,q) for n in c.N_ for q in c.O[n] if q.get('id')==i]
        if len(ob)<30:continue
        for s in range(12,len(ob),6):
            n0=ob[s-1][0];n1=n0+int(hide*10);w=[q for n,q in ob if n==n1]
            if not w:continue
            z,d=c.fine(ob[0][0],ob[0][1]);C=lambda n:(c.NT[n]@c.TR)[:2,3];m=c.Tr(z,d,C(ob[0][0]),ob[0][0])
            for n,q in ob[1:s]:
                f=c.fine(n,q)
                if f:m.see(f[0],f[1],C(n),n)
            last=m.x[:2].copy();m.go(n1);f=c.fine(n1,w[0]);
            if not f or f[1]>25:continue
            b=lambda p:np.degrees(np.arctan2(p[0]-C(n1)[0],p[1]-C(n1)[1]));R.append((hide,i,abs(b(m.x[:2])-b(f[0])),abs(b(last)-b(f[0])),f[1]))
for h in(1.,2.):q=[r for r in R if r[0]==h];print(h,'s',len(q),'cases',len({r[1] for r in q}),'people; direction off by',round(np.median([r[2] for r in q]),1),'deg, staying put',round(np.median([r[3] for r in q]),1))
