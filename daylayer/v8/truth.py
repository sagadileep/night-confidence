import pickle,json,numpy as np,sys
sys.argv=['x'];from street import T,TT,F0;import pickle as _p;DET=_p.load(open('n_front_camera.pkl','rb'))
from safe import load
obs,out,dead=pickle.load(open('mem.pkl','rb'));C=[load(f'D/063/annotations/cuboids/{f:02d}.pkl.gz') for f in range(80)];C=[c[c.label.str.contains('Pedestrian|Bicycl|Scooter|Personal')] for c in C]
par={}
def root(u):
    while par.get(u,u)!=u:u=par[u]
    return u
for c in C:      # one person can carry two labels (one per laser scanner): join them
    for u,v in c[['uuid','cuboids.sibling_id']].values:
        par.setdefault(u,u)
        if isinstance(v,str) and len(v)>8:par.setdefault(v,v);par[root(v)]=root(u)
acc={}
for f,c in enumerate(C):
    for u,x,y,z in c[['uuid','position.x','position.y','position.z']].values:acc.setdefault(root(u),{}).setdefault(f,[]).append((x,y,z))
pos={u:{f:np.mean(v,0) for f,v in q.items()} for u,q in acc.items()}
match={}
for i,o in enumerate(obs):
    sc={u:np.median([np.linalg.norm(DET[f][k]['p'][:2]-q[f][:2]) if f in q else 9 for f,k in o]) for u,q in pos.items()};u=min(sc,key=sc.get);match[i]=(u,round(float(sc[u]),2))
def tru(u,t):
    """true position, or None where the dataset has no label: never extended"""
    q=pos[u];k=sorted(q)
    if t<T[k[0]]-1e-3 or t>T[k[-1]]+1e-3:return None
    return np.array([np.interp(t,[T[f] for f in k],[q[f][j] for f in k]) for j in range(3)])
if __name__=='__main__':
    rs=np.random.default_rng(1);rows={}
    for i,o in enumerate(obs):
        if match[i][1]>1.2 or len(o)<4:continue
        last=T[o[-1][0]]
        for n,l in enumerate(out):
            for e in l:
                if e['id']==i and TT[n]>last+.05:
                    p=tru(match[i][0],TT[n])
                    if p is None:continue
                    d=np.array(e['R0']).T@(p[:2]-np.array(e['p']));lp=DET[o[-1][0]][o[-1][1]]['p'][:2];rows.setdefault(i,[]).append((TT[n]-last,float(np.hypot(*d)),bool(abs(d[0])<e['area'][0] and abs(d[1])<e['area'][1]),float(np.linalg.norm(p[:2]-lp))))
    for a in(.5,1.,1.5,2.):
        v=[min(r,key=lambda z:abs(z[0]-a)) for r in rows.values() if abs(min(r,key=lambda z:abs(z[0]-a))[0]-a)<.03];print(f'{a} s: n={len(v)} memory off by median {np.median([z[1] for z in v]):.2f} m (max {max(z[1] for z in v):.2f}), last seen place {np.median([z[3] for z in v]):.2f} m, inside area {sum(z[2] for z in v)}/{len(v)}')
    print('closest man',[(round(z[0],2),round(z[1],2),z[2]) for z in rows[min(rows,key=lambda i:abs(np.median([DET[f][k]['p'][0] for f,k in obs[i]])-0) if i==6 else 9e9)][::8]]);print('people',len(rows),'good match',sum(m[1]<1.2 for m in match.values()),'of',len(obs));json.dump({k:v for k,v in rows.items()},open('film_memory_check.json','w'))
