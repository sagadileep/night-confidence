
import json,collections,random
S2=open('eyes/s2.py').read().replace('/tmp/w2.py','eyes/w2.py');src=S2
exec(S2[:S2.index("UNSURE={26,28}")])
exec(S2[S2.index("Z2,P=T.nights()"):S2.index("print('four, limit after his look (floor)")])
F2='../far_people_run/results/'
base=dict(D)
big={n:dict(json.loads(l) for l in open(F2+f'look_{n}_1280.jsonl')) for n in('old','all2','med1')}
print('same pictures',all(set(big[n])==set(base[n]) for n in big), len(big['old']))
def setD(m):
    D.clear();D.update(m)
    globals()['NM']=tuple(m)
def show(t,m,single=False):
    setD(m)
    if single:
        n=list(m)[0];fn=lambda k:[dict(s=x[0],b=x[1:]) for x in slim(D[n][k])]
    else: fn=join
    if single: M=fn
    else:
        cache={};M=lambda k:cache.setdefault(k,join(k))
    f=false(M);t18=f[18][0];g_=run(M,t18);print(f'{t:34s} limit {t18:.3f} mean {g_[0]}',list(g_[1].values()))
print(list(run(lambda k:[],1)[1]))
for n in big: show(n+' 640',{n:base[n]},True); show(n+' 1280',{n:big[n]},True)
show('four (as before)',{k:base[k] for k in('old','all1','all2','med1')})
show('three at 1280',big)
show('four + three at 1280',{**base,**{n+'_b':v for n,v in big.items()}})
