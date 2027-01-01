
"""The larger-input exam on the 8 night rides by RULES_BIG_INPUT.md (rider paths stay those of the four)."""
import sys,os,json,shutil,importlib.util
NR=os.environ['NR']; FP=os.environ['FP']; OUT=os.environ['OUT']; os.makedirs(OUT,exist_ok=True)
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n'))
src=open(NR+'/rides_count.py').read(); head,tail=src.rsplit('\n',2)[0] if src.endswith('\n') else src.rsplit('\n',1)[0],None
os.environ['RES']=NR+'/results'; sys.path.insert(0,NR); __file__=NR+'/rides_count.py'; exec(head)
FOUR=('old','all1','all2','med1'); SIX=FOUR+('far1','fars')
A={n:rd(f'{NR}/results/look_{n}.jsonl') for n in FOUR}; A.update({n:rd(f'{FP}/results/look_{n}.jsonl') for n in('far1','fars')})
B=dict(S); B.update({n:rd(f'{FP}/results/rides/look_{n}.jsonl') for n in('far1','fars')})
BR={n:rd(f'{FP}/results/big/rides/look_{n}.jsonl') for n in('old','all2','med1')}
BIG={n:rd(f'{FP}/results/look_{n}_1280.jsonl') for n in('old','all2','med1','far1','fars')}
def mix(D,names,keys):
    global NAMES
    NAMES=names; return {k:join(D,k)[0] for k in keys}
THREE=('old','all2','med1'); assert all(set(BR[n])==set(KEYS) for n in THREE),'not complete'
s=src[src.index('def count():'):src.rindex('\n    a,b=O[')]
i,j=s.index('N={n:rd('),s.index('O={}; need'); s=s[:i]+'M=MM; '+s[j:]+'\n    return O'
TK=list(A['old']); MM={'four':(mix(A,FOUR,TK),mix(B,FOUR,KEYS)),'three1280':(mix(BIG,THREE,TK),mix(BR,THREE,KEYS)),**{n+'1280':(BIG[n],BR[n]) for n in THREE}}
NAMES=FOUR; exec(s); print('=== night rides'); O=count(); json.dump(O,open(OUT+'/rides_big.json','w'))
f,t=O['four']['strict']['100'],O['three1280']['strict']['100']; w=min(f['by_ride'],key=f['by_ride'].get)
print('mark 1',t['mean']>=f['mean']-2,f['mean'],t['mean']); print('mark 2',all(t['by_ride'][r]>=f['by_ride'][r]-5 for r in f['by_ride']),{r:(f['by_ride'][r],t['by_ride'][r]) for r in f['by_ride']}); print('mark 3',t['by_ride'][w]>=f['by_ride'][w]+10,w)
