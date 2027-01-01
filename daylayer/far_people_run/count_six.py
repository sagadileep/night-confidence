
"""Counts the far-people run by RULES.md: six against four, on foot and on the night rides (rider paths stay those of the four)."""
import sys,os,json,shutil,importlib.util
NR=os.environ['NR']; FP=os.environ['FP']; OUT=os.environ['OUT']; os.makedirs(OUT,exist_ok=True)
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n'))
src=open(NR+'/rides_count.py').read(); head,tail=src.rsplit('\n',2)[0] if src.endswith('\n') else src.rsplit('\n',1)[0],None
os.environ['RES']=NR+'/results'; sys.path.insert(0,NR); __file__=NR+'/rides_count.py'; exec(head)
FOUR=('old','all1','all2','med1'); SIX=FOUR+('far1','fars')
A={n:rd(f'{NR}/results/look_{n}.jsonl') for n in FOUR}; A.update({n:rd(f'{FP}/results/look_{n}.jsonl') for n in('far1','fars')})
B=dict(S); B.update({n:rd(f'{FP}/results/rides/look_{n}.jsonl') for n in('far1','fars')})
BIG={n:rd(f'{FP}/results/look_{n}_1280.jsonl') for n in('old','all2','med1','far1','fars')}
def mix(D,names,keys):
    global NAMES
    NAMES=names; return {k:join(D,k)[0] for k in keys}
foot={'four':mix(A,FOUR,list(A['old'])),'six':mix(A,SIX,list(A['old'])),'three1280':mix(BIG,('old','all2','med1'),list(A['old'])),'five1280':mix(BIG,tuple(BIG),list(A['old']))}
for n,X in foot.items():
    with open(f'{OUT}/look_{n}.jsonl','w') as o:
        for k,v in X.items(): o.write(json.dumps([k,v])+'\n')
s=src[src.index('def count():'):src.rindex('\n    a,b=O[')]
i,j=s.index('N={n:rd('),s.index('O={}; need'); s=s[:i]+'M=MM; '+s[j:]+'\n    return O'
MM={'four':(foot['four'],mix(B,FOUR,KEYS)),'six':(foot['six'],mix(B,SIX,KEYS)),'far1':(A['far1'],B['far1']),'fars':(A['fars'],B['fars'])}
NAMES=FOUR; exec(s); print('=== night rides'); O=count(); json.dump(O,open(OUT+'/rides_six.json','w'))
