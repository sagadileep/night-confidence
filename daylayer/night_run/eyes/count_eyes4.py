
"""After two judges: the finds both called a person become labels, for all versions alike, then both exams are counted again. Rules: RULES_EYES_4.md"""
import sys,os,json
NR=os.environ['NR']; FP=os.environ['FP']; OUT=os.environ['OUT']; os.makedirs(OUT,exist_ok=True); import numpy as np
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n'))
key=json.load(open(NR+'/results/sheet3_key.json')); ans=json.load(open(NR+'/results/sheet3_answers.json')); YES=[key[i-1] for i in ans['person'] if key[i-1][2]=='find']; k4=json.load(open(NR+'/results/sheet4_key.json')); a4=json.load(open(NR+'/results/sheet4_answers.json')); P4={(k4[i-1][0],tuple(round(v,1) for v in k4[i-1][1])) for i in a4['person']}; YES=[q for q in YES if (q[0],tuple(round(v,1) for v in q[1])) in P4]; print('both say person:',len(YES)); SEEN=[q for q in key if q[2]=='find']
src=open(NR+'/rides_count.py').read(); head=src.rsplit('\n',2)[0] if src.endswith('\n') else src.rsplit('\n',1)[0]
os.environ['RES']=NR+'/results'; sys.path[:0]=[NR,FP]; __file__=NR+'/rides_count.py'; exec(head); import teach_far as TF
def add(mod):
    old=mod.traffic
    def f():
        Z,Q=old(); E={}
        for k,b,_ in YES: E.setdefault(k,[]).append((2,b))
        return Z,[(w,s,d,k,[*G,*E.get(k,[])]) for w,s,d,k,G in Q]
    return old,f
FOUR=('old','all1','all2','med1'); THREE=('old','all2','med1')
A={n:rd(f'{NR}/results/look_{n}.jsonl') for n in FOUR}; BIG={n:rd(f'{FP}/results/look_{n}_1280.jsonl') for n in(*THREE,'fars')}; BR={n:rd(f'{FP}/results/big/rides/look_{n}.jsonl') for n in(*THREE,'fars')}
def mix(D,names,keys):
    global NAMES
    NAMES=names; return {k:join(D,k)[0] for k in keys}
TK=list(A['old']); MM0={'four':(mix(A,FOUR,TK),mix(S,FOUR,KEYS)),'three1280':(mix(BIG,THREE,TK),mix(BR,THREE,KEYS)),'old':(A['old'],S['old']),'fars1280':(BIG['fars'],BR['fars'])}
s=src[src.index('def count():'):src.rindex('\n    a,b=O[')]; i,j=s.index('N={n:rd('),s.index('O={}; need'); s=s[:i]+'M=MM; '+s[j:]+'\n    return O'
NAMES=FOUR; MM=MM0; exec(s); allr={}
Q=T.traffic()[1]
for when in('labels as they came','after the eye test'):
    print('\n=====',when)
    if when!='labels as they came': T.traffic=add(T)[1]; TF.traffic=add(TF)[1]; Q=T.traffic()[1]
    for n,(X,_) in MM.items():
        L=[]
        for _,sq,_,k,G in Q:
            K=[]
            for q,*b in sorted(X[k],reverse=True):
                if any(T.iou(b,a)>.5 for a in K): continue
                K.append(b)
                if not any(T.iou(b,g)>.1 or T.on(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]) for _,g in G): L.append((q,sq,k,b))
        L.sort(key=lambda f:-f[0]); top=L[:19]; print('  ',n,'limit',round(top[18][0],3),'| of the 19 that set it: judged no or unsure',sum(any(k==a[0] and T.iou(b,a[1])>.3 for a in SEEN) for _,_,k,b in top),'never seen',sum(not any(k==a[0] and T.iou(b,a[1])>.3 for a in SEEN) for _,_,k,b in top))
    print('night rides'); R=count(); d=OUT+('/before' if when[0]=='l' else '/after'); os.makedirs(d,exist_ok=True)
    for n,(X,_) in MM.items():
        with open(f'{d}/look_{n}.jsonl','w') as o:
            for k,v in X.items(): o.write(json.dumps([k,v])+'\n')
    print('on foot'); TF.RES=d; TF.count(); J=json.load(open(d+'/far.json'))
    for n in J: print('  ',n,{v:list(J[n]['strict'][v]['by_recording'].values()) for v in('100','120')},J[n]['strict']['one_look'])
    json.dump(dict(rides=R,foot=J),open(OUT+f"/eyes4_{d.split('/')[-1]}.json",'w'),default=float)
