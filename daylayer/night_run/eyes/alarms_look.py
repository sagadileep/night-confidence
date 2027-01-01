
import sys,os,json,collections,numpy as np
NR=os.environ['NR']; FP=os.environ['FP']; sys.path.insert(0,NR); import teach_night as T
src=open(NR+'/rides_count.py').read(); exec(src[src.index('def slim'):src.index('S={n:rd(')].replace('def slim','import math\nlo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))\ndef slim'))
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n')); NAMES=('old','all2','med1'); BIG={n:rd(f'{FP}/results/look_{n}_1280.jsonl') for n in NAMES}
k3,k4=[json.load(open(NR+f'/results/sheet{i}_key.json')) for i in(3,4)]; a3,a4=[json.load(open(NR+f'/results/sheet{i}_answers.json')) for i in(3,4)]
rb=lambda q:(q[0],tuple(round(v,1) for v in q[1])); W=[{rb(k[i-1]):a for a,L in A.items() for i in L if k[i-1][2]=='find'} for k,A in((k3,a3),(k4,a4))]
YES=collections.defaultdict(list); MAY=collections.defaultdict(list); NO=collections.defaultdict(list)
for q in W[0]:
    v=(W[0][q],W[1][q]); (YES if v==('person','person') else NO if 'person' not in v else MAY)[q[0]].append(list(q[1]))
Q=T.traffic()[1]; G={k:g for _,_,_,k,g in Q}; SQ={k:s for _,s,_,k,_ in Q}
def finds(k,t):
    K=[]
    for q,*b in sorted(join(BIG,k)[0],reverse=True):
        if q<t: break
        if not any(T.iou(b,a[1:])>.5 for a in K): K.append([q,*b])
    return K
ALL={k:finds(k,.02) for k in G}
def kind(k,b):
    if any(T.iou(b,g)>.3 for g in YES[k]): return 'person'
    for c,g in G[k]:
        if T.iou(b,g)>.1 or T.on(b,g) or (g[0]<=(b[0]+b[2])/2<=g[2] and g[1]<=(b[1]+b[3])/2<=g[3]): return 'person' if c==2 else 'rider/bike' 
    if any(T.iou(b,g)>.3 for g in MAY[k]): return 'maybe'
    return 'false, both no' if any(T.iou(b,g)>.3 for g in NO[k]) else 'false'
if __name__=='__main__':
    DEV=(4,12)
    for s in DEV:                                             # horizon of the drive from its labelled people
        v=[(g[3]-g[1],g[3]) for k in G if SQ[k]==s for c,g in G[k] if c==2 and g[1]>3 and g[3]<474 and g[3]-g[1]>=10]; h,f=np.array(v).T; k_=np.ones(len(h),bool)
        for _ in range(15): r,c=np.polyfit(h[k_],f[k_],1); e=f-(c+r*h); k_=abs(e)<3*np.median(abs(e[k_]))+1
        print('drive',s,'people',len(h),'horizon %.0f r %.2f'%(c,r),'head minus horizon 1,5,50,95,99%',np.round(np.percentile(f-h-c,[1,5,50,95,99])),'mean head by pictures')
    n=lambda k,d:f'image_{int(k[6:-4])+d:08d}.png'
    def partner(k,b,d):
        h=b[3]-b[1]; C=[x for x in ALL.get(n(k,d),[]) if SQ.get(n(k,d))==SQ[k] and abs((x[1]+x[3]-b[0]-b[2])/2)<1.5*h+15 and abs((x[2]+x[4]-b[1]-b[3])/2)<.5*h+8 and .6<(x[4]-x[2])/h<1.67]
        return round(max((x[0] for x in C),default=0),2)
    C=collections.defaultdict(list)
    for k in G:
        if SQ[k] in DEV:
            for q,*b in ALL[k]:
                if q>=.06: C[kind(k,b)].append((q,SQ[k],int(k[6:-4]),*[round(v) for v in b],round((b[2]-b[0])/(b[3]-b[1]),2),partner(k,b,-1),partner(k,b,1)))
    for t,v in C.items():
        a=np.array([x[3:] for x in v],float); q=np.array([x[0] for x in v]); print('\n',t,len(v),'| over .089:',(q>.089).sum(),'| head y 5,50,95',np.percentile(a[:,1],[5,50,95]),'| height',np.percentile(a[:,3]-a[:,1],[5,50,95]),'| w/h',np.percentile(a[:,4],[1,5,50,95]),'| seen before or after >.06: %.2f'%np.mean((a[:,5]>.06)|(a[:,6]>.06)),'before %.2f'%np.mean(a[:,5]>.06))
        if t.startswith('false') or t=='maybe':
            for x in sorted(v,reverse=True)[:40]: print('   ',x)
