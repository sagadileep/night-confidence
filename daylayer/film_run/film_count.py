
"""Counts when the light comes on in the three night films, by RULES.md. No labels: writes the places for the eye test."""
import os,sys,json,math,collections; import numpy as np,cv2
FR=os.environ['FR']; NR=FR+'/../night_run'; sys.path.insert(0,NR); import teach_night as T
src=open(NR+'/rides_count.py').read(); lo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99))); exec(src[src.index('def slim'):src.index('S={n:rd(')])
NAMES=('old','all2','med1'); LIM,WEAK,STEP,HOLD=.0892,.02,10,30; B=.341; SEQ=(59,129,213)
rd=lambda f:dict(json.loads(l) for l in open(f) if l.endswith('\n')); D={n:rd(f'{FR}/results/film_{n}.jsonl') for n in NAMES}; J={}
for k in D['old']:
    K=[]
    for q,*b in sorted(join(D,k)[0],reverse=True):
        if not any(T.iou(b,a[1:])>.5 for a in K): K.append([q,*b])
    J[k]=K
CAL={int(s):v for s,v in json.load(open(FR+'/results/stereo.json')).items()}
def ray(s,c,x,y):
    K=np.array(CAL[s][f'K{c}']); v=np.array([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],1.])
    if c==2: v=v@cv2.Rodrigues(np.array(CAL[s]['turn']))[0]; v=v/v[2]
    return v[0]*805,v[1]*805
def size(s,i,b):
    """all real heights the find can have, from the fitting finds in the right camera: [(low, middle, high, metres away)]"""
    x,y=ray(s,1,(b[0]+b[2])/2,(b[1]+b[3])/2); h=b[3]-b[1]; O=[]
    for q,*r in J[f'{s}/2/{i:04d}']:
        u,v=ray(s,2,(r[0]+r[2])/2,(r[1]+r[3])/2); hr=r[3]-r[1]; d=x-u-CAL[s]['zero']
        if abs(v-y)<.25*h+3 and .7<hr/h<1.43 and -1.5<d<120: O.append((h*B/max(d+1,.3),h*B/max(d,.3),h*B/max(d-1,.05),805*B/max(d,.3),abs(math.log(hr/h))+abs(v-y)/h,q))
    return sorted(O,key=lambda o:o[4])
def objects_to(s,i,b): O=size(s,i,b); return bool(O) and all(o[2]<1. or o[0]>2.5 for o in O)
def near(a,b): h=b[3]-b[1]; return abs((a[0]+a[2]-b[0]-b[2])/2)<1.5*h+15 and abs((a[1]+a[3]-b[1]-b[3])/2)<.5*h+8 and .6<(a[3]-a[1])/h<1.67
def lights(s,phase,check):
    """every time the light comes on: the looks it is on, as (picture, box or None)"""
    on=[]; done=[]; last=[]
    for i in range(1+phase,1801,STEP):
        F=J[f'{s}/1/{i:04d}']; used=set(); keep=[]
        for L in on:
            C=[(j,f) for j,f in enumerate(F) if j not in used and near(f[1:],L['box'])]
            if C: j,f=max(C,key=lambda c:c[1][0]-.01*abs(c[1][1]-L['box'][0])); used.add(j); L['box']=f[1:]; L['seen']=i; L['looks'].append((i,f[1:],f[0])); keep.append(L)
            elif i-L['seen']<=HOLD: L['looks'].append((i,None,0)); keep.append(L)
            else: done.append(L)
        on=keep; now=[]
        for j,f in enumerate(F):
            if j in used or f[0]<LIM or (check and objects_to(s,i,f[1:])): continue
            p=[l for l in last if near(f[1:],l[1:])]
            if p: on.append(dict(s=s,start=i,box=f[1:],seen=i,looks=[(i,f[1:],f[0])],first=max(p)))
            else: now.append(f)
        last=now
    return done+on
if __name__=='__main__':
    for check in(0,1):
        for s in SEQ:
            A=[lights(s,p,check) for p in range(STEP)]; n=[len(a) for a in A]; print('film',s,'size check' if check else 'no check','| times the light comes on, ten counts',n)
    for s in SEQ:
        V=[(f[0],o) for i in range(1,1801,5) for f in J[f'{s}/1/{i:04d}'] if f[0]>.5 for o in size(s,i,f[1:])[:1]]; H=np.array([v[1][1] for v in V]); Zm=np.array([v[1][3] for v in V]); print('film',s,'sure finds with a partner',len(V),'height m 5,25,50,75,95 %',np.round(np.percentile(H,[5,25,50,75,95]),2),'| by distance <15, 15-30, 30-60, >60 m, middle height',[round(float(np.median(H[(Zm>=a)&(Zm<b)])),2) if ((Zm>=a)&(Zm<b)).sum()>5 else None for a,b in((0,15),(15,30),(30,60),(60,999))])
