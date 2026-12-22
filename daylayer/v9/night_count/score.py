import json,sys,numpy as np;sys.path.insert(0,'/home/claude/th');from lb import load
D={k:v for k,v in json.load(open('det.json')).items() if '2025_04_01_15_38_05' not in k};M=json.load(open('/home/claude/th/meta.json'));KY='cbt';SC=dict(c=1,b=1,t=2)
def iou(a,b):i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
G=[];FA={k:[] for k in KY};LB={}
for key,r in D.items():
    s,k=key.rsplit('/',1);L=LB.setdefault(s,load(f'/home/claude/th/raw/{s}/label.pkl')['info']);a=L[int(k)]['annos'];gt=[]
    for j,(n,g,br,bt) in enumerate(zip(a['name'],a['gt_boxes_livox'],a['gt_boxes_rgb'],a['gt_boxes_thermal'])):
        if str(n) not in('Pedestrian','Bike'):continue
        bx=[[b[0],b[1],b[0]+b[2],b[1]+b[3]] for b in(br,bt)];d=float(np.hypot(g[0],g[1]));ins=bx[0][0]>=-2 and bx[0][2]<=1922 and bx[0][1]>=-2 and bx[0][3]<=1202 and bx[1][0]>=-1 and bx[1][2]<=481 and bx[1][1]>=-1 and bx[1][3]<=385;gt.append((d,ins and d<=60,bx,str(n)))
    row=[dict(s=s,d=g[0],lum=M[s]['b'],n=g[3]) for g in gt]
    for q in KY:
        dt=sorted([x for x in r[q]],key=lambda x:-x[0]);bs=[[v/SC[q] for v in x[2:]] for x in dt];used=set();v=1 if q=='t' else 0;hit=[False]*len(dt)
        for i,g in enumerate(gt):row[i][q]=0.
        C=sorted(((iou(b,g[2][v]),x[0],i,j) for i,g in enumerate(gt) for j,(x,b) in enumerate(zip(dt,bs))),key=lambda t:-t[1]);ug=set()
        for o,c,i,j in C:
            if o>=.3 and i not in ug and j not in used:ug.add(i);used.add(j);row[i][q]=c
        # a detection that touches a labelled person or a second box on him is not a false alarm; one box per rider
        for j,(x,b) in enumerate(zip(dt,bs)):
            if j in used or any(iou(b,g[2][v])>.1 for g in gt) or any(iou(b,bs[m])>.3 and dt[m][0]>=x[0] and m!=j for m in range(len(dt)) if m<j):continue
            FA[q].append(x[0])
    G+=[w for w,g in zip(row,gt) if g[1]]
N=len(D);TH={q:max(.03,sorted(FA[q],reverse=True)[int(.1*N)] if len(FA[q])>.1*N else .03) for q in KY};print(N,'pictures',len(G),'people',len({g['s'] for g in G}),'drives, thresholds',TH,'false per picture at .25',{q:round(sum(f>=.25 for f in FA[q])/N,2) for q in KY})
T5={q:sorted(FA[q],reverse=True)[int(.05*N)] for q in KY}
for g in G:g['e']=1. if g['b']>T5['b'] or g['t']>T5['t'] else 0.
TH['e']=.5;KY='cbte';print('together: thresholds',T5)
rng=np.random.default_rng(0);S=sorted({g['s'] for g in G})
def rec(g,q,t):return float(np.mean([x[q]>t for x in g])) if g else float('nan')
def ci(f,q,t):
    B=[]
    for _ in range(2000):
        z=[x for s in rng.choice(S,len(S)) for x in by[s] if f(x)]
        if z:B.append(rec(z,q,t))
    return np.percentile(B,[2.5,97.5]).round(2).tolist()
by={s:[g for g in G if g['s']==s] for s in S};OUT=dict(groups=[])
for nm,f in(('All, up to 60 m',lambda x:True),('Up to 15 m',lambda x:x['d']<15),('15 to 30 m',lambda x:15<=x['d']<30),('30 to 60 m',lambda x:x['d']>=30),('Very dark drives',lambda x:x['lum']<15),('Dry nights',lambda x:x['s'].startswith('Clear')),('Rain',lambda x:not x['s'].startswith('Clear')),('Pedestrians only',lambda x:x['n']=='Pedestrian')):
    g=[x for x in G if f(x)];print(nm,len(g),'|',{q:(round(rec(g,q,TH[q]),2),ci(f,q,TH[q])) for q in KY},'| at .25',{q:round(rec(g,q,.25),2) for q in 'cbt'});OUT['groups'].append((nm,nm));OUT[nm]=dict(n=len(g),**{q:rec(g,q,TH[q]) for q in KY},ci={q:ci(f,q,TH[q]) for q in KY})
for s in S:print(s,round(M[s]['b']),len(by[s]),{q:round(rec(by[s],q,TH[q]),2) for q in KY})
json.dump(OUT,open('res.json','w'),indent=1)
