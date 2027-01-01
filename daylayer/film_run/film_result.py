
"""The films after both judges, by RULES.md"""
import os,json,collections; exec(open('film_count.py').read().split("if __name__=='__main__':")[0])
V={}; KEY={}
for w in('Dileep','friend'):
    K=json.load(open(FR+f'/results/key_{w}.json')); A=json.load(open(FR+f'/results/answers_{w}.json')); c=collections.Counter(); V[w]={}
    for a,L in A.items():
        for i in L:
            p=K[i-1]; c[p['kind'],a]+=1
            if p['kind']=='light': k=(p['s'],p['i'],tuple(round(v) for v in p['where'][str(p['i'])])); assert k not in V[w]; V[w][k]=a; KEY[k]=p
    print(w,dict(c)); ok=c['known','person']>=12 and c['nothing','person']<=2; print('  passed',ok)
T2=collections.Counter((V['Dileep'][k],V['friend'][k]) for k in KEY); print('Dileep, friend',dict(T2))
def verdict(k): a=(V['Dileep'][k],V['friend'][k]); return 'person' if a==('person','person') else 'false' if 'person' not in a else 'unclear'
MEM={}
for k,p in KEY.items():
    for s,st,bx,ch in p['members']: MEM[s,st,tuple(bx),ch]=verdict(k)
ov=collections.Counter(verdict(k) for k in KEY); print('places',dict(ov)); assert len(KEY)==187 and set(V['Dileep'])==set(V['friend']); print('not a person for both:',[(k,V['Dileep'][k],V['friend'][k],len(KEY[k]['members'])) for k in KEY if verdict(k)=='false']); print('unclear:',[(k,V['Dileep'][k],V['friend'][k],len(KEY[k]['members'])) for k in KEY if verdict(k)=='unclear'])
R={}
for ch in(0,1):
    for s in SEQ:
        X=[collections.Counter(MEM[s,l['start'],tuple(round(v,1) for v in l['looks'][0][1]),ch] for l in lights(s,p,ch)) for p in range(STEP)]; R[s,ch]={v:float(np.mean([x[v] for x in X])) for v in('person','unclear','false')}; print('film',s,'check' if ch else 'no check','mean of ten counts',R[s,ch],'| false by count',[x['false'] for x in X])
for ch in(0,1): print('a minute',{v:round(sum(R[s,ch][v] for s in SEQ)/3,2) for v in('person','unclear','false')})
# what the size check does to people: compare the same count with and without it
lost=late=n=0
for s in SEQ:
    for p in range(STEP):
        A_,B_=lights(s,p,0),lights(s,p,1); on={(i) for i in()}
        for l in A_:
            if MEM[s,l['start'],tuple(round(v,1) for v in l['looks'][0][1]),0]!='person': continue
            n+=1; t=[m['start'] for m in B_ if any(i==j and bb and cc and T.iou(bb,cc)>.5 for i,bb,_ in l['looks'] for j,cc,_ in m['looks'])]
            if not t: lost+=1
            elif min(t)>l['start']: late+=1
print('people lights',n,'never with the size check',lost,'later',late)
# how steady: the person is followed picture by picture (30 a second, weak finds); how often is the light on at the looks
out=[]
for s in SEQ:
    F={i:J[f'{s}/1/{i:04d}'] for i in range(1,1801)}
    for p in range(STEP):
        for l in lights(s,p,0):
            if MEM[s,l['start'],tuple(round(v,1) for v in l['looks'][0][1]),0]!='person': continue
            last=l['looks'][0][1]; gap=0; pres=set(); i=l['start']; pres.add(i); box={i:last}
            while i<1800 and gap<=10:
                i+=1; C=[f for f in F[i] if T.iou(f[1:],last)>.3]
                if C: last=max(C,key=lambda f:T.iou(f[1:],last))[1:]; gap=0; pres.add(i); box[i]=last
                else: gap+=1
            end=max(pres); looks=[j for j in range(l['start'],end+1,STEP)]; on={j:b_ for j,b_,_ in l['looks']}
            out.append((s,len(looks),sum(j in on for j in looks),sum(on.get(j) is not None for j in looks)))
o=np.array(out); print('people lights',len(o),'looks',o[:,1].sum(),'light on %.1f %%'%(100*o[:,2].sum()/o[:,1].sum()),'found over the weak line %.1f %%'%(100*o[:,3].sum()/o[:,1].sum()),'share of people with at least 90 %% on: %.0f %%'%(100*np.mean(o[:,2]/o[:,1]>=.9)),'middle time followed %.1f s'%(np.median(o[:,1])/3)); print({s:round(100*o[o[:,0]==s][:,2].sum()/o[o[:,0]==s][:,1].sum(),1) for s in SEQ})
