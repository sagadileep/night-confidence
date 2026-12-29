"""second step: which way of looking and which strength? All pictures of the first two steps. usage: python choose.py folder"""
import sys,json,glob,numpy as np; F=sys.argv[1]; L=lambda p: np.log(np.clip(p,.02,.98)/(1-np.clip(p,.02,.98)))
def load(n):
    A,B=[{tuple(r['id']):r for f in glob.glob(f'{F}/{q}{n}_*.jsonl') for l in open(f) if l.endswith('\n') for r in [json.loads(l)] if not r.get('out')} for q in('','mid_')]; K=sorted(set(A)&set(B)); return [dict(A[k],mid31=B[k]['mid31']) for k in K]
WAYS={'whole sharp picture':lambda n,s,m:L(s),'middle only':lambda n,s,m:L(m),'best of both looks':lambda n,s,m:np.maximum(L(s),L(m)),**{f'average of both looks ({w})':(lambda w:lambda n,s,m:w*L(s)+(1-w)*L(m))(w) for w in(.35,.5,.65)}}
if __name__=='__main__':
    out=[]
    for d in('now','mix'):
        R=load(d); z=np.array([r['id'][1] if r['id'][0]=='far' else 0 for r in R]); C=[np.array([r[c] for r in R]) for c in('now','sharp23','mid31')]; h=np.array([r['half'] for r in R]); f=np.isin(z,(40,50,60,75)); e=z==0; print(d,'roads',e.sum(),'animals 40-75 m',f.sum())
        for n,w in WAYS.items():
            v=w(*C); o=[]
            for lim in(1.,2.,2.5):
                t=np.sort(v[e])[::-1][int(lim/100*e.sum())]; o.append(f'{lim}: {np.mean(v[f]>t)*100:.0f}% (p={1/(1+np.exp(-t)):.2f}) '+'/'.join(f'{np.mean(v[z==q]>t)*100:.0f}' for q in(20,30,40,50,60,75,90,110,140)))
            # honest: strength from one half, result on the other, both ways round
            x=[]
            for a in(0,1): t=np.sort(v[e&(h==a)])[::-1][int(.02*(e&(h==a)).sum())]; x.append((np.mean(v[f&(h!=a)]>t)*100,np.mean(v[e&(h!=a)]>t)*100))
            print(f'  {n:28s}',' | '.join(o),'| other half:',' '.join(f'{p:.0f}%/{q:.1f}' for p,q in x)); out.append((np.mean([p for p,q in x]),d,n))
    print(max(out))
