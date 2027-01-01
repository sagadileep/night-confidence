
import os,sys,json; exec(open('eyes/alarms_look.py').read().split("if __name__=='__main__':")[0])
t=.0892; n=lambda k,d:f'image_{int(k[6:-4])+d:08d}.png'
def near(a,b): h=b[3]-b[1]; return abs((a[0]+a[2]-b[0]-b[2])/2)<1.5*h+15 and abs((a[1]+a[3]-b[1]-b[3])/2)<.5*h+8 and .6<(a[3]-a[1])/h<1.67
V={k:[(q,b,kind(k,b)) for q,*b in ALL[k] if q>=t] for k in ALL}; c=collections.Counter(x[2].split(',')[0] for v in V.values() for x in v); print('finds over the limit',dict(c)); print('true share of all finds without "maybe": %.2f%%'%(100*(c['person']+c['rider/bike'])/(c['person']+c['rider/bike']+c['false'])))
F=[(SQ[k],k,round(q,3),[round(z) for z in b],kd) for k,v in V.items() for q,b,kd in v if kd.startswith('false')]; print('false finds',len(F),'in pictures',len({f[1] for f in F}),'by drive',collections.Counter(f[0] for f in F)); [print('  ',f) for f in F]
pairs=[(k,b,x) for k,v in V.items() for q,b,kd in v if kd.startswith('false') for q2,x,kd2 in V.get(n(k,1),[]) if SQ[k]==SQ[n(k,1)] and kd2.startswith('false') and near(x,b)]
print('false in two pictures in a row, same place:',len(pairs),pairs)
may=[(k,b) for k,v in V.items() for q,b,kd in v if kd=='maybe']; print('maybe',len(may),'two in a row',sum(any(near(x,b) for q2,x,kd2 in V.get(n(k,1),[]) if kd2=='maybe') for k,b in may))
per=[any(near(x,b) for q2,x,_ in V.get(n(k,1),[])) for k,v in V.items() if SQ.get(n(k,1))==SQ[k] for q,b,kd in v if kd in('person','rider/bike')]; print('people again in the next picture: %.0f%% of'%(100*np.mean(per)),len(per))
