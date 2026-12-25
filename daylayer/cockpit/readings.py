"""real readings of every sensor for the all-in-one film. The wiper moves every 4 s per camera (virtual)."""
import sys,os,json,pickle
W='/home/claude/night-confidence/daylayer/wiper';sys.path.insert(0,W);sys.argv=['x','/home/claude/ds','/home/claude/jn','/home/claude/ne','/home/claude/ne/blade.json']
import test as Q;from test import *
FD=['Light_Rain/2025_07_16_20_56_54','Light_Snow/2025_02_12_04_41_57','Light_Snow/2025_02_12_05_13_16','Clear/2025_06_27_02_37_22']
Q.CL={n:[(world(n,None,0,False)[0],set())] for n in ALLD};Q.CV={e:{n:[covered(n,e,st) for st in(1,6,11,16)] for n in OLD} for e in 'CH'};print('ready',flush=True)
Q.mod={}
m=learn(OLD)
for n in FD:Q.mod[n]=m if n in SNOW else learn([o for o in OLD if o!=n])
Q.EVERY=40;o={}
for n in FD:
    d=D[n];O,bl=world(n,'blade',0,True);P=strength(d,Q.mod[n],O,True);M=memory(d,O,P);E=Bridge(d);fr=[]
    for k in range(d.n):
        C=M[k];q=second(d,Q.mod[n],O[k],C,True);al=[x for x in pick(q,C) if x[0]>0];E.step(k,al,k in bl,O[k]);pl=E.places(k) if k in bl else [];L=[]
        for x in al:
            c=min(zip(q,C),key=lambda t:abs(t[0]-x[0])+sum(abs(a-b) for a,b in zip(t[1]['b'],x[2:6])))[1];R=O[k]['R'];b=c['b'];z=c['z'];h=b[3]-b[1];e=5.3;s=(R['u']>b[0]-e)&(R['u']<b[2]+e)&(R['v']>b[1]-.3*h-e)&(R['v']<b[3]+.2*h+e)&(R['z']>z*.7)&(R['z']<z*1.35);mv=s&(abs(R['res'])>.4)
            L.append(dict(b=x[2:6],s=float(x[0]),old=c.get('old',0.),rain=c.get('rain',0.),cam=c.get('cam',0.),echo=int(s.sum()),move=float(np.median(R['res'][mv])) if mv.any() else None,rz=x[6],ghost='ghost' in c,mem=float(c['mem']),age=int(c['age'])))
        fr.append(dict(al=L,pl=[p[2:6] for p in pl],th=O[k]['th'],ca=O[k]['ca'],ego=O[k]['R']['ego']))
    o[n]=fr;print(n,sum(len(f['al']) for f in fr),'ego',[round(f['ego']*3.6) for f in fr[::20]],flush=True)
pickle.dump(o,open('/home/claude/jn/readings.pkl','wb'))
