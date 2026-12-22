"""Scores a set of drives. python exam.py practice|exam ROOT   (ROOT holds pandaset/<drive>/annotations and camera positions)"""
import sys,os,json,warnings,memlive as M,memory3 as N;warnings.filterwarnings('ignore')
which,root=sys.argv[1:3];O=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results/memlive1');fs=sorted(f[:3] for f in os.listdir(O+'/drives'));ex=[x for x in fs[1::2] if x!='063'];S=ex if which=='exam' else sorted(set(fs)-set(ex))
assert len(fs)==103 and len(ex)==50
out={}
for name,follow in(('final memory',N.follow()),('memory of the film',None)):
    r=M.score(O,root,S,follow);out[name]=s=M.summary(r);M.show(f'{which.upper()} drives, {name}',s)
    if follow:
        sp=lambda lo,hi:(lambda r,e:e['speed'] is not None and lo<=e['speed']<hi)
        out['parts']={k:M.summary(r,also=f)['main: left the picture'] for k,f in(('dark',lambda r,e:r['night']),('day',lambda r,e:not r['night']),('standing (< 0.3 m/s)',sp(0,.3)),('walking (0.3-2.5 m/s)',sp(.3,2.5)),('faster',sp(2.5,99)),('without the biggest drive',lambda r,e,b=max(r,key=lambda x:len(x['events']))['seq']:r['seq']!=b))}
        for k,v in out['parts'].items():
            h=v['1.0'];print(f"  {k}: "+(f"{h['n']} people, {h['drives']} drives, memory {h['mem'][0]:.2f}, last {h['last'][0]:.2f}, straight {h['straight'][0]:.2f}, inside {100*h['inside'][0]:.0f}%" if 'mem' in h else f"only {h['n']} people"))
        out['events']=[{k:e[k] for k in('seq','label','n','dist','speed','deleted','nearest','unsafe','h')} for x in r for e in x['events']]
h=out['final memory']['main: left the picture']['1.0'];a,b,c=h['mem_minus_last'][2]<0,h['mem_minus_straight'][2]<.10,h['inside'][0]>=.9
out['verdict']=dict(closer_than_last_place=a,not_worse_than_straight_on=b,inside_area_90=c,passed=a and b and c);print('\ndifference to straight on after 1 s',h['mem_minus_straight'],'\nVERDICT',out['verdict'])
json.dump(out,open(f'{O}/{which}.json','w'),indent=1)
