"""teaching pictures from ALL Ulm nights (clear, fog, snow), except the watch part. Labels moved onto the person by finds of detectors, as on 25 December. Stays on the laptop.
usage: python prepare_all.py <NightConfidence folder> <part> <of>"""
import sys,os,json,zipfile,collections; S,I,N=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); O=S+'/night_run/in'; sys.argv=['x']; sys.path[:0]=[S+'/next_car/test',S+'/next_car/teacher']
import numpy as np,cv2; cv2.setNumThreads(1); import teach as t; from fog import Data,Geometry
A=Data(S+'/next_car/fog_night',S+'/next_car/found',S+'/next_car/test'); G=Geometry(*json.load(open(S+'/next_car/found/lens.json'))); q=json.load(open(S+'/people_run/in/parts.json')); W={k[:19] for k in q['watch']}
M={n:dict(json.loads(l) for l in open(f'{S}/people_run/results/finds_{n}.jsonl') if l.endswith('\n')) for n in('own1','own2','mix1','mix2')}
K=[k for k in A.keys if k[:19] not in W and k in A.D['new'] and k in A.D['old'] and k in A.D['rain']]; K=[k for i,k in enumerate(K) if i%N==I]; f=f'{O}/ulm_{I}.zip'
if os.path.exists(f): sys.exit()
def det(k): return [x for x in A.D['new'][k]]+[y for n in M for y in M[n].get(k,[])]+[[p*.8,*b] for p,*b in A.D['old'][k]+A.D['rain'][k]]
import tempfile,shutil; T=tempfile.mkdtemp(); C=collections.Counter(); Hh=[]
with zipfile.ZipFile(f+'.part','w',zipfile.ZIP_STORED) as z:
    for a in range(0,len(K),50):
        d=t.build(A,G,K[a:a+50],det,T,'u'); s=json.load(open(d+'/counts.json')); C.update(s)
        for k in K[a:a+50]:
            im=cv2.imread(f'{d}/images/{k}.png',0); l=open(f'{d}/labels/{k}.txt').read(); z.writestr(f'images/ulm_{k}.jpg',cv2.imencode('.jpg',im,[1,96])[1].tobytes()); z.writestr(f'labels/ulm_{k}.txt',l); C[A.when[k]]+=1; Hh+=[float(r.split()[4])*480*1.5 for r in l.split('\n') if r]
        shutil.rmtree(d); print(I,a,len(K),flush=True)
os.replace(f+'.part',f); json.dump(dict(C,pictures=len(K),height=np.percentile(Hh,[10,25,50,75,90]).round().tolist()),open(f'{O}/ulm_{I}.json','w'))
