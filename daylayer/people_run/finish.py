"""checks the prepared pictures once more and writes files.json. usage: python finish.py <people_run folder>"""
import sys,os,json,zipfile,hashlib,numpy as np,cv2; H=sys.argv[1]; F={}
for n in('ulm','rwth','zut'):
    z=zipfile.ZipFile(f'{H}/in/{n}.zip'); assert z.testzip() is None; N=z.namelist(); im={x[7:-4] for x in N if x.startswith('images/')}; lb={x[7:-4] for x in N if x.startswith('labels/')}; assert im==lb and len(N)==2*len(im); c=0
    for k in im:
        for l in z.read(f'labels/{k}.txt').decode().split('\n'):
            if l: q=list(map(float,l.split())); assert q[0]==0 and len(q)==5 and all(0<=v<=1 for v in q[1:]) and q[3]>0 and q[4]>0,(k,l); c+=1
        a=cv2.imdecode(np.frombuffer(z.read(f'images/{k}.jpg'),np.uint8),0); assert a is not None and a.shape[0]>=240 and a.std()>.5,k
    print(n,'pictures',len(im),'people',c,'all fine')
q=json.load(open(H+'/in/parts.json')); U={x[11:30] for x in zipfile.ZipFile(H+'/in/ulm.zip').namelist() if x.startswith('images/')}; assert not U&{k[:19] for k in q['watch']},'watch recording in the teaching'; print('recordings taught',len(U))
for n in('in/ulm.zip','in/rwth.zip','in/zut.zip','in/parts.json','start.pt','fog.py','teach_people.py'): F[n]=[os.path.getsize(f'{H}/{n}'),hashlib.sha256(open(f'{H}/{n}','rb').read()).hexdigest()]
json.dump(F,open(H+'/files.json','w'),indent=1); print('files.json written')
