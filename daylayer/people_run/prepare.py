"""teaching pictures for the people run, made on the processor before the run starts. Everything stays on the laptop.
ulm: the 70 % teaching recordings of 25 December (clear nights), labels moved onto the person by the finds of the detectors (next_car/teach.py). The other 30 % are the watch part, never taught.
rwth: walkers and riders of the RWTH roadside set, parts xt_A and xt_B1 (xt_B2 stays closed). zut: the two Hamburg drives (Berlin stays an exam).
usage: python prepare.py <NightConfidence folder> <out folder> ulm|rwth|zut|sheet"""
import sys,os,re,glob,json,zipfile,collections; S,O,WHAT=sys.argv[1:4]; sys.argv=['x']; sys.path[:0]=[S+'/next_car/test',S+'/next_car/teacher',os.path.dirname(os.path.abspath(__file__))]
import numpy as np,cv2; cv2.setNumThreads(1); g=np.random.default_rng(30)
def write(name,R):
    """zip of pictures and labels: people only (class 0)"""
    f=f'{O}/{name}.zip'; n=c=0; H=[]
    with zipfile.ZipFile(f+'.part','w',zipfile.ZIP_STORED) as z:
        for k,im,B in R:
            h,w=im.shape[:2]; L=[]
            for b in B:
                b=[min(max(b[0],0),w),min(max(b[1],0),h),min(max(b[2],0),w),min(max(b[3],0),h)]
                if b[2]-b[0]<2 or b[3]-b[1]<5: continue
                L.append(f'0 {(b[0]+b[2])/2/w:.6f} {(b[1]+b[3])/2/h:.6f} {(b[2]-b[0])/w:.6f} {(b[3]-b[1])/h:.6f}'); H.append((b[3]-b[1])*960/w)
            z.writestr(f'images/{name}_{k}.jpg',cv2.imencode('.jpg',im,[1,96])[1].tobytes()); z.writestr(f'labels/{name}_{k}.txt','\n'.join(L)); n+=1; c+=len(L)
    os.replace(f+'.part',f); H=np.array(H); print(name,'pictures',n,'people',c,'height inside the detector 10/25/50/75/90 %',np.percentile(H,[10,25,50,75,90]).round().tolist(),'MB',round(os.path.getsize(f)/1e6))
def ulm():
    import teach as t; from fog import Data,Geometry; T=f'{O}/tmp'
    A=Data(S+'/next_car/fog_night',S+'/next_car/found',S+'/next_car/test'); G=Geometry(*json.load(open(S+'/next_car/found/lens.json'))); TK,BK=t.split(A); q=json.load(open(S+'/next_car/teach/split.json')); assert TK==q['teach'] and BK==q['back'],'the parts are not those of 25 December'
    assert not {k[:19] for k in TK}&{k[:19] for k in A.keys if k not in set(TK)},'a recording is in two parts'
    d=t.build(A,G,TK,lambda k:A.D['new'][k]+[[p*.8,*b] for p,*b in A.D['old'][k]+A.D['rain'][k]],T,'ulm')
    def R():
        for k in TK:
            im=cv2.imread(f'{d}/images/{k}.png',0); h,w=im.shape; yield k,im,[[(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h] for _,x,y,a,b in (map(float,l.split()) for l in open(f'{d}/labels/{k}.txt') if l.strip())]
    write('ulm',R()); json.dump(dict(teach=TK,watch=BK),open(O+'/parts.json','w')); print('watch pictures',len(BK),'recordings',len({k[:19] for k in BK}))
def rwth():
    P=('Fussgaenger','person','pedestrian','Fahrradfahrer','Rollerfahrer','E-Scooter','Motorrad'); L=[]
    for f in sorted(glob.glob(S+'/road_data/rwth_roadside/*.zip')):
        z=zipfile.ZipFile(f); N=set(z.namelist())
        for n in sorted(N):
            if not n.endswith('.png') or '/xt_B2/' in n or n[:-3]+'xml' not in N: continue
            x=z.read(n[:-3]+'xml').decode('utf8','ignore'); B=[]; other=0
            for o in re.findall(r'<object>.*?</object>',x,re.S):
                k=re.search('<name>([^<]*)',o)[1]; b=[float(re.search(f'<{t}>([^<]*)',o)[1]) for t in('xmin','ymin','xmax','ymax')]
                if k in P: B.append(b)
            if '/xt_B1/' in n and re.search('<name>(bic|motor)',x): continue      # there a rider is only named as his bike: it would teach that nobody is there
            L.append((z,n,B))
    man=[q for q in L if q[2]]; no=[q for q in L if not q[2]]; print('with people',len(man),'without',len(no)); man=man[::max(round(len(man)/2300),1)]; no=[no[int(i)] for i in np.linspace(0,len(no)-1,300)]
    def R():
        for z,n,B in man+no: yield os.path.basename(n)[:-4],cv2.imdecode(np.frombuffer(z.read(n),np.uint8),0),B
    write('rwth',R()); print(collections.Counter(re.search(r'(xT\w+?_loc\d+)',q[1])[1] for q in man))
def zut():
    z=zipfile.ZipFile(S+'/zut_train.zip'); N=z.namelist(); L=[]
    for n in N:
        if n.endswith('.txt') and n.startswith('train/'): L.append((n,[list(map(float,l.split())) for l in z.read(n).decode().split('\n') if l.strip()]))
    man=[q for q in L if any(b[0]==0 for b in q[1])]; no=[q for q in L if not any(b[0]==0 for b in q[1])]; no=[no[int(i)] for i in np.linspace(0,len(no)-1,200)]
    def R():
        for n,B in man+no:
            im=cv2.imdecode(np.frombuffer(z.read(n[:-3]+'jpg'),np.uint8),0); h,w=im.shape; yield re.sub(r'\W+','_',n[6:-4]),im,[[(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h] for c,x,y,a,b in B if c==0]
    write('zut',R())
def sheet():
    """a look at the labels, only on the laptop"""
    for name in('rwth','zut','ulm'):
        z=zipfile.ZipFile(f'{O}/{name}.zip'); n=[x for x in z.namelist() if x.endswith('.txt') and z.read(x)]; T=[]
        for x in [n[int(i)] for i in np.linspace(3,len(n)-4,12)]:
            im=cv2.resize(cv2.imdecode(np.frombuffer(z.read(x.replace('labels','images')[:-3]+'jpg'),np.uint8),1),(640,480))
            for l in z.read(x).decode().split('\n'): _,a,b,w,h=map(float,l.split()); cv2.rectangle(im,(int((a-w/2)*640)-2,int((b-h/2)*480)-2),(int((a+w/2)*640)+2,int((b+h/2)*480)+2),(0,220,255),1)
            T.append(im)
        cv2.imwrite(f'{O}/look_{name}.jpg',np.vstack([np.hstack(T[i:i+4]) for i in(0,4,8)]),[1,80])
globals()[WHAT]()
