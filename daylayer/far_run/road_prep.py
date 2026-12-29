"""the new roads (../road_data) -> one small file for the teaching: 480 x 384 grey pictures, the boxes of people and vehicles, and how large things are at each height of the picture.
Never opened here, it stays an exam: xt_B2 of the RWTH set. RIFIR is not used: its pictures are nearly black, the heat values were cut off. usage: python road_prep.py road_data out.npz set ..."""
import sys,os,re,glob,json,zipfile,collections,numpy as np,cv2
CACHE=os.environ.get('CACHE','/tmp/nc'); os.makedirs(CACHE,exist_ok=True); TMP='/tmp/nc'+os.environ.get('ME',''); os.makedirs(TMP,exist_ok=True); D,OUT=sys.argv[1:3]; WHICH=sys.argv[3:]; B_,N_,J_=[],[],[]; g=np.random.default_rng(29)
def names(d):
    Z={}
    for f in sorted(glob.glob(f'{D}/{d}/*.zip')):
        z=zipfile.ZipFile(f)
        for n in z.namelist(): Z[n]=z
    return Z
def keep(a,L,place,top,geo):
    """a: whole picture; the strip above 'top' is cut off"""
    h,w=a.shape; k=384/(h-top); W=round(w*k); x=int(g.integers(0,W-480+1)) if W>=480 else 0; a=cv2.resize(a[top:],(max(W,480),384),interpolation=cv2.INTER_AREA)[:,x:x+480]; q=[]
    for kind,b in L:
        b=[b[0]*k-x,(b[1]-top)*k,b[2]*k-x,(b[3]-top)*k]; b=[max(b[0],0),max(b[1],0),min(b[2],480),min(b[3],384)]
        if b[2]-b[0]>1 and b[3]-b[1]>1: q.append([kind,*[round(v,1) for v in b]])
    e=cv2.imencode('.jpg',a,[1,92])[1].ravel(); B_.append(e); N_.append(len(e)); J_.append([q,place,None if geo is None else [round(geo[0],5),round((geo[1]-top)*k,1)]])      # pixels a metre for every pixel below the line, the line
def line(S,tall):
    """things of the same height: h = tall * c * (foot - y0). Fitted so that single odd boxes do not count"""
    S=np.array(S,float); y,h=S[:,1],S[:,1]-S[:,0]; best=None
    for _ in range(400):
        i,j=g.integers(0,len(S),2)
        if abs(y[i]-y[j])<25: continue
        m=(h[i]-h[j])/(y[i]-y[j]); y0=y[i]-h[i]/m if m>.02 else None
        if y0 is None or not -400<y0<350: continue
        e=np.median(abs(h-m*(y-y0))/np.maximum(h,4))
        if best is None or e<best[0]: best=(e,m,y0)
    return None if best is None or best[0]>.35 else (best[1]/tall,best[2],best[0])
def film(Z,n):
    """a picture every four seconds. A damaged film shows garbled pictures: it is left out as a whole"""
    open(TMP+'/v','wb').write(Z[n].read(n)); T=[]; err=open(TMP+'/err','w+b'); old=os.dup(2); os.dup2(err.fileno(),2); c=cv2.VideoCapture(TMP+'/v'); k=0; step=int(round((c.get(5) or 30)*4)); want=int(c.get(7))
    while c.grab():
        if k%step==step//2:
            ok,a=c.retrieve()
            if ok: T.append(a[:,:,0].copy() if a.ndim==3 else a.copy())
        k+=1
    c.release(); os.dup2(old,2); os.close(old); return np.zeros((0,480,640),np.uint8) if os.path.getsize(TMP+'/err') or k<.9*want or not T else np.array(T)
def rwth():
    Z=names('rwth_roadside'); L=collections.defaultdict(list); G={}
    def boxes(n): x=Z[n[:-3]+'xml'].read(n[:-3]+'xml').decode(); return [(re.search('<name>([^<]*)',o)[1],[float(re.search(f'<{t}>([^<]*)',o)[1]) for t in('xmin','ymin','xmax','ymax')]) for o in re.findall(r'<object>.*?</object>',x,re.S)]
    for n in Z:
        if n.endswith('.png') and '/xt_B2/' not in n: L['/'.join(re.search(r'(xT\w+?)_(loc\d+)',n).groups())].append(n)
    for p,v in sorted(L.items()):
        man,car=[],[]
        for n in v[::3]:
            for k,b in boxes(n):
                if b[0]>4 and b[2]<636 and b[3]<476 and b[1]>24: (man if k in('Fussgaenger','person') else car if k in('PKW','car') else []).append((b[1],b[3]))
        f=line(man,1.7) if len(man)>=40 else None; f=f or (line(car,1.9) if len(car)>=40 else None); G[p]=f; print(p,len(v),'people',len(man),'cars',len(car),'line',f and [round(float(c),3) for c in f],flush=True)
        for n in sorted(v)[::4 if p.startswith('xTA') else 1]: keep(cv2.imdecode(np.frombuffer(Z[n].read(n),np.uint8),0),boxes(n),'rwth/'+p,36,G[p])
    print('RWTH pictures',len(J_),flush=True); n0=len(J_); films=[0,0]; TMP='/tmp/nc'+os.environ.get('ME',''); os.makedirs(TMP,exist_ok=True)
    for n in sorted(Z):
        if n.endswith(('.mp4','.mov')) and '/xt_B2/' not in n:
            c_=CACHE+'/'+os.path.basename(n)+'.npy'; p='/'.join(re.search(r'(xT\w+?)_(loc\d+)',n).groups()); films[0]+=1
            if not os.path.exists(c_): np.save(c_,film(Z,n))
            T=np.load(c_)
            if not len(T): films[1]+=1
            for a in T: keep(a,[],'rwthfilm/'+p,36,G.get(p))      # films have no boxes
    print('RWTH films',films[0],'damaged and left out',films[1],'pictures',len(J_)-n0,flush=True)
def rlivit():
    """three crossings. The pictures were bent to fit the normal camera and have black edges: only the middle"""
    Z=names('rlivit'); F=sorted(n for n in Z if '/thermal/' in n and n.endswith('.png')); n0=len(J_)
    for n in F[::4]:
        a=cv2.imdecode(np.frombuffer(Z[n].read(n),np.uint8),0)[45:625,335:1055]
        if (a<3).mean()<.02: keep(a,[],'rlivit/'+n.split('/')[-2],0,None)
    print('R-LiViT',len(J_)-n0,flush=True)
for w in WHICH: globals()[w]()
np.savez(OUT+'.part.npz',b=np.concatenate(B_),n=np.array(N_),J=json.dumps(J_)); os.replace(OUT+'.part.npz',OUT); print('all',len(J_),round(os.path.getsize(OUT)/1e6),'MB')

