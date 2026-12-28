"""real animals in heat pictures -> one file for the teaching. usage: python deer_data.py folder_with_zips out.npz
Left out for the exams and never opened here (RULES6.md): three days of the deer from a car, and the whole set "Animal Thermal"."""
import sys,os,re,json,glob,zipfile,numpy as np,cv2
D,OUT=sys.argv[1:3]; B_,N_,J_=[],[],[]; wiped=0
KIND={'Deer':'deer','deer':'deer','Boar':'boar','Fox':'fox','Monkey':'dog','Cat':'cat','Raccoon':'possum','Racoon':'possum','Palm-civet':'possum','Marten':'possum','Badger':'possum'}      # the others (birds, rats, unknown) are painted over
def names(Z): t=Z.read('data.yaml').decode(); return [s.strip().strip("'\"") for s in re.search(r'names:\s*\[(.*?)\]',t,re.S)[1].split(',')]
def boxes(Z,n,C,w,h):
    R=[]
    for l in Z.read(n.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt').decode().splitlines():
        q=l.split(); v=[float(x) for x in q[1:]]
        if len(v)==4: x,y,a,b=v; v=[x-a/2,y-b/2,x+a/2,y+b/2]
        elif len(v)>4: v=[min(v[::2]),min(v[1::2]),max(v[::2]),max(v[1::2])]
        else: continue
        R.append((C[int(q[0])],[max(v[0]*w,0),max(v[1]*h,0),min(v[2]*w,w),min(v[3]*h,h)]))
    return R
def cover(a,L,hide,spots):
    """what must not be taught as empty road is painted over: animals that are not ours, and small spots as bright as the animals that nobody named"""
    global wiped; m=np.zeros_like(a); h_=a.shape[0]/192
    for b in hide: m[max(int(b[1])-3,0):int(b[3])+4,max(int(b[0])-3,0):int(b[2])+4]=1; wiped+=1
    if spots and L:
        top=np.median([np.percentile(a[int(b[1]):int(b[3])+1,int(b[0]):int(b[2])+1],95) for b in L]); k,l,s,_=cv2.connectedComponentsWithStats((a>max(.85*top,np.median(a)+60)).astype(np.uint8))
        for i in range(1,k):
            x,y,w,h,c=s[i]
            if c>=4 and w<34*h_ and h<34*h_ and not any(x<b[2]+3 and b[0]-3<x+w and y<b[3]+3 and b[1]-3<y+h for b in L): m[max(y-2,0):y+h+2,max(x-2,0):x+w+2]=1; wiped+=1
    for b in L: m[int(b[1]):int(b[3])+1,int(b[0]):int(b[2])+1]=0
    return cv2.inpaint(a,m,3,cv2.INPAINT_TELEA) if m.any() else a
def keep(s,a,L): e=cv2.imencode('.jpg',a,[1,90])[1].ravel(); B_.append(e); N_.append(len(e)); J_.append([s,[[k]+[round(float(v),1) for v in b] for k,b in L]])
def pics(Z): return [n for n in Z.namelist() if n.lower().endswith(('.jpg','.png')) and '/images/' in n]
def find(p): f=glob.glob(D+'/'+p); return zipfile.ZipFile(f[0]) if f else print('not there, left out:',p,flush=True)
def say(t,n): L=[k for s,q in J_[n:] for k,*_ in q]; print(t,len(J_)-n,'pictures,',len(L),'animals',{k:L.count(k) for k in sorted(set(L))},flush=True)
Z=find('Deer.v3i*.zip'); n=0
if Z:
    def nr(x): m=re.match(r'bw_(\d{8})_(\d{6})_frame_(\d+)',os.path.basename(x)); return int(m[3]) if m and m[1]=='20250601' and m[2]<'211000' else None
    for x in sorted((x for x in pics(Z) if nr(x) is not None),key=nr)[::2]:
        a=cv2.imdecode(np.frombuffer(Z.read(x),np.uint8),0); L=[('deer',b) for _,b in boxes(Z,x,names(Z),a.shape[1],a.shape[0])]; keep('car',cover(a,[b for _,b in L],[],True),L)
    say('deer from a car:',n)
Z=find('Far infrared*.zip'); n=len(J_)
if Z:
    C=names(Z); e=0
    for x in sorted(pics(Z)):
        if 'FIR' not in os.path.basename(x): continue                      # normal photos and films of others are mixed in
        a=cv2.imdecode(np.frombuffer(Z.read(x),np.uint8),0); a=cv2.resize(a,(480,270),interpolation=cv2.INTER_AREA); Q=boxes(Z,x,C,480,270); L=[(KIND[k],b) for k,b in Q if k in KIND]; H=[b for k,b in Q if k not in KIND]
        if not L:
            e+=1
            if e%4: continue
        keep('forest',cover(a,[b for _,b in L],H,False),L)
    say('forest in Japan:',n)
Z=find('Deer_Thermal_Dataset*.zip'); n=len(J_)
if Z:
    seen=set()
    for x in sorted(pics(Z)):
        k=os.path.basename(x).split('.rf.')[0]
        if k in seen: continue
        seen.add(k); a=cv2.medianBlur(cv2.imdecode(np.frombuffer(Z.read(x),np.uint8),0),3); a=cv2.resize(a,(480,round(480*a.shape[0]/a.shape[1])),interpolation=cv2.INTER_AREA); keep('bridge',a,[('deer',b) for _,b in boxes(Z,x,names(Z),a.shape[1],a.shape[0])])      # the white dots were added by the web page
    say('by a bridge:',n)
np.savez(OUT+'.part.npz',b=np.concatenate(B_),n=np.array(N_),J=json.dumps(J_)); os.replace(OUT+'.part.npz',OUT); print('real pictures in all',len(J_),'| painted over',wiped,flush=True)
