"""teaching pictures. usage: python make.py shapes.npz heat_drives_folder drone_folder out n"""
import sys,os,glob,json,numpy as np,cv2; from compose import *
SH,DS,DR,OUT,N=sys.argv[1:5]+[int(sys.argv[5])]; Z=np.load(SH,allow_pickle=True); M,G,K=Z['M'],Z['G'],Z['K']; g=np.random.default_rng(int(sys.argv[6]) if len(sys.argv)>6 else 5); per=np.flatnonzero(K=='person'); ani=np.flatnonzero(K!='person')
SIZE=dict(horse=(1.3,1.8),cow=(1.1,1.5),sheep=(.6,.9),dog=(.4,.8),bear=(.6,1.1),zebra=(1.,1.5),wild_boar=(.6,1.),collared_peccary=(.5,.9),mouflon=(.7,1.)); DEER=(.8,1.6)
fam={'deer':[i for i in ani if 'eer' in K[i]],'boar':[i for i in ani if K[i] in('wild_boar','collared_peccary','bear')],'rest':[i for i in ani if K[i] in('horse','cow','sheep','dog','zebra','mouflon')]}; print({k:len(v) for k,v in fam.items()})
EXAM={'2025_07_16_23_28_52','2025_06_27_02_37_22','2025_06_27_02_07_01','2025_07_16_21_16_02','2025_04_14_04_08_56','2025_06_22_01_05_57','2025_06_27_02_22_58','2025_06_27_02_37_51','2025_07_16_20_56_54','2025_06_22_00_58_33'}
D=[d for d in sorted(glob.glob(DS+'/*/*')) if os.path.basename(d) not in EXAM and len(glob.glob(d+'/rectified_THERMAL_L/*'))>20]; VAL={os.path.basename(d) for d in D[::7]}; B={s:[f for d in D if (os.path.basename(d) in VAL)==(s=='val') for f in sorted(glob.glob(d+'/rectified_THERMAL_L/*'))[::3]] for s in('train','val')}; print('drives',len(D),'kept back',sorted(VAL),{k:len(v) for k,v in B.items()})
vs={s:{k:[i for j,i in enumerate(v) if (j%8==0)==(s=='val')] for k,v in fam.items()} for s in('train','val')}
for s in('train','val'):
    for q in('images','labels'): os.makedirs(f'{OUT}/{s}/{q}',exist_ok=True)
def blob(im):
    k=g.integers(4); h,w=int(g.uniform(4,60)),int(g.uniform(3,50)); A=np.zeros((h+2,w+2),np.uint8)
    if k==0: cv2.ellipse(A,(w//2,h//2),(max(w//2,1),max(h//2,1)),0,0,360,255,-1)
    elif k==1: A[1:-1,1:-1]=255
    elif k==2: A[:,w//2:w//2+max(w//8,1)]=255
    else: A=(cv2.GaussianBlur(g.normal(0,1,A.shape).astype(np.float32),(0,0),max(min(h,w)/6,1))>0).astype(np.uint8)*255
    paste(im,np.full(A.shape,.8,np.float32),A/255.,g.uniform(0,480),g.uniform(120,380),A.shape[0],g.uniform(10,120),g,blur=g.uniform(.5,1.2))
def one(s):
    im=cv2.imread(B[s][g.integers(len(B[s]))],0).astype(np.float32); L=[]
    if g.random()<.5: im=im[:,::-1].copy()
    if g.random()<.4: im=im*g.uniform(.5,1.3)+g.uniform(-10,35)
    tilt=g.normal(0,9); items=[]
    if g.random()<.72:
        n=1+int(g.random()<.3)+int(g.random()<.12); f=g.choice(['deer','boar','rest'],p=[.45,.25,.3])
        for _ in range(n): items.append(('a',vs[s][f][g.integers(len(vs[s][f]))]))
    if g.random()<.45: items+= [('p',per[g.integers(len(per))]) for _ in range(1+int(g.random()<.4))]
    base=g.uniform(14,110)
    for w,i in items:
        z=float(np.exp(g.uniform(np.log(6),np.log(75)))); lo,hi=(1.5,1.9) if w=='p' else SIZE.get(str(K[i]),DEER); px=F*g.uniform(lo,hi)/z
        if px<5: continue
        A=M[i]/255.; b=paste(im,heat(M[i],G[i],g),A,g.uniform(5,475),ground(z,tilt)+g.normal(0,3),px,base*g.uniform(.7,1.3),g,cut=g.uniform(0,.4) if g.random()<.35 else 0,flip=g.random()<.5,blur=g.uniform(.45,1.1),move=g.uniform(1,4) if g.random()<.25 else 0)
        if b is None: continue
        if w=='a' and b[3]-b[1]>=4: L.append(b)
    for _ in range(g.integers(0,3)): blob(im)
    if g.random()<.5: im+=g.normal(0,g.uniform(1,4),im.shape)
    return np.clip(im,0,255).astype(np.uint8),L
def write(s,n,im,L):
    h,w=im.shape; cv2.imwrite(f'{OUT}/{s}/images/{n}.png',cv2.resize(im,(800,640),interpolation=cv2.INTER_LINEAR)); open(f'{OUT}/{s}/labels/{n}.txt','w').write('\n'.join('0 %.5f %.5f %.5f %.5f'%((a+c)/2/w,(b+d)/2/h,(c-a)/w,(d-b)/h) for a,b,c,d in L))
for s,n in(('train',N),('val',N//10)):
    for j in range(n): write(s,f's{j:05d}',*one(s))
n=0
for f in sorted(glob.glob(DR+'/train/images/*'))[::3]:
    im=cv2.imread(f,0); t=f.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
    if im is None or not os.path.exists(t): continue
    h,w=im.shape; L=[[(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h] for _,x,y,a,b in (map(float,l.split()[:5]) for l in open(t) if len(l.split())>=5)]
    k=min(480/w,384/h); W,H=int(w*k),int(h*k); c=np.full((384,480),int(np.median(im)),np.uint8); c[:H,:W]=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA); write('train',f'd{n:05d}',c,[[v*k for v in q] for q in L]); n+=1
print('drone',n); open(OUT+'/data.yaml','w').write(f'path: {OUT}\ntrain: train/images\nval: val/images\nnames: [animal]\n')
