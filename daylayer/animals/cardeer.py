"""real deer from a car, exam of RULES6.md. usage: python cardeer.py detector.onnx second.onnx raw_folder out.json name [exam|watch] [step]"""
import sys,os,glob,json,re; A=sys.argv[:]; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; sys.argv=['x',A[1],A[2],os.environ.get('SHARE','.35'),'.25','/tmp/none.json','']; import exam2 as E,numpy as np,cv2
PART=A[6] if len(A)>6 else 'exam'; STEP=int(A[7]) if len(A)>7 else 5
def part(f): d,t=re.search(r'_(\d{8})_(\d{6})_',os.path.basename(f)).groups(); return ('watch' if t>='211000' else 'teach') if d=='20250601' else 'exam'
FILMS=('Boar_mp4','Boar1_mp4','Boar3_mp4','Bobcat2_mp4','Bobcat3_mov','Cow_mov','Deer1_mp4','Wolf2_mp4','att_RkD')
def film(f): return next((k for k in FILMS if os.path.basename(f).startswith(k)),None)
def files(which):
    if which=='films': return sorted((f for q in('valid','test') for f in glob.glob(f'{A[3]}/{q}/images/*') if film(f)),key=lambda f:(film(f),os.path.basename(f)))      # animals of other countries and cameras, only ever measured
    return sorted((f for f in glob.glob(A[3]+'/*/images/bw_*.jpg') if part(f)==which),key=lambda f:(re.search(r'_(\d{8})_',f)[1],int(re.search(r'frame_(\d+)',f)[1])))
def boxes(f,w,h):
    B=[]
    for l in open(f.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'):
        q=[float(v) for v in l.split()[1:]]
        if len(q)==4: x,y,a,b=q; B.append(((x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h))
        elif len(q)>4: B.append((min(q[::2])*w,min(q[1::2])*h,max(q[::2])*w,max(q[1::2])*h))
    return B
if __name__=='__main__':
    X,W,NF=[],[],[]; F=files(PART)[::STEP]
    for n,f in enumerate(F):
        im=cv2.imread(f,0); im=cv2.resize(im,(640,360),interpolation=cv2.INTER_AREA) if PART=='films' else im; h,w=im.shape; B=boxes(f,w,h); D=sorted(E.look(im,.03),reverse=True); used=set()
        for i,b in enumerate(B):
            NF.append(film(f) or ''); j=next((j for j,d in enumerate(D) if j not in used and E.iou(d[1:],b)>.3),None); used|={j}; X.append((n,b[3]-b[1],D[j][0] if j is not None else 0.))
        for j,d in enumerate(D):      # a warm spot as bright as the animals that nobody named may be an unnamed deer: counted apart
            if j not in used and max([E.iou(d[1:],b) for b in B] or [0])<.1: W.append((n,d[0],float(im[max(int(d[2]),0):int(d[4])+1,max(int(d[1]),0):int(d[3])+1].max()>235)))
    x=np.array(X); v=np.array(W).reshape(-1,3); s=np.sort(v[:,1])[::-1]; k=int(.1*len(F)); bar=float(s[k]) if len(s)>k else .03; g=lambda m,t: f'{int((x[m,2]>t).sum())}/{int(m.sum())} = {100*np.mean(x[m,2]>t):.0f} %'; al=x[:,1]>0
    print(A[5],PART,len(F),'pictures',len(x),'deer | at 0.25:',g(al,.25),'wrong',int((v[:,1]>.25).sum()),'of these bright',int(v[v[:,1]>.25,2].sum()),f'| at one wrong in ten (bar {bar:.2f}):',g(al,bar),{f'{a}-{b} high':g((x[:,1]>=a)&(x[:,1]<b),bar) for a,b in((0,12),(12,20),(20,30),(30,200))},flush=True)
    if PART=='films': q=np.array(NF); print('   ',{k:f'{int((x[q==k,2]>.25).sum())}/{int((q==k).sum())}' for k in FILMS},flush=True)
    json.dump(dict(X=X,W=W,n=len(F)),open(A[4],'w'))
