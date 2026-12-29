"""a find on a car or a person is not an animal. Same pictures and cameras as sharp_night.py, now as the car would do it: both looks are matched place by place, and a general detector (YOLOv8s, COCO, not taught by us) says on the same heat picture where cars and people are.
usage: python sharp_known.py fog_night animal.onnx coco.onnx animals.npz out.jsonl part of_parts first|last [n per distance]"""
import sys,os,json,zipfile,collections; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H]; import numpy as np,cv2
import sharp_night as Q; from sharp_night import *
KNOWN=(0,1,2,3,5,7); L=lambda p: np.log(np.clip(p,.02,.98)/(1-np.clip(p,.02,.98))); W=.65; CONF=(.05,.1,.2,.3)
def known(c,P):
    """cars and people in the heat picture, with strength"""
    y=c.run(None,{'images':np.repeat(P[None,None],3,1).astype(np.float32)/255})[0][0]; q=y[4:][list(KNOWN)].max(0); m=q>CONF[0]; b=y[:4,m].T; q=q[m]; b=np.stack([b[:,0]-b[:,2]/2,b[:,1]-b[:,3]/2,b[:,2],b[:,3]],1)
    return [(float(q[i]),b[i][0],b[i][1],b[i][0]+b[i][2],b[i][1]+b[i][3]) for i in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),CONF[0],.7)).reshape(-1)] if len(q) else []
def inside(d,b): return max(0,min(d[2],b[2])-max(d[0],b[0]))*max(0,min(d[3],b[3])-max(d[1],b[1]))/max((d[2]-d[0])*(d[3]-d[1]),1e-6)
def looks(s,P):
    """both looks through the sharp camera, matched -> [(strength, box in the 640 x 480 picture)]"""
    a,k,ox,oy,w,h=view(P,FN*.75); A=[(d[0],[(d[1]-ox)/k,(d[2]-oy)/k,(d[3]-ox)/k,(d[4]-oy)/k]) for d in net(s,a) if ox<(d[1]+d[3])/2<ox+w and (d[2]+d[4])/2<oy+h]; c,_,cx,cy,_,_=cut(P); B=[(d[0],[d[1]-cx,d[2]-cy,d[3]-cx,d[4]-cy]) for d in net(s,c)] if A else []; R=[]
    for q,b in A:
        m=max([p for p,e in B if near((p,*e),b)] or [.02]); t=W*L(q)+(1-W)*L(m); R.append((float(1/(1+np.exp(-t))),b))
    return R
def rest(root):
    """last: open roads that no step has used so far"""
    Q.EXAM=False; a=set(Q.roads(root)); Q.EXAM=True; a|=set(Q.roads(root)); Q.EXAM=False; z=zipfile.ZipFile(root+'/small/cam_left_labels_TMP.zip'); H_=set(z.namelist()); o=[]
    for f in sorted(os.listdir(root+'/fir_axis')):
        n=f"cam_left_labels_TMP/{f.rsplit('.',1)[0]}.txt"
        if f in a or n not in H_: continue
        c=collections.Counter(l.split()[0].split('_')[0] for l in z.read(n).decode().splitlines())
        if c['Pedestrian']+c['RidableVehicle']<=1 and c['PassengerCar']+c['LargeVehicle']+c['Vehicle']<=4: o.append(f)
    return o
if __name__=='__main__':
    root,det,coco,an,out,part,of,step=sys.argv[1:9]; part,of=int(part),int(of); NN=int(sys.argv[9]) if len(sys.argv)>9 else 100; N=Q.roads(root) if step=='first' else rest(root); s,c=load(det),load(coco); A=np.load(an); C=json.loads(str(A['J'])); done=set()
    if os.path.exists(out): done={tuple(json.loads(l)['id']) for l in open(out) if l.endswith('\n')}
    J=[('road',n,0) for n in range(len(N))]+[('far',z,i) for i in range(NN) for z in (30,40,50,60,75,90)]; o=open(out,'a')
    for w in J[part::of]:
        if w in done: continue
        r=dict(id=w)
        if w[0]=='road': P=cv2.imread(f'{root}/fir_axis/{N[w[1]]}',0); r['rec']=N[w[1]][:19]; b=None
        else:
            z=w[1]; g=np.random.default_rng([z,w[2]+(0 if step=='first' else 9000)]); n=int(g.integers(len(N))); j=int(g.integers(len(C))); kind,tall=C[j][0],C[j][1]; e=g.uniform(2.,8)*g.choice([-1,1]); px=FN*g.uniform(*tall)/z; con=float(g.uniform(25,65)); fl=g.random()<.5; u=U0+FN*e/z; r['kind']=kind; r['rec']=N[n][:19]
            if not 12<u<628: continue
            im=cv2.imread(f'{root}/fir_axis/{N[n]}',0).astype(np.float32); b=paste(im,A[f'h{j}'],A[f'm{j}'],u,V0+FN*CAM/z,px,con,g,flip=fl,blur=.6)
            if b is None: continue
            P=np.clip(im,0,255).astype(np.uint8)
        D=looks(s,P); D=[d for d in D if (near((d[0],*d[1]),b) if b is not None else d[1][3]>V0-3) and d[0]>.1]; K=known(c,P) if D else []
        r['finds']=[[round(d[0],3),*[round(max([inside(d[1],k[1:]) for k in K if k[0]>t] or [0.]),2) for t in CONF]] for d in D]; o.write(json.dumps(r,default=float)+'\n'); o.flush()
    print(part,'roads',len(N))
