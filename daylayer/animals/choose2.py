"""like choose.py, with the close look. One strength for both: the root of detector x close look. usage: python choose2.py detector.onnx closer.onnx val_folder heat_drives"""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H)
import glob,numpy as np,cv2,onnxruntime as rt; sys.path.insert(0,H); from closer import cut; from steady import steady; D_,C_,V,DS=sys.argv[1:5]; s=rt.InferenceSession(D_,providers=['CPUExecutionProvider']); c=rt.InferenceSession(C_,providers=['CPUExecutionProvider'])
def look(im,th=.1):
    o=s.run(None,{'images':np.repeat(cv2.resize(im,(800,640))[None,None].astype(np.float32)/255,3,1)})[0][0]; m=o[4]>th; q=o[4][m]; o=o[:4,m]*.6
    if not len(q): return []
    b=np.stack([o[0]-o[2]/2,o[1]-o[3]/2,o[2],o[3]],1); L=[(float(q[j]),b[j][0],b[j][1],b[j][0]+b[j][2],b[j][1]+b[j][3]) for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)]; p=c.run(None,{'x':np.stack([cut(im,l[1:]) for l in L]).astype(np.float32)})[0]; return [((l[0]*float(v))**.5,*l[1:]) for l,v in zip(L,p)]
iou=lambda a,b:(lambda i:i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9))(max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])))
R,FP,n=[],[],0
for f in sorted(glob.glob(V+'/images/*.png')):
    im=cv2.resize(cv2.imread(f,0),(480,384),interpolation=cv2.INTER_AREA); D=look(im); B=[[(x-a/2)*480,(y-b/2)*384,(x+a/2)*480,(y+b/2)*384] for _,x,y,a,b in (map(float,l.split()) for l in open(f.replace('/images/','/labels/').replace('.png','.txt')) if l.strip())]; n+=1
    for b in B: R.append((b[3]-b[1],max([d[0] for d in D if iou(d[1:],b)>.3] or [0])))
    FP+=[d[0] for d in D if all(iou(d[1:],b)<.2 for b in B)]
R=np.array(R); FP=np.array(FP); run={v:[look(cv2.imread(q,0)) for q in sorted(glob.glob(glob.glob(f'{DS}/*/{v}/rectified_THERMAL_L')[0]+'/*'))] for v in open(H+'/kept_back.txt').read().split()}
for t in (.2,.3,.4,.45,.5,.55,.6,.65,.7,.75,.8):
    ev={v[5:10]+v[-3:]:len(steady([[d for d in D if d[0]>t] for D in r],15)) for v,r in run.items()}; print(f"{t}: found {(R[:,1]>t).mean():.2f}",{f'{a}-{b}px':f"{(R[(R[:,0]>=a)&(R[:,0]<b),1]>t).mean():.2f}" for a,b in((4,10),(10,18),(18,35),(35,400))},f"wrong per set-in picture {(FP>t).sum()/n:.3f}; kept-back real drives: {sum(ev.values())} steady false in {sum(map(len,run.values()))/10:.0f} s",ev,flush=True)
