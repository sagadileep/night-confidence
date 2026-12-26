"""the strength limit, chosen before the exam on kept-back teaching material. usage: python choose.py model.pt val_folder heat_drives out.onnx"""
import os as _o, sys as _s; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
import sys,glob,os,numpy as np,cv2,torch,onnx,onnxruntime as rt; from ultralytics import YOLO
M,V,DS,OUT=sys.argv[1:5]; f=YOLO(M).export(format='onnx',imgsz=(640,800),opset=17,simplify=False); s=rt.InferenceSession(f,providers=['CPUExecutionProvider'])
def look(im,th=.05):
    c=cv2.resize(im,(800,640)) if im.shape!=(640,800) else im; o=s.run(None,{'images':np.repeat(c[None,None].astype(np.float32)/255,3,1)})[0][0]; m=o[4]>th; q=o[4][m]; o=o[:4,m]
    if not len(q): return []
    b=np.stack([o[0]-o[2]/2,o[1]-o[3]/2,o[2],o[3]],1); return [(float(q[j]),b[j][0],b[j][1],b[j][0]+b[j][2],b[j][1]+b[j][3]) for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)]
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
R,FP,n=[],[],0
for f in sorted(glob.glob(V+'/images/*.png')):
    im=cv2.imread(f,0); D=look(im); B=[[(x-a/2)*800,(y-b/2)*640,(x+a/2)*800,(y+b/2)*640] for _,x,y,a,b in (map(float,l.split()) for l in open(f.replace('/images/','/labels/').replace('.png','.txt')) if l.strip())]; n+=1
    for b in B: R.append(((b[3]-b[1])*.6,max([d[0] for d in D if iou(d[1:],b)>.3] or [0])))
    FP+=[d[0] for d in D if all(iou(d[1:],b)<.2 for b in B)]
R=np.array(R); FP=np.array(FP); val=sorted(set(open(os.path.dirname(os.path.abspath(__file__))+'/kept_back.txt').read().split())); run={}
for v in val:
    p=glob.glob(f'{DS}/*/{v}/rectified_THERMAL_L')[0]; run[v]=[look(cv2.imread(q,0)) for q in sorted(glob.glob(p+'/*'))]
from steady import steady
for t in (.2,.3,.4,.5,.6,.7,.8):
    e=sum(len(steady([[(d[0],*[x*.6 for x in d[1:]]) for d in D if d[0]>t] for D in r],15)) for r in run.values()); k=sum(map(len,run.values())); print(f"{t}: found {(R[:,1]>t).mean():.2f}",{f'{a}-{b}px':f"{(R[(R[:,0]>=a)&(R[:,0]<b),1]>t).mean():.2f}" for a,b in((4,10),(10,18),(18,35),(35,400))},f"wrong per set-in picture {(FP>t).sum()/n:.3f}; kept-back real drives: {e} steady false in {k/10:.0f} s",flush=True)
from onnxconverter_common import float16; onnx.save(float16.convert_float_to_float16(onnx.load(M.replace('.pt','.onnx')),keep_io_types=True),OUT); print(os.path.getsize(OUT))
