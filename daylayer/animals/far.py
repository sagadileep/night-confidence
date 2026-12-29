"""how far away does a detector still see animals? Real animals from kept-back places (and deer from the watch evening of the car set), as large as they are at that distance, on kept-back roads.
Two ways of looking: the whole picture, and in addition the middle part (where the road goes) twice as large. Also counts what both ways find on the same roads without an animal.
usage: python far.py detector.onnx out.json [n per distance]"""
import sys,os,json; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; DET,OUT=sys.argv[1:3]; NN=int(sys.argv[3]) if len(sys.argv)>3 else 60; P=os.environ.get('AN','/home/claude/an/')
import numpy as np,cv2,onnxruntime as rt; from see3 import three; from compose import paste; from mix import Real,BIG,TALL; import warm as WA
F,HZ,CAM=439.,197.6,1.75; ZW,ZH,ZX,ZY=240,192,120,110      # the middle part: size and corner in the picture
o=rt.SessionOptions(); o.intra_op_num_threads=int(os.environ.get('TH','2')); s=rt.InferenceSession(DET,o,providers=['CPUExecutionProvider']); HH,WW=s.get_inputs()[0].shape[2:]
def net(a,low=.05):
    x=cv2.resize(three(a),(WW,HH),interpolation=cv2.INTER_LINEAR); y=s.run(None,{'images':x[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255})[0][0]; m=y[4]>low; q=y[4][m]; b=y[:4,m]*480/WW
    if not len(q): return []
    b=np.stack([b[0]-b[2]/2,b[1]-b[3]/2,b[2],b[3]],1); j=np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),low,.6)).reshape(-1); return [(float(q[i]),b[i][0],b[i][1],b[i][0]+b[i][2],b[i][1]+b[i][3]) for i in j]
def zoom(im,x0=ZX,y0=ZY): return [(q,a/2+x0,b/2+y0,c/2+x0,d/2+y0) for q,a,b,c,d in net(cv2.resize(im[y0:y0+ZH,x0:x0+ZW],(480,384),interpolation=cv2.INTER_CUBIC))]
def near(d,b): x,y=(d[1]+d[3])/2,(d[2]+d[4])/2; return b[0]-4<x<b[2]+4 and b[1]-4<y<b[3]+4 and (d[3]-d[1])*(d[4]-d[2])<6*(b[2]-b[0])*(b[3]-b[1])
def warm(im,D): n=WA.need(im); return [d for d in D if WA.warm(im,d[1:])>=n]
if __name__=='__main__':
    I=[]
    for n in('kept','kept2'):
        z=np.load(P+f'inp/{n}.npz'); e=np.cumsum(z['n']); I+=[(cv2.imdecode(z['b'][i-k:i],0),j[1]) for i,k,j in zip(e,z['n'],json.loads(str(z['J'])))]
    q=Real(P+'nz',parts=('check',)); C=[(k,h,m) for k,h,m,p in q.cut if k in BIG and p>=12]; g=np.random.default_rng(77); R=dict(far={},road=[]); Z=(20,30,40,50,60,75,90); T=[.05,.1,.18,.25,.4]; print('roads',len(I),'animals',len(C),flush=True)
    for z in Z:
        L=[]
        for i in range(NN):
            im=I[g.integers(len(I))][0].astype(np.float32); k,h_,M=C[g.integers(len(C))]; e=g.uniform(2.,8)*g.choice([-1,1]); px=F*g.uniform(*TALL[k])/z; b=paste(im,h_,M,240+F*e/z,HZ+F*CAM/z,px,float(g.uniform(25,65)),g,flip=g.random()<.5,blur=.6)
            if b is None: continue
            a=np.clip(im,0,255).astype(np.uint8); L.append([round(px,1),*[max([d[0] for d in D if near(d,b)] or [0.]) for D in(net(a),zoom(a))]])
        R['far'][z]=L; L=np.array(L); print(f'{z:3d} m, {np.median(L[:,0]):4.1f} px | whole picture',*[f'{np.mean(L[:,1]>t):.2f}' for t in T],'| with the middle twice as large',*[f'{np.mean(L[:,1:].max(1)>t):.2f}' for t in T],flush=True); json.dump(R,open(OUT,'w'),default=float)
    for im,_ in I[::int(os.environ.get('STEP','3'))]: R['road'].append([max([d[0] for d in warm(im,D) if HZ-3<d[4]] or [0.]) for D in(net(im),zoom(im))])
    r=np.array(R['road']); print('empty roads',len(r),'| wrong finds, whole picture',*[f'{np.mean(r[:,0]>t):.3f}' for t in T],'| middle',*[f'{np.mean(r[:,1]>t):.3f}' for t in T],'at',T); json.dump(R,open(OUT,'w'),default=float)
