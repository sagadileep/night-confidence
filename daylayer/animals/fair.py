"""sets the light rules for one detector on kept-back material only: 100 animals from kept-back places that come nearer on kept-back drives, and the kept-back drives as they are.
Keeps the strength of the detector and of the second look apart, so every rule can be tried afterwards. usage: python fair.py detector.onnx second.onnx out.json"""
import sys,os,json,glob; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; DET,SEC,OUT=sys.argv[1:4]; P=os.environ.get('AN','/home/claude/an/')
import numpy as np,cv2,onnxruntime as rt; from see3 import three; from compose import paste; from mix import Real,BIG,TALL
o=rt.SessionOptions(); o.intra_op_num_threads=int(os.environ.get('TH','1')); s,s2=[rt.InferenceSession(f,o,providers=['CPUExecutionProvider']) for f in(DET,SEC)]; HH,WW=s.get_inputs()[0].shape[2:]; F,HZ,CAM=439.,197.6,1.75
def look(A):
    t=three(A); x=cv2.resize(t,(WW,HH),interpolation=cv2.INTER_LINEAR); y=s.run(None,{'images':x[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255})[0][0]; m=y[4]>.02; q=y[4][m]; b=y[:4,m]*480/WW
    if not len(q): return []
    b=np.stack([b[0]-b[2]/2,b[1]-b[3]/2,b[2],b[3]],1); j=np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),.02,.6)).reshape(-1); b=b[j]; q=q[j]; b[:,2:]+=b[:,:2]; p=s2.run(None,{'images':t.transpose(2,0,1)[None].astype(np.float32)/255,'boxes':b.astype(np.float32)})[0]; return [[round(float(u),4),round(float(v),4),*[round(float(c),1) for c in z]] for u,v,z in zip(q,p,b)]
if __name__=='__main__':
    dr={}
    for n in('kept','kept2'):
        z=np.load(P+f'inp/{n}.npz'); e=np.cumsum(z['n']); J=json.loads(str(z['J']))
        for i,k,j in zip(e,z['n'],J): dr.setdefault(j[1],[]).append(cv2.imdecode(z['b'][i-k:i],0))
    print({k:len(v) for k,v in dr.items()},flush=True); R=dict(road={},animals=[]); q=Real(P+'nz',parts=('check',)); C=[(k,h,m) for k,h,m,p in q.cut if k in BIG and p>=12]; kinds=sorted({c[0] for c in C}); print('animals',len(C),kinds,flush=True)
    N=[k for k,v in dr.items() if len(v)>=30]; g=np.random.default_rng(404)
    for i in range(100):
        im=dr[N[i%len(N)]]; k=kinds[g.integers(len(kinds))]; c=[z for z in C if z[0]==k]; _,h_,M=c[g.integers(len(c))]; v=float(g.uniform(6,24)); e=g.uniform(2.5,8)*g.choice([-1,1]); tall=g.uniform(*TALL[k]); con=float(g.uniform(25,65)); fl=g.random()<.5; n=min(30,len(im)); a=int(g.integers(0,len(im)-n+1)); z0=min(8+v*.1*n,g.uniform(40,75)); gg=np.random.default_rng(i); S=[]
        for t in range(n):
            z=z0-v*.1*t
            if z<6: break
            f=im[a+t].astype(np.float32); b=paste(f,h_,M,240+F*e/z,HZ+F*CAM/z,F*tall/z,con,gg,flip=fl,blur=.6); S.append([round(z,1),None if b is None else [float(u) for u in b],look(np.clip(f,0,255).astype(np.uint8)) if b is not None else []])
        R['animals'].append(dict(kind=k,v=v,beside=float(e),warm=con,run=S))
        if i%10==9: json.dump(R,open(OUT,'w')); print('animals',i+1,flush=True)
    for k,v in dr.items(): R['road'][k]=[look(a) for a in v]; json.dump(R,open(OUT,'w')); print(k,flush=True)
    print('done')
