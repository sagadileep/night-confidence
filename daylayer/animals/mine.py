"""real drives without animals: what does the detector wrongly call an animal? usage: python mine.py model.onnx heat_drives out.json sheet.jpg step"""
import sys,os,glob,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,cv2,onnxruntime as rt
M,DS,OUT,SH,ST=sys.argv[1:5]+[int(sys.argv[5])]; EXAM={'2025_07_16_23_28_52','2025_06_27_02_37_22','2025_06_27_02_07_01','2025_07_16_21_16_02','2025_04_14_04_08_56','2025_06_22_01_05_57','2025_06_27_02_22_58','2025_06_27_02_37_51','2025_07_16_20_56_54','2025_06_22_00_58_33'}; KB=set(open(os.path.dirname(os.path.abspath(__file__))+'/kept_back.txt').read().split())
s=rt.InferenceSession(M,providers=['CPUExecutionProvider']); R={}; C=[]
for d in sorted(glob.glob(DS+'/*/*')):
    n=os.path.basename(d); F=sorted(glob.glob(d+'/rectified_THERMAL_L/*'))
    if n in EXAM or len(F)<20: continue
    for f in F[::ST]:
        im=cv2.imread(f,0); c=cv2.resize(im,(800,640)); o=s.run(None,{'images':np.repeat(c[None,None].astype(np.float32)/255,3,1)})[0][0]; m=o[4]>.25; q=o[4][m]; o=o[:4,m]*.6
        if not len(q): continue
        b=np.stack([o[0]-o[2]/2,o[1]-o[3]/2,o[2],o[3]],1); L=[[float(q[j]),*map(float,b[j])] for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),.25,.6)).reshape(-1)]; R[f]=dict(val=n in KB,L=L)
        for l in L:
            if l[0]>.5: x,y,w,h=l[1:]; e=max(w,h)*1.1+8; X,Y=x+w/2,y+h/2; p=cv2.getRectSubPix(im,(int(2*e),int(2*e)),(X,Y)); lo,hi=np.percentile(p,[1,99.5]); p=cv2.resize(np.clip((p-lo)/max(hi-lo,8)*255,0,255).astype(np.uint8),(150,150),interpolation=cv2.INTER_CUBIC); cv2.putText(p,f'{l[0]:.2f} {h:.0f}px {n[5:10]}',(3,12),0,.38,255,1); C.append((l[0],p))
json.dump(R,open(OUT,'w')); C.sort(key=lambda q:-q[0]); print('pictures with something',len(R),'crops >.5',len(C)); C=[c[1] for c in C][:96]; C+=[np.zeros((150,150),np.uint8)]*(-len(C)%12); cv2.imwrite(SH,np.vstack([np.hstack(C[i:i+12]) for i in range(0,len(C),12)]))
