"""the exam of RULES2.md, or with "check" only the kept-back teaching places. usage: python exam2.py model.onnx strength out.json parts"""
import sys,os,glob,json,time,numpy as np,cv2; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; import onnxruntime as rt
from see3 import three; from steady import steady; from compose import paste; from brain import Drive,GROUND; from mix import BIG,SMALL
P='/home/claude/an/'; MODEL,TH,OUT,PARTS=sys.argv[1],float(sys.argv[2]),sys.argv[3],sys.argv[4]; s=rt.InferenceSession(MODEL,providers=['CPUExecutionProvider']); HH,WW=s.get_inputs()[0].shape[2:]
def look(im,th=.05):
    """im: grey, any size. Brought to the size of our camera first. -> strength and box in im"""
    h,w=im.shape; k=min(480/w,384/h); a=cv2.resize(im,(round(w*k),round(h*k)),interpolation=cv2.INTER_AREA) if (w,h)!=(480,384) and k!=1 else im; A=np.full((384,480),int(np.median(a)),np.uint8); A[:a.shape[0],:a.shape[1]]=a; x=cv2.resize(three(A),(WW,HH),interpolation=cv2.INTER_LINEAR); o=s.run(None,{'images':x[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255})[0][0]; m=o[4]>th; q=o[4][m]; r=480/WW/k; b=o[:4,m]*r
    if not len(q): return []
    b=np.stack([b[0]-b[2]/2,b[1]-b[3]/2,b[2],b[3]],1); return [(float(q[j]),b[j][0],b[j][1],b[j][0]+b[j][2],b[j][1]+b[j][3]) for j in np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),th,.6)).reshape(-1)]
def iou(a,b): i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1])); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
def near(d,b): x,y=(d[1]+d[3])/2,(d[2]+d[4])/2; return b[0]-4<x<b[2]+4 and b[1]-4<y<b[3]+4 and (d[3]-d[1])*(d[4]-d[2])<6*(b[2]-b[0])*(b[3]-b[1])
if __name__=='__main__':
    DR=[Drive(d) for r in('/home/claude/lv/drives','/home/claude/et/drives') for d in sorted(glob.glob(r+'/*')) if os.path.isdir(d)]; R=json.load(open(OUT)) if os.path.exists(OUT) else {}; R.update(model=os.path.basename(MODEL),strength=TH); save=lambda: json.dump(R,open(OUT,'w'),default=float); g=np.random.default_rng(2027)
    if 'A' in PARTS:
        sys.argv=['x','/tmp',P+'nz',P+'inp','1']; import teach2 as T; I=T.nz('exam'); X=[]; N=[]; t=time.time(); S=[]
        for im,B,l,i in I:
            D=look(im); N.append(dict(label=l,id=i,q=[d[0] for d in D if all(not near(d,b) for _,b,_ in B)])); X+=[dict(kind=k,h=h,id=i,q=max([d[0] for d in D if near(d,b)] or [0])) for k,b,h in B]
            if B and B[0][0] in BIG and len(S)<400: S.append((im,B,D))
        R['A']=X; R['A_other']=N; save(); big=[x for x in X if x['kind'] in BIG and x['h']>=5]; print('A new real animals, exam places: found',sum(x['q']>TH for x in big),'of',len(big),f"= {np.mean([x['q']>TH for x in big]):.3f}",{k:f"{sum(x['q']>TH for x in big if x['kind']==k)}/{sum(x['kind']==k for x in big)}" for k in BIG}); print('  small ones',{k:f"{sum(x['q']>TH for x in X if x['kind']==k)}/{sum(x['kind']==k for x in X)}" for k in SMALL}); print('  wrong finds per picture',{l:round(np.mean([sum(q>TH for q in n['q']) for n in N if n['label']==l]),3) for l in('human','vehicle','false-positive')},round(time.time()-t),'s',flush=True); r=np.random.default_rng(0); Q=[S[j] for j in r.permutation(len(S))[:24]]; o=[]
        for im,B,D in Q:
            c=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR); [cv2.rectangle(c,(int(b[0])-4,int(b[1])-4),(int(b[2])+4,int(b[3])+4),(90,220,90) if any(d[0]>TH and near(d,b) for d in D) else (70,70,240),1) for _,b,_ in B]; [cv2.rectangle(c,(int(d[1]),int(d[2])),(int(d[3]),int(d[4])),(0,200,255),1) for d in D if d[0]>TH]; o.append(c)
        cv2.imwrite(OUT.replace('.json','_A.jpg'),np.vstack([np.hstack(o[i:i+6]) for i in range(0,len(o)//6*6,6)]))
    if 'B' in PARTS:
        sys.argv=['x',P+'animalB_2.onnx','.7','/x','/x','/x',P+'Automation-of-animal-detection-in-thermal-camera-image','x','x','/tmp/none.json','']; import exam as E1; A=E1.polish(); T_=[]
        for z in(10,20,30,40,50,60):
            for i,(kind,H_,M) in enumerate(A):
                d=DR[(i*3+z//10+4)%len(DR)]; k=int(g.integers(5,d.n-5)); im=cv2.imread(d.file('thermal',k),0).astype(np.float32); y=g.uniform(-.36,.36)*z; u,v,zz=d.proj(np.array([z,y,GROUND])); tall=g.uniform(.65,.95) if kind=='boar' else g.uniform(.9,1.4); con=g.uniform(20,70); b=paste(im,H_,M,u,v,d.Kt[1,1]*tall/z,con,g,flip=g.random()<.5,blur=.6)
                if b is None: continue
                D=look(np.clip(im,0,255).astype(np.uint8)); T_.append(dict(z=z,kind=kind,con=con,h=b[3]-b[1],q=max([e[0] for e in D if iou(e[1:],b)>.25] or [0]),drive=d.name))
        R['B']=T_; save(); n=[t for t in T_ if t['z']<=30]; print('B Polish deer and boar 10-30 m:',sum(t['q']>TH for t in n),'of',len(n),f"= {np.mean([t['q']>TH for t in n]):.3f}",{z:f"{sum(t['q']>TH for t in T_ if t['z']==z)}/{sum(t['z']==z for t in T_)}" for z in(10,20,30,40,50,60)},flush=True)
    if 'C' in PARTS:
        V=np.load(P+'w/vid.npy'); B=json.load(open(P+'w/vid.json')); X=[]
        for im,(i,bb) in zip(V,B):
            if bb: D=look(im); X+=[dict(i=i,h=b[3]-b[1],q=max([e[0] for e in D if iou(e[1:],b)>.25] or [0])) for b in bb]
        R['C']=X; save(); print('C deer from a moving car, Illinois:',sum(x['q']>TH for x in X),'of',len(X),f"= {np.mean([x['q']>TH for x in X]):.3f}",flush=True)
    if 'D' in PARTS:
        E={}
        for d in DR: run=[look(cv2.imread(d.file('thermal',k),0),.1) for k in range(d.n)]; E[d.name]=dict(s=float(d.t[-1]),run=[[list(map(float,q)) for q in r] for r in run])
        R['D_drives']=E; save(); f=lambda r:[[q for q in x if q[0]>TH] for x in r]; print('D ten drives: false steady lights',sum(len(steady(f(e['run']),15)) for e in E.values()),'in',round(sum(e['s'] for e in E.values())),'s',flush=True)
    if 'K' in PARTS:
        E=R.get('D_kaist',{})
        for v in('set03/V000','set03/V001','set04/V000','set04/V001','set05'):
            if v in E: continue
            F=sorted(glob.glob(f'/home/claude/k2/img/{v}/lwir/*')); run=[look(cv2.imread(q,0),.1) for q in F]; E[v]=dict(f=F,run=[[list(map(float,q)) for q in r] for r in run]); R['D_kaist']=E; save(); f=lambda r:[[q for q in x if q[0]>TH] for x in r]; print('D KAIST',v,len(F),'pictures, false steady lights',len(steady(f(run),5)),flush=True)
    if 'E' in PARTS:
        z=np.load(P+'keep/flir_exam.npz'); e=np.cumsum(z['n']); J=json.loads(str(z['J'])); X=[]
        for i,k,j in zip(e,z['n'],J):
            D=look(cv2.imdecode(z['b'][i-k:i],0)); X+=[dict(h=b[3]-b[1],q=max([q[0] for q in D if near(q,b)] or [0])) for b in j[0]]
        R['E']=X; save(); print('E dogs from a car, FLIR:',sum(x['q']>TH for x in X),'of',len(X),flush=True)
