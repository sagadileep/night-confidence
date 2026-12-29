"""would a sharper heat camera bring the light earlier? The same night roads and the same animals, seen by cameras of different sharpness (RULES8.md).
Roads: "Seeing Through Fog" (Ulm), Axis heat camera, 640 x 480, 1358 picture points for 1 m at 1 m (measured, ../next_car/results/lens.json). Its pictures stay on the laptop, only counts leave it.
Open roads by the labels (at most 1 person or cyclist, 4 vehicles), never taught to an animal detector. Animals: New Zealand, kept-back places ('check'), as in far.py
usage: python sharp_night.py fog_night detector.onnx animals.npz out.jsonl part of_parts seconds [n per distance]      goes on where it stopped"""
import sys,os,json,time,zipfile,collections,hashlib; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../live']; import numpy as np,cv2,onnxruntime as rt; from see3 import three; from compose import paste; import warm as WA; cv2.setNumThreads(1)
FN,U0,V0,CAM=1358.3,299.4,269.0,1.60; Z=(20,30,40,50,60,75,90,110,140)
CAMS={'now':439.,'sharp18':772.,'sharp23':1358.3*.75}      # picture points; the last one is the whole 640 x 480 picture, as large as it goes into 480 x 384
def view(P,f):
    """what a camera with f points sees of this road. Around it the picture is mirrored, so that no grey edge disturbs; only finds inside count"""
    k=f/FN; w,h=round(640*k),round(480*k); a=cv2.resize(P,(w,h),interpolation=cv2.INTER_AREA); ox,oy=(480-w)//2,int(np.clip(round(197.6-V0*k),0,384-h)); return cv2.copyMakeBorder(a,oy,384-h-oy,ox,480-w-ox,cv2.BORDER_REFLECT_101),k,ox,oy,w,h
if os.environ.get('STEP')=='2': CAMS={'mid31':FN}                      # second step: the middle of the sharp picture as it is, 480 x 384 of 640 x 480
if os.environ.get('STEP')=='exam': CAMS={'now':439.,'sharp23':FN*.75,'mid31':FN}
EXAM=os.environ.get('STEP')=='exam'                                   # the last exam: open roads that were not used before, new animals and places
def cut(P):
    x,y=int(U0-240),int(V0-197.6); return P[y:y+384,x:x+480],1.,-x,-y,640,480
def load(det):
    o=rt.SessionOptions(); o.intra_op_num_threads=1; o.inter_op_num_threads=1; return rt.InferenceSession(det,o,providers=['CPUExecutionProvider'])
def net(s,a,low=.05):
    HH,WW=s.get_inputs()[0].shape[2:]; x=cv2.resize(three(a),(WW,HH),interpolation=cv2.INTER_LINEAR); y=s.run(None,{'images':x[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255})[0][0]; m=y[4]>low; q=y[4][m]; b=y[:4,m]*480/WW
    if not len(q): return []
    b=np.stack([b[0]-b[2]/2,b[1]-b[3]/2,b[2],b[3]],1); j=np.array(cv2.dnn.NMSBoxes(b.tolist(),q.tolist(),low,.6)).reshape(-1); n=WA.need(a); D=[(float(q[i]),b[i][0],b[i][1],b[i][0]+b[i][2],b[i][1]+b[i][3]) for i in j]; return [d for d in D if WA.warm(a,d[1:])>=n]
def near(d,b): x,y=(d[1]+d[3])/2,(d[2]+d[4])/2; return b[0]-4<x<b[2]+4 and b[1]-4<y<b[3]+4 and (d[3]-d[1])*(d[4]-d[2])<6*(b[2]-b[0])*(b[3]-b[1])
half=lambda k: int(hashlib.md5(k[:19].encode()).hexdigest(),16)%2      # one recording stays in one half
def roads(root):
    z=zipfile.ZipFile(root+'/small/cam_left_labels_TMP.zip'); H_=set(z.namelist()); R=collections.defaultdict(list)
    for f in sorted(os.listdir(root+'/fir_axis')):
        k=f.rsplit('.',1)[0]; n=f'cam_left_labels_TMP/{k}.txt'
        if n not in H_: continue
        c=collections.Counter(l.split()[0].split('_')[0] for l in z.read(n).decode().splitlines())
        if c['Pedestrian']+c['RidableVehicle']<=1 and c['PassengerCar']+c['LargeVehicle']+c['Vehicle']<=4: R[k[:19]].append(f)
    used=lambda L: L if len(L)<=3 else [L[i] for i in(0,len(L)//2,-1)]
    if EXAM: return [f for r in sorted(R) for f in used([f for f in R[r] if f not in used(R[r])])]
    return [f for r in sorted(R) for f in used(R[r])]      # at most three of one recording
if __name__=='__main__':
    root,det,an,out,part,of,sec=sys.argv[1:8]; part,of,sec=int(part),int(of),float(sec); NN=int(sys.argv[8]) if len(sys.argv)>8 else 100; t0=time.time(); N=roads(root); s=load(det); A=np.load(an,allow_pickle=False); C=json.loads(str(A['J'])); done=set()
    if os.path.exists(out): done={tuple(json.loads(l)['id']) for l in open(out) if l.endswith('\n')}
    W=[('road',n,0) for n in range(len(N))]+[('far',z,i) for i in range(NN) for z in Z]; W=W[part::of]; o=open(out,'a')
    for w in W:
        if w in done: continue
        if time.time()-t0>sec: break
        r=dict(id=w)
        if w[0]=='road': P=cv2.imread(f'{root}/fir_axis/{N[w[1]]}',0); r['half']=half(N[w[1]])
        else:
            z=w[1]; g=np.random.default_rng([z,w[2]+(5000 if EXAM else 0)]); n=int(g.integers(len(N))); j=int(g.integers(len(C))); kind,tall=C[j][0],C[j][1]; e=g.uniform(2.,8)*g.choice([-1,1]); px=FN*g.uniform(*tall)/z; con=float(g.uniform(25,65)); fl=g.random()<.5; u=U0+FN*e/z; r['half']=half(N[n]); r['kind']=kind
            if not 12<u<628: r['out']=1; o.write(json.dumps(r)+'\n'); o.flush(); continue      # beside this narrow camera
            im=cv2.imread(f'{root}/fir_axis/{N[n]}',0).astype(np.float32); b=paste(im,A[f'h{j}'],A[f'm{j}'],u,V0+FN*CAM/z,px,con,g,flip=fl,blur=.6)
            if b is None: r['out']=1; o.write(json.dumps(r)+'\n'); o.flush(); continue
            P=np.clip(im,0,255).astype(np.uint8)
        for c,f in CAMS.items():
            a,k,ox,oy,ww,hh=cut(P) if c=='mid31' else view(P,f); D=net(s,a)
            if w[0]=='road': r[c]=round(max([d[0] for d in D if V0*k+oy-3<d[4] and ox<(d[1]+d[3])/2<ox+ww and (d[2]+d[4])/2<oy+hh] or [0.]),3)
            else: q=[b[0]*k+ox,b[1]*k+oy,b[2]*k+ox,b[3]*k+oy]; r[c]=round(max([d[0] for d in D if near(d,q)] or [0.]),3); r['px_'+c]=round(q[3]-q[1],1)
        o.write(json.dumps(r)+'\n'); o.flush()
    print(part,sum(w in done for w in W),'done before, of',len(W),'roads',len(N))
