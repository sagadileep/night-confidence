"""sets the rule of flat.py. Real patches of road (stripes, crossings, worn spots, repairs) against animals set in upright, on drives that are not in any animal exam.
usage: python flat_try.py data ten_detections out.json"""
import sys,os,json,glob; ROOT_,DET_,OUT=sys.argv[1:4]; sys.argv=['x',ROOT_,DET_]; H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/../joined',H+'/../live']
import numpy as np,cv2; from joined import Drive,T,ROOT,GROUND; import warm as WA; from compose import paste; from mix import Real,BIG,TALL; from flat import looks
q=Real('/home/claude/an/nz',parts=('check',)); C=[(k,h,m) for k,h,m,p in q.cut if k in BIG and p>=12]; g=np.random.default_rng(5); O=[]
names=sorted(n for n in ('/'.join(p.split('/')[-3:-1]) for p in glob.glob(ROOT_+'/*/*/label.pkl')) if n not in T); print(len(names),'drives, animals',len(C),flush=True)
for n in names:
    try: d=Drive(n); im=[cv2.imread(os.path.join(ROOT,f['sensor']['thermal_left_path']),0) for f in d.F]
    except Exception as e: print(n,'left out',type(e).__name__,flush=True); continue
    if any(i is None for i in im): print(n,'pictures missing',flush=True); continue
    try: d.full()
    except Exception: pass
    P=np.array([p[:3,3] for p in d.pose]); a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[:,:2],axis=0),axis=1))]
    if a[-1]<8: print(n,'stands still',flush=True); continue
    for what in ('road','animal'):
        got=0
        for _ in range(2000 if what=='road' else 14):
            if got>=(24 if what=='road' else 14): break
            # road patches as tall in the picture as the animals, so that size says nothing
            k1=int(g.integers(5,d.n)); W=d.pose[k1]; z=g.uniform(8,35); y=g.uniform(-4.5,4.5) if what=='road' else g.uniform(2.5,8)*g.choice([-1,1]); X=(W@np.array([z,y,GROUND,1.]))[:3]; con=g.uniform(15,65); kind,h_,M=C[g.integers(len(C))]; tall=g.uniform(*TALL[kind]); fl=g.random()<.5; px=g.uniform(7,24); wide,lng=np.clip(px*g.uniform(.6,1.6)*z/439,.3,3),np.clip(px*z*z/(1.75*439),.5,10); gg=np.random.default_rng(int(g.integers(1e9))); S=[]
            for k in range(max(k1-40,0),k1+1):
                Q=(np.linalg.inv(d.pose[k])@np.append(X,1))[:3]
                if not 5<Q[0]<75: continue
                Y=im[k]; f=Y
                if what=='animal':
                    u,v,zz=d.proj(Q); f=Y.astype(np.float32); b=paste(f,h_,M,u,v,d.Kt[1,1]*tall/zz,con,gg,flip=fl,blur=.6); f=np.clip(f,0,255).astype(np.uint8)
                else:
                    c=[d.proj((np.linalg.inv(d.pose[k])@np.append(X+W[:3,:3]@np.array([i*lng,j*wide/2,0]),1))[:3]) for i in(0,1) for j in(-1,1)]; b=[min(c[0][0],c[1][0]),min(c[2][1],c[3][1]),max(c[0][0],c[1][0]),max(c[0][1],c[1][1])]
                    if b[0]<3 or b[2]>476 or b[3]>380: b=None
                if b is not None: S.append((k,float(Q[0]),[float(v) for v in b],f))
            if len(S)<5: continue
            k,z1,b,f=S[-1]
            if what=='road':      # only patches that look like something warm, and nobody and nothing labelled there
                if WA.warm(f,b)<WA.need(f): continue
                if any(w>=1 and x<b[2]+4 and x+w>b[0]-4 and y0<b[3]+4 and y0+h>b[1]-4 for kk in (S[0][0],k) for x,y0,w,h in d.F[kk]['annos']['gt_boxes_thermal']) : continue
            r=[]; pics={k:im[k] for k in range(max(S[0][0]-20,0),k1+1)}
            for k,z1,b,f in S: pics[k]=f
            for j in range(len(S)):
                k,z1,b,f=S[j]; h=b[3]-b[1]; w=b[2]-b[0]
                if z1>55 or j%2: continue
                e=g.normal(0,.08,4)*np.array([w,h,w,h]); b=[float(v) for v in np.array(b)+e]      # the detector's boxes are not exact either
                L=looks(d,k,b,{q:p for q,p in pics.items() if k-60<=q<=k})
                if L: r.append((k,round(z1,1),[[round(float(v),3) for v in l] for l in L]))
            if r: O.append(dict(what=what,drive=n,runs=r)); got+=1
    print(n,sum(o['drive']==n and o['what']=='road' for o in O),sum(o['drive']==n and o['what']=='animal' for o in O),flush=True); json.dump(O,open(OUT,'w'))
