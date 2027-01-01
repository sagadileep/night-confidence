
"""Makes the third, better sheet for the eyes: one place after the other, larger, with the picture before and after. Rules: RULES_EYES_3.md"""
import json,collections,random,base64
S2=open('eyes/s2.py').read().replace('/tmp/w2.py','eyes/w2.py'); exec(S2[:S2.index("UNSURE={26,28}")])
FP=os.environ['FP']; base=dict(D); big={n:dict(json.loads(l) for l in open(FP+f'/results/look_{n}_1280.jsonl')) for n in('old','all2','med1')}
one=lambda X:(lambda k:[dict(s=x[0],b=x[1:]) for x in slim(X[k])])
def setD(m): D.clear(); D.update(m); globals()['NM']=tuple(m)
KT=[k for _,_,_,k,_ in Q]
setD(base); f4=false(join); setD(big); f3=false(join); fo=false(one(base['old']))
same=lambda f,L:any(f[1]==g[1] and T.iou(f[2],g[2])>.3 for g in L)
U=[]
for f in [*f3[:60],*f4[:60],*fo[:40]]:
    if not same(f,U): U.append(f)
print('finds: three1280 60, four 60, old 40 ->',len(U),'places; also in f3 of f4:',sum(same(f,f3[:60]) for f in f4[:60]))
random.seed(int(os.environ.get('SEED','31'))); P_=[(k,b,'find') for _,k,b in U]
lab=[(k,b) for _,s,_,k,G in Q for c,b in G if c==2 and 16<=b[3]-b[1]<=60]; P_+=[(k,b,'known') for k,b in random.sample(lab,15)]
n=0
while n<20:
    _,s,_,k,G=random.choice(Q); im=cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/'+k),np.uint8),0).astype(np.float32); h=random.choice([18,22,28,36,46]); w=int(h*.42); x=random.randint(5,630-w); y=random.randint(120,260); b=[x,y,x+w,y+h]; A=im[y:y+h,x:x+w]
    if A.max()-np.median(im[y:y+h,max(x-2*w,0):x+3*w])<60: continue
    if any(T.iou(b,q[1:])>0 for X in(*base.values(),*big.values()) for q in X[k]) or any(T.iou(b,x_)>0 for _,x_ in G): continue
    P_.append((k,b,'nothing')); n+=1
random.shuffle(P_); SEQ={k:s for _,s,_,k,_ in Q}
def pic(k): return cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/'+k),np.uint8),0)
def crop(im,u,v,w,h,W,mark=None):
    s=W/w; H=int(h*s); o=cv2.warpAffine(im,np.float32([[s,0,W/2-u*s],[0,s,H/2-v*s]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=50).astype(np.float32); a,z=np.percentile(o,[1,99.7]); o=cv2.cvtColor((np.clip((o-a)/max(z-a,20),0,1)*255).astype(np.uint8),8)
    if mark:
        x0,y0,x1,y1=mark; p=[int((x0-u)*s+W/2)-5,int((y0-v)*s+H/2)-5,int((x1-u)*s+W/2)+5,int((y1-v)*s+H/2)+5]
        for X,Y,i,j in((p[0],p[1],1,1),(p[2],p[1],-1,1),(p[0],p[3],1,-1),(p[2],p[3],-1,-1)): cv2.line(o,(X,Y),(X+12*i,Y),(0,220,255),2); cv2.line(o,(X,Y),(X,Y+12*j),(0,220,255),2)
    return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',o,[1,85])[1]).decode()
I=[]
for k,b,_ in P_:
    im=pic(k); u,v=(b[0]+b[2])/2,(b[1]+b[3])/2; h=max(b[3]-b[1],16); i=int(k[6:-4]); nb=[f'image_{i+d:08d}.png' for d in(-1,1)]; cu,cv_=min(max(u,120),520),min(max(v,80),400)
    I.append([crop(im,u,v,h*2.2,h*2.2,380),crop(im,cu,cv_,240,160,720,b),*[crop(pic(q),cu,cv_,240,160,360) if SEQ.get(q)==SEQ[k] else '' for q in nb]])
json.dump(P_,open(os.environ.get('KEY','results/sheet3_key.json'),'w'))
html=open(os.environ.get('PAGE','eyes/eyes3_page.html')).read().replace('/*PICS*/[]',json.dumps(I)); open(os.environ['OUTH'],'w').write(html); print('places',len(P_),collections.Counter(p[2] for p in P_),'page MB',round(len(html)/1e6,1))
