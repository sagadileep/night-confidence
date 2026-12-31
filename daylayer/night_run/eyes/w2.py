import sys,os,json,math,collections,cv2,zipfile
sys.path.insert(0,os.getcwd());import numpy as np,teach_night as T
RES=os.environ['RES'];NM=('old','all1','all2','med1');lo=lambda p:math.log(min(max(p,.01),.99)/(1-min(max(p,.01),.99)))
D={n:dict(json.loads(l) for l in open(f'{RES}/look_{n}.jsonl')) for n in NM}
def slim(X):
    R=[]
    for x in sorted(X,key=lambda x:-x[0]):
        if all(T.iou(x[1:],a[1:])<.5 for a in R):R.append(x)
    return R
def join(k):
    C=[]
    for n in NM:
        for x in slim(D[n][k]):
            m=max(((T.iou(x[1:],c['b']),i) for i,c in enumerate(C) if n not in c),default=(0,0))
            if m[0]>=.45:C[m[1]][n]=x[0]
            else:C.append({'b':x[1:],n:x[0]})
    for c in C:c['s']=1/(1+math.exp(-sum(lo(c.get(n,.02)) for n in NM)/4))
    return C
Z_,Q=T.traffic();Z=Z_
F=[]
for _,s,_,k,G in Q:
    for c in sorted(join(k),key=lambda c:-c['s']):
        b=c['b']
        if not any(T.iou(b,x)>.1 or T.on(b,x) or (x[0]<=(b[0]+b[2])/2<=x[2] and x[1]<=(b[1]+b[3])/2<=x[3]) for _,x in G):F.append((c['s'],s,k,b,[c.get(n,0) for n in NM]))
F.sort(key=lambda f:-f[0])
WIT=collections.defaultdict(list); fit=[]
for p in('test','train'):
    A,V=[json.load(Z.open(f'detection_dataset/metadata/{c}_{p}.json')) for c in('ir','vis')]; iname={i['id']:i['file_name'] for i in A['images']}; og=collections.defaultdict(dict); al=collections.defaultdict(dict); va=collections.defaultdict(list)
    for q in A['annotations']: og[q['image_id']][q['id']]=q
    for q in A['annotations_aligned']: al[q['image_id']][q['id']]=q
    for q in V['annotations_aligned']:
        if q['category_id'] in(2,3,6): va[q['image_id']].append(q['bbox'])
    ds={i['id']:i['sequence_id'] for i in A['images'] if i['time_of_day']=='night'}
    for d in set(ds.values()):
        X,Y=[],[]
        for i in ds:
            if ds[i]!=d: continue
            for k in set(og[i])&set(al[i]):
                a_,b_=og[i][k]['bbox'],al[i][k]['bbox']
                if og[i][k]['category_id']==al[i][k]['category_id'] and a_[0]>5 and a_[1]>5 and a_[0]+a_[2]<634 and a_[1]+a_[3]<474: X.append([b_[0]+b_[2]/2,b_[1]+b_[3]/2,1]); Y.append([a_[0]+a_[2]/2,a_[1]+a_[3]/2])
        if len(X)<30: print('drive',d,p,'no way from one picture to the other',len(X)); continue
        X,Y=np.array(X),np.array(Y); k=np.ones(len(X),bool)
        for _ in range(8): c=np.linalg.lstsq(X[k],Y[k],rcond=None)[0]; e=np.abs(X@c-Y).max(1); k=e<3*np.median(e[k])+.5
        fit.append((d,p,len(X),round(float(np.median(e)),2),round(100*float(k.mean()))))
        for i in ds:
            if ds[i]==d:
                for x,y,w,h in va[i]: q0,q1=np.array([x,y,1])@c,np.array([x+w,y+h,1])@c; WIT[iname[i]].append([*q0,*q1])
print('\nway from the common picture to the heat picture: drive, part, labels used, usual error in points, share fitting',fit)

iou=T.iou
hit=[any(T.iou(f[3],[g[0]-3,g[1]-3,g[2]+3,g[3]+3])>.15 or T.on(f[3],g,6.) for g in WIT[f[2]]) for f in F[:60]]
print('confirmed by the people marked in the normal camera, strongest 60:',[i for i,h in enumerate(hit) if h])
E=[i for i,f in enumerate(F[:60]) if f[3][0]<3 or f[3][2]>637];print('at the edge of the picture',E)
A={}
for p in('test','train'):
    for q in json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json'))['images']:A[q['file_name']]=q['visible_image']
N=Z.namelist();nm={n.rsplit('/',1)[1]:n for n in N if n.startswith('detection_dataset/visible_aligned/')};ni={n.rsplit('/',1)[1]:n for n in N if n.startswith('detection_dataset/infrared_aligned/')};print(len(nm),len(ni),list(nm)[:1])
T_=[]
rd=lambda n:cv2.imdecode(np.frombuffer(Z.read(n),np.uint8),1)
def cut(im,b,k=1.):
    H_,W_=im.shape[:2];x0,y0,x1,y1=b;h=max(y1-y0,24)*1.3;u,v=(x0+x1)/2,(y0+y1)/2;M=np.float32([[200/(2*h),0,100-u*200/(2*h)],[0,200/(2*h),100-v*200/(2*h)]]);o=cv2.warpAffine(im,M,(200,200),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(60,30,30));q=100/h;cv2.rectangle(o,(int((x0-u)*q+100)-3,int((y0-v)*q+100)-3),(int((x1-u)*q+100)+3,int((y1-v)*q+100)+3),(0,220,255),1);return o
def wide(im,b):
    o=cv2.resize(im,(267,200),interpolation=cv2.INTER_AREA);k=267/im.shape[1];cv2.rectangle(o,(int(b[0]*k)-4,int(b[1]*k)-4),(int(b[2]*k)+4,int(b[3]*k)+4),(0,220,255),2);return o
for i,f in enumerate(F[:30]):
    im=rd('detection_dataset/infrared/'+f[2]);t=np.hstack([cut(im,f[3]),wide(im,f[3])]);vi=A.get(f[2]);v=rd(nm[vi]) if vi in nm else np.zeros((480,640,3),np.uint8);v=cv2.convertScaleAbs(v,alpha=1.6,beta=10);t=np.hstack([t,cv2.resize(v,(267,200),interpolation=cv2.INTER_AREA)]);t=cv2.copyMakeBorder(t,34,8,4,4,cv2.BORDER_CONSTANT,value=(35,30,28));cv2.putText(t,str(i+1),(8,26),cv2.FONT_HERSHEY_DUPLEX,.95,(255,255,255),1,cv2.LINE_AA);T_.append(t)
cv2.imwrite('../Is_this_a_person_PRIVATE.png',np.vstack([np.hstack(T_[r:r+3]) for r in range(0,30,3)]));json.dump([[f[0],f[2],f[3]] for f in F[:60]],open('results/strong_false.json','w'))
