"""outlines of real animals and people, 160 px high, with a soft picture of the light on them. usage: python shapes.py src_folder out.npz"""
import sys,io,json,zipfile,random,collections,numpy as np,cv2,pyarrow.parquet as pq
S,OUT=sys.argv[1:3]; random.seed(1); R=[]
def save():
    o=lambda j: np.array([None]*len(R),object); M,G=o(0),o(1)
    for i,r in enumerate(R): M[i],G[i]=r[0],r[1]
    np.savez_compressed(OUT,M=M,G=G,K=np.array([r[2] for r in R])); print('saved',len(R),flush=True)
def add(m,g,kind):
    m=(m>0).astype(np.uint8); y,x=np.where(m)
    if len(y)<600: return
    y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1; m=m[y0:y1,x0:x1]; h,w=m.shape
    if not .35<w/h<3.2: return
    k=160/h; W=max(int(w*k),8); M=cv2.resize(m*255,(W,160),interpolation=cv2.INTER_AREA)
    if g is None: G=np.full_like(M,128)
    else: g=g[y0:y1,x0:x1]; v=g[m>0]; lo,hi=np.percentile(v,[3,97]); G=cv2.resize(np.clip((g.astype(float)-lo)/max(hi-lo,10)*255,0,255).astype(np.uint8),(W,160),interpolation=cv2.INTER_AREA)
    R.append((M,G,kind))
d=json.load(zipfile.ZipFile(S+'/ann.zip').open('annotations/instances_train2017.json')); C={x['id']:x['name'] for x in d['categories']}; I={i['id']:i for i in d['images']}; by=collections.defaultdict(list)
for a in d['annotations']:
    if a['iscrowd'] or a['area']<5000 or len(a['segmentation'])>1: continue
    x,y,w,h=a['bbox']; i=I[a['image_id']]
    if x<3 or y<3 or x+w>i['width']-3 or y+h>i['height']-3: continue
    by[C[a['category_id']]].append(a)
for n,k in dict(horse=600,cow=600,sheep=500,dog=600,bear=250,zebra=200,person=900).items():
    L=by[n]; random.shuffle(L); print(n,len(L))
    for a in L[:k]:
        i=I[a['image_id']]; m=np.zeros((i['height'],i['width']),np.uint8); cv2.fillPoly(m,[np.array(a['segmentation'][0]).reshape(-1,2).round().astype(int)],1); add(m,None,n)
save()
from ultralytics import SAM
sam=SAM(S+'/mobile_sam.pt'); W={'red_deer','roe_deer','white_tailed_deer','red_brocket_deer','White_Tailed_Deer','wild_boar','collared_peccary','mouflon'}; n=collections.Counter()
for f in ('mct','ena_0'):
    p=pq.ParquetFile(f'{S}/{f}.parquet'); N=json.loads(p.metadata.metadata[b'huggingface'])['info']['features']['objects']['category']['feature']['names']
    for b in p.iter_batches(batch_size=32):
        for r in b.to_pylist():
            o=r['objects']; K=[(N[c],bb) for c,bb in zip(o['category'],o['bbox']) if N[c] in W]
            if not K or (f!='mct' and random.random()<.5): continue
            im=cv2.imdecode(np.frombuffer(r['image']['bytes'],np.uint8),1)
            if im is None: continue
            s=1024/max(im.shape[:2]); im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); H,Q=im.shape[:2]; B=[[x*s,y*s,(x+w)*s,(y+h)*s] for _,(x,y,w,h) in K]; J=[j for j,q in enumerate(B) if q[0]>4 and q[1]>4 and q[2]<Q-4 and q[3]<H-4 and q[3]-q[1]>50]
            if not J: continue
            M=sam(im,bboxes=[B[j] for j in J],verbose=False)[0].masks
            if M is None: continue
            g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            for j,m in zip(J,M.data.cpu().numpy().astype(np.uint8)):
                q=B[j]; c=cv2.connectedComponentsWithStats(m)[2]; a=c[1:,4]
                if not len(a) or a.max()<.25*(q[2]-q[0])*(q[3]-q[1])*.9: continue
                l=cv2.connectedComponents(m)[1]; add(l==1+a.argmax(),g,K[j][0]); n[K[j][0]]+=1
    print(f,dict(n),flush=True); save()
