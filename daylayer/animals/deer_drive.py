"""a recorded drive with real deer (heat pictures from Poland, MIT licence) standing beside the road. The deer are set in afterwards, and the title says so.
usage: python deer_drive.py drive_folder polish_repo out_folder"""
import sys,os,json,shutil,numpy as np,cv2; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','live'),os.path.dirname(os.path.abspath(__file__))]
from brain import Drive,GROUND; from compose import paste; SRC,PO,OUT=sys.argv[1:4]
shutil.copytree(SRC,OUT,dirs_exist_ok=True); m=json.load(open(OUT+'/meta.json')); m['title']='Deer beside a dark road (deer set in)'; m['name']='deer/'+m['name']; m['source']+='; deer: Popek and others, MIT licence'; json.dump(m,open(OUT+'/meta.json','w')); d=Drive(SRC); g=np.random.default_rng(2)
def cut(n):
    c=cv2.imread(f'{PO}/HOG-SVM/128x128/deer/{n}',0); b=float(np.median(np.r_[c[0],c[-1],c[:,0],c[:,-1]])); t=float(np.percentile(c,99)); q=(cv2.GaussianBlur(c,(3,3),0)>b+.28*(t-b)).astype(np.uint8); l,s=cv2.connectedComponentsWithStats(q)[1:3]; q=(l==1+s[1:,4].argmax()); y,x=np.where(q); k=np.s_[y.min():y.max()+1,x.min():x.max()+1]; return np.clip((c[k].astype(np.float32)-b)/(t-b),.1,1.1),cv2.GaussianBlur(q[k].astype(np.float32),(0,0),.8)
N=sorted(os.listdir(PO+'/HOG-SVM/128x128/deer')); W=d.pose
# (picture, place: metres along the drive from picture k, metres beside the way (left plus), height)
HERD=[(4,24,48.,-4.6,1.3),(12,24,51.,-6.2,1.2),(1,72,40.,4.8,1.3)]
place=[]
for n,k,s,e,t in HERD:
    p=np.array([(np.linalg.inv(W[k])@q)[:3,3] for q in W[k:]]); a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
    if s>a[-1]: i=len(p)-1; h=p[-1,:2]-p[-4,:2]; h/=np.linalg.norm(h); c=p[-1,:2]+h*(s-a[-1])
    else: i=int(np.searchsorted(a,s)); c=p[i,:2]; h=p[min(i+2,len(p)-1),:2]-p[max(i-2,0),:2]; h/=np.linalg.norm(h)
    X=np.array([c[0]-h[1]*e,c[1]+h[0]*e,GROUND]); place.append((cut(N[n]),(W[k]@np.append(X,1))[:3],t))
B=[]
for k in range(d.n):
    th=cv2.imread(d.file('thermal',k),0).astype(np.float32); rgb=cv2.imread(d.file('rgb',k)).astype(np.float32); L=[]
    for (H,M),X,t in sorted(place,key=lambda q:-np.linalg.norm(np.linalg.inv(W[k])[:3,:3]@q[1])):
        q=(np.linalg.inv(W[k])@np.append(X,1))[:3]
        if q[0]<3 or q[0]>120: continue
        u,v,z=d.proj(q); b=paste(th,H,M,u,v,d.Kt[1,1]*t/z,45,g,blur=.6)
        if b: L.append([round(float(np.hypot(*q[:2])),1),*map(int,b)])
        U,V,zc=d.proj(q,'c'); light=70*np.exp(-zc/9.)
        for c,f in enumerate((.55,.7,.8)): paste_=rgb[...,c]; y=paste_.copy(); paste(y,H*.4+.5,M,U,V,d.Kc[1,1]*t/zc,light*f,np.random.default_rng(1),blur=1.5); rgb[...,c]=y
    B.append(L); cv2.imwrite(f"{OUT}/thermal/{k:03d}{m['ext']['thermal']}",np.clip(th,0,255).astype(np.uint8)); cv2.imwrite(f"{OUT}/rgb/{k:03d}{m['ext']['rgb']}",np.clip(rgb,0,255).astype(np.uint8))
json.dump(B,open(OUT+'/deer.json','w')); print([(k,b) for k,b in enumerate(B)][::12])
