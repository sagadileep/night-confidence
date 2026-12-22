import json;import prep;from prep import *
p=np.load('cl_012.npy');p=p[p[:,2]>.35];SH_=np.arange(-1.1,.31,.05);out={}
for c in CAM[1:]:
    fs=list(range(0,80,2));cost=[]
    for f in fs:
        im=cv2.GaussianBlur(cv2.resize(cv2.imread(f'D/012/camera/{c}/{f:02d}.jpg'),(W,H),interpolation=cv2.INTER_AREA),(0,0),1.2).astype(np.float32).mean(2);gx=abs(cv2.Sobel(im,cv2.CV_32F,1,0));gx=np.minimum(gx/(cv2.GaussianBlur(gx,(0,0),25)+4),4);gx=cv2.GaussianBlur(gx,(0,0),1.5);gx-=cv2.GaussianBlur(gx,(0,0),15);gx[np.load(f'p012/{c}_{f-f%3 if "t_" in c and c[:2] in("le","ri") else f:02d}.npz')['m']>0]=0 if c in('front_left_camera','front_right_camera') else gx[0,0]
        M=cam0('012',c,f);F=cam0('012','front_camera',f)[:3,2];K=Kc('012',c);near=p[(np.linalg.norm(p[:,:2]-M[:2,3],axis=1)<25)];row=[]
        for d in SH_:
            N=M.copy();N[:3,3]+=F*d;I=np.linalg.inv(N);q=near[:,:3]@I[:3,:3].T+I[:3,3];q=q[q[:,2]>1.5];u=((K[0]*q[:,0]/q[:,2]+K[2])/2).astype(int);v=((K[1]*q[:,1]/q[:,2]+K[3])/2).astype(int);k=(u>=0)&(u<W)&(v>=0)&(v<H);S=np.full((H,W),60,np.float32);o=np.argsort(-q[k,2]);S[v[k][o],u[k][o]]=q[k,2][o];S=cv2.erode(S,np.ones((5,3),np.uint8));e=np.clip(abs(cv2.Sobel(np.log(S),cv2.CV_32F,1,0,ksize=3)),0,2.5);e=cv2.GaussianBlur(e,(0,0),1);row.append((e*gx).sum()/np.sqrt((e**2).sum()+1))
        cost.append(row)
    C=np.array(cost);C=C-C.mean(1,keepdims=True);from scipy.ndimage import gaussian_filter1d
    t=gaussian_filter1d(C,4,axis=0,mode='nearest');j=SH_[t.argmax(1)];j=gaussian_filter1d(j,3,mode='nearest');out[c]=np.interp(range(80),fs,j).round(3).tolist();print(c,j[::4].round(2),flush=True)
json.dump(out,open('shift_f.json','w'))
