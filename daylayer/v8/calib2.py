from prep import *;import json,glob
SH={'front_left_camera':-.38,'left_camera':-.33,'front_right_camera':-.5,'right_camera':-.48,'front_camera':0.}
g=np.load('ground_012.npz');G=(g['g'],g['o'])
def ortho(c,f,ox,oy,sh=None,r=.02,n=(300,200),pt=0.):
    yy,xx=np.mgrid[0:n[0],0:n[1]].astype(np.float32);X=ox+xx*r;Y=oy+yy*r;Z=gz(G,X,Y);M=cam('012',c,f);M[:3,3]+=cam('012','front_camera',f)[:3,2]*(SH[c] if sh is None else sh)
    if pt:M[:3,:3]=M[:3,:3]@R.from_euler('x',pt,degrees=True).as_matrix()
    K=Kc('012',c);q=(np.stack([X,Y,Z],-1)-M[:3,3])@M[:3,:3];u=K[0]*q[...,0]/q[...,2]+K[2];v=K[1]*q[...,1]/q[...,2]+K[3];ok=(q[...,2]>1)&(u>2)&(u<1917)&(v>2)&(v<1077);m=np.load(f'p012/{c}_{f:02d}.npz')['m'];mm=cv2.remap(m,(u/2).astype(np.float32),(v/2).astype(np.float32),0)
    i=cv2.cvtColor(im(c,f),cv2.COLOR_BGR2GRAY);i=cv2.GaussianBlur(i,(0,0),1);o=cv2.remap(i,u.astype(np.float32),v.astype(np.float32),1).astype(np.float32);return o-cv2.GaussianBlur(o,(0,0),10),ok&(mm==0)
C={}
def im(c,f):
    if (c,f) not in C:C[c,f]=cv2.imread(f'p012/{c}_{f:02d}.jpg')
    return C[c,f]
def ncc(a,b,k):
    if k.mean()<.4:return None
    a,b=a[k],b[k];a=a-a.mean();b=b-b.mean();return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()+1)
if __name__=='__main__':
    D=np.arange(-1,1.01,.06)
    for back in(6,10):
        tot=np.zeros(len(D));nn=0;best=[]
        for f in range(15,78,6):
            o=cam('012','front_camera',f)[:3,3]
            for c,ox in(('front_left_camera',-5.5),('front_right_camera',1.),('front_right_camera',4.)):
                b,ob=ortho(c,f,o[0]+ox,o[1]+2.);r=[]
                for d in D:
                    a,oa=ortho('front_camera',f-back,o[0]+ox,o[1]+2.,d);q=ncc(a,b,oa&ob);r.append(np.nan if q is None else q)
                if np.isfinite(r).all():tot+=r;nn+=1;best.append((f,c[6:8],round(D[np.argmax(r)],2),round(max(r),2)))
        print('front seen',back,'frames earlier: best shift',D[tot.argmax()].round(2),tot.max()/nn,'zero',tot[len(D)//2]/nn);print(best)
