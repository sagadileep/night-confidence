from calib2 import *;from scipy.optimize import minimize
A=[]
for f,cx,cy,c in((27,-6+90*.03,1+145*.03,'front_left_camera'),(57,-6+90*.03,1+180*.03,'front_left_camera'),(57,-6+385*.03,1+110*.03,'front_right_camera')):
    o=cam('012','front_camera',f)[:3,3];A.append((f,o[0]+cx-1.6,o[1]+cy-2,c))
def orth(c,f,x,y,s,p,yw):
    yy,xx=np.mgrid[0:200,0:160].astype(np.float32);X=x+xx*.02;Y=y+yy*.02;Z=gz(G,X,Y);M=cam('012',c,f);M[:3,3]+=cam('012','front_camera',f)[:3,2]*s;M[:3,:3]=M[:3,:3]@R.from_euler('xy',[p,yw],degrees=True).as_matrix();K=Kc('012',c);q=(np.stack([X,Y,Z],-1)-M[:3,3])@M[:3,:3];u=K[0]*q[...,0]/q[...,2]+K[2];v=K[1]*q[...,1]/q[...,2]+K[3];ok=(q[...,2]>1)&(u>2)&(u<1917)&(v>2)&(v<1077)
    g=im(c,f);o=cv2.remap(cv2.GaussianBlur(cv2.cvtColor(g,cv2.COLOR_BGR2GRAY),(0,0),1.5),u.astype(np.float32),v.astype(np.float32),1).astype(np.float32);o=cv2.GaussianBlur(o,(0,0),BL);return o-cv2.GaussianBlur(o,(0,0),25),ok
def cost(q,ver=0):
    r=[]
    for f,x,y,c in A:
        b,ob=orth(c,f,x,y,SH[c],0,0)
        for bk in(3,5,7,10,14):
            a,oa=orth('front_camera',f-bk,x,y,*q);v=ncc(a,b,oa&ob)
            if v is not None:r.append(v)
            if ver:print(f,c[6:11],bk,None if v is None else round(float(v),2))
    return -np.mean(r)
for BL in(8,4,2):
    q=np.array([-.4,0,0]) if BL==8 else r.x
    r=minimize(cost,q,method='Nelder-Mead',options=dict(initial_simplex=[q,q+[-.4,0,0],q+[0,.4,0],q+[0,0,.4]],xatol=.005,fatol=1e-4));print(BL,r.x.round(3),r.fun)
cost(r.x,1);print('before',cost([0,0,0]))
