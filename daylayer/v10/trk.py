from chk import *
def th(n):t=cv2.imread(f'{NS}/Thermal/{n:06d}.png',-1);return (t if t.ndim==2 else t[...,0]).astype(np.float32)
def blob(t,cx,cy,h):
    w=max(9,h*.75);X0,X1=int(max(0,cx-w)),int(min(640,cx+w+1));Y0,Y1=int(max(0,cy-h*.85-3)),int(min(258,cy+h*.85+4));s=t[Y0:Y1,X0:X1];S=cv2.resize(s,None,fx=6,fy=6,interpolation=cv2.INTER_CUBIC);bg=np.median(S);pk=np.percentile(S,99.3 if h<30 else 97);m=(S>bg+.42*(pk-bg)).astype(np.uint8);k,lb,st,ce=cv2.connectedComponentsWithStats(m)
    if k<2:return None
    a=[st[j,4]*np.exp(-(np.hypot(ce[j,0]-(cx-X0)*6,ce[j,1]-(cy-Y0)*6)/(h*3))**2) for j in range(1,k)];j=1+int(np.argmax(a));x,y,w,hh=st[j,:4];return X0+(x-.5)/6,Y0+(y-.5)/6,X0+(x+w-.5)/6,Y0+(y+hh-.5)/6,pk-bg
if __name__=='__main__':
    cx,cy,h=398,113,46;c={}
    for n in range(10367,10290,-1):
        q=blob(th(n),cx,cy,h)
        if q is None:print('lost',n);break
        x0,y0,x1,y1,k=q;c[n]=q;h=.6*h*.985+.4*(y1-y0)
        nx=(x0+x1)/2;cx=nx-(0 if n+1 not in c else np.clip((c[n+1][0]+c[n+1][2])/2-nx,-4,8)*.7);cy=(y0+y1)/2
        if n%4==3:M=NT[n];d=1.7*KT[1]/(y1-y0);f=foot(n,q);print(n,np.round(q,1),'size %.1f y %.1f'%(d,d+M[1,3]),'foot',None if f is None else round(f+M[1,3],1),flush=True)
