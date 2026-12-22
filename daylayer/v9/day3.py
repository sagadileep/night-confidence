from day2 import *
from functools import lru_cache
g=np.load('ground.npz');G=(g['g'],g['o'])
@lru_cache(40)
def raw(i):return rgb(i),np.load(f'd/{i}.z.npy'),np.load(f'd/{i}.npz')['m']
def into(j,E):
    """day picture j seen from camera pose E"""
    im,z,m=raw(j);T=np.linalg.inv(E)@DT[j];P=(RY*z[...,None])@T[:3,:3].T.astype(np.float32)+T[:3,3].astype(np.float32);Z,U,V=warp(P,z);return cv2.remap(im,U,V,cv2.INTER_CUBIC,borderMode=1),Z,cv2.remap(m,U,V,1),U,V
if __name__=='__main__':
    so=ort.SessionOptions();so.intra_op_num_threads=2;lama=ort.InferenceSession('models/lama.onnx',so);t0=time.time();J=sorted(DT)
    for i in J:
        im,z,m=raw(i);out=im.astype(np.float32);z=z.copy();todo=(m>40);n0=todo.sum()
        if n0:
            # what is really behind: ground distance under the car, else distance from other pictures
            for d in(6,-6,10,16,-12,22,28,34,-20):
                j=i+d
                if j not in DT or todo.sum()<30:continue
                a,Z,mm,U,V=into(j,DT[i]);ok=todo&(Z<390)&(mm<8)&(U>4)&(V>4)&(U<W-5)&(V<H-5)
                ring=cv2.dilate(ok.astype(np.uint8),np.ones((41,41),np.uint8))*(m<40)*(Z<390)*(mm<8)*(abs(np.log(Z/z))<.1)
                if ok.sum()<20:continue
                k=ring>0;gn=np.ones(3) if k.sum()<200 else np.clip((np.median(im[k],0)+6)/(np.median(a[k],0)+6),.5,2);out[ok]=a[ok]*gn;z[ok]=Z[ok];todo&=~ok
            r=todo.sum();mk=cv2.dilate(todo.astype(np.uint8),np.ones((5,5),np.uint8))
            if r:
                x=cv2.resize(np.clip(out,0,255).astype(np.uint8),(512,512),interpolation=3)[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255;l=lama.run(None,{'image':x,'mask':(cv2.resize(mk*255,(512,512))>40).astype(np.float32)[None,None]})[0][0].transpose(1,2,0)[:,:,::-1];l=l*255 if l.max()<=1.5 else l;l=cv2.resize(l,(W,H),interpolation=cv2.INTER_CUBIC);a=cv2.GaussianBlur(mk.astype(np.float32),(0,0),1.5)[...,None];a=np.maximum(a,todo[...,None]);out=out*(1-a)+l*a
        cv2.imwrite(f'd/{i}.jpg',np.clip(out,0,255),[1,96]);np.save(f'd/{i}.y.npy',z.astype(np.float32))
        if i%20==0:print(i,int(n0),int(r) if n0 else 0,round(time.time()-t0),flush=True)
