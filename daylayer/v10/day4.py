from day3 import *
def main():
    so=ort.SessionOptions();so.intra_op_num_threads=2;lama=ort.InferenceSession('models/lama.onnx',so);t0=time.time()
    for i in sorted(DT):
        pass
        if os.path.exists(f'd/{i}.ok') or not os.path.exists(f'd/{i}.m.jpg'):continue
        im,z,m=raw(i);b=cv2.dilate((m>40).astype(np.uint8),np.ones((5,5),np.uint8));b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8));n,lb,st,_=cv2.connectedComponentsWithStats(b)
        big=cv2.imread(f'd/{i}.m.jpg').astype(np.float32);zb=np.load(f'd/{i}.y.npy').astype(np.float32);out=im.astype(np.float32).copy();z=z.copy();gd=prep.gdepth(G,DT[i],RY)
        for k in range(1,n):
            x,y,w,h,a=st[k];c=lb==k
            hole=np.load(f'd/{i}.t.npz')['r'][c].mean();lead=abs(x+w/2-650)<170 and y+h>300
            if a>30000 or (not lead and hole<.12 and w>.7*h):   # seen in other pictures: use the real thing
                al=np.maximum(cv2.GaussianBlur(c.astype(np.float32),(0,0),1.5),c)[...,None];out=out*(1-al)+big*al;z[c]=zb[c];continue
            s=int(max(w,h)*2.6);s=min(max(s,150),H);x0=int(np.clip(x+w/2-s/2,0,W-s));y0=int(np.clip(y+h/2-s/2,0,H-s));q=np.clip(out[y0:y0+s,x0:x0+s],0,255).astype(np.uint8);mk=b[y0:y0+s,x0:x0+s]
            X=cv2.resize(q,(512,512),interpolation=cv2.INTER_CUBIC)[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255;l=lama.run(None,{'image':X,'mask':(cv2.resize(mk*255,(512,512))>40).astype(np.float32)[None,None]})[0][0].transpose(1,2,0)[:,:,::-1];l=l*255 if l.max()<=1.5 else l;l=cv2.resize(np.ascontiguousarray(l,np.float32),(s,s),interpolation=3)
            c2=(c[y0:y0+s,x0:x0+s]).astype(np.float32);al=np.maximum(cv2.GaussianBlur(c2,(0,0),1.5),c2)[...,None];out[y0:y0+s,x0:x0+s]=q*(1-al)+l*al;z[c]=np.where(np.isfinite(gd[c])&(gd[c]<120),gd[c],400)
        # no pepper in the far distance
        far=(z>75)&(np.arange(H)[:,None]<300);z=np.where(cv2.morphologyEx(far.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))&~far&(cv2.medianBlur(z.astype(np.float32),5)>75),400,z)
        cv2.imwrite(f'd/{i}.jpg',np.clip(out,0,255).astype(np.uint8),[1,96]);np.save(f'd/{i}.y.npy',z.astype(np.float16))
        open(f'd/{i}.ok','w').close()
        if i%30==0:print(i,n-1,round(time.time()-t0),flush=True)
main()
