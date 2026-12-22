import os,glob,re,pickle,sys
src=open('dv_prep.py').read().split('N,D=load(NIGHT)')[0].replace("S,E=int(sys.argv[1]),int(sys.argv[2]); ","")
exec(src)
import torch;torch.set_num_threads(1)
big=YOLO('yolo11l-seg.pt');N,D=load(NIGHT),load(DAY);lut=(255*(np.arange(256)/255.)**.6).astype(np.uint8)
which=sys.argv[1]
if which=='night':
    out={}
    for i in range(140,237):
        im,st=img(NIGHT,N[i]['ts']),depth(NIGHT,N[i]['ts']);r=big.predict(cv2.LUT(im,lut),imgsz=1280,conf=.25,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0];o=[]
        if r.masks is not None:
            for m,c,cf,b in zip(r.masks.data.cpu().numpy(),r.boxes.cls,r.boxes.conf,r.boxes.xyxy): o.append((int(c),float(cf),b.tolist(),np.packbits(m>.5)))
        out[i]=(o,st.astype(np.float16))
    pickle.dump(out,open('prep/inst.pkl','wb'))
else:
    os.makedirs('prep2',exist_ok=True);J=sorted(int(re.findall(r'd(\d+)',f)[-1]) for f in glob.glob('prep/d*.npz'))
    for j in J:
        im,st=img(DAY,D[j]['ts']),depth(DAY,D[j]['ts']);r=big.predict(im,imgsz=1280,conf=.12,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0];m=np.zeros((H,W),np.uint8)
        if r.masks is not None:
            for q,b in zip(r.masks.data.cpu().numpy(),r.boxes.xyxy):
                q=(q>.5).astype(np.uint8)*255;h=int(b[3]-b[1]);k=max(9,h//9)|1;q=cv2.dilate(q,np.ones((k,k),np.uint8))
                e=max(3,int(h*.22));q=np.maximum(q,cv2.dilate(q,np.ones((e,1),np.uint8),anchor=(0,e-1)));m=np.maximum(m,q)
        cl=fill(im,m) if m.any() else im;z,rel,e=metric(cl,st,m);np.savez(f'prep2/d{j}.npz',im=cl,z=z,m=m)
print('done',which)
