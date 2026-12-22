from base import *;import onnxruntime as ort,time,torch;torch.set_num_threads(2)
from ultralytics import YOLO
os.makedirs('d',exist_ok=True);so=ort.SessionOptions();so.intra_op_num_threads=2
dav=ort.InferenceSession('models/dav2s.onnx',so);seg=YOLO('/home/claude/dayl/yolo11l-seg.pt');t0=time.time()
def mono(im):
    x=cv2.cvtColor(cv2.resize(im,(1148,504),interpolation=3),4)/255.;x=((x-[.485,.456,.406])/[.229,.224,.225]).transpose(2,0,1)[None].astype(np.float32);return cv2.resize(dav.run(None,{'pixel_values':x})[0][0],(W,H),interpolation=1)
for i in sorted(DT):
    if os.path.exists(f'd/{i}.npz'):continue
    im=cv2.imread(f'{DS}/RGB/{i:06d}.png');r=seg.predict(im,imgsz=1280,conf=.12,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0];m=np.zeros((H,W),np.uint8)
    if r.masks is not None:
        for q,b in zip(r.masks.data.cpu().numpy(),r.boxes.xyxy.cpu().numpy()):
            q=(q>.5).astype(np.uint8)*255;h=int(b[3]-b[1]);k=max(5,h//9)|1;q=cv2.dilate(q,np.ones((k,k),np.uint8));e=max(3,int(h*.22));m|=q|cv2.dilate(q,np.ones((e,1),np.uint8),anchor=(0,e-1))
    np.savez(f'd/{i}.npz',m=m,d=mono(im).astype(np.float32))
    if i%20==0:print(i,round(time.time()-t0),flush=True)
