"""Tonight's objects, with memory. A detector alone drops people in single frames, and in a day view a dropped person VANISHES.
So every mask is also carried forward from earlier frames with optical flow (past frames only, as a live system would have to)."""
import numpy as np,cv2
from ultralytics import YOLO
import os,sys
lut=(255*(np.arange(256)/255.)**.6).astype(np.uint8);A,B=140,237
H,W=384,640
HORIZON=228   # a car or person on the road must reach below the horizon
def detect():
    seg=YOLO('yolo11l-seg.pt');D={}
    for i in range(A,B):
        im=np.load(f'prep/n{i}.npz')['im'];car=np.zeros((H,W),np.uint8);weak=car.copy();ppl=car.copy()
        for src in(im,cv2.LUT(im,lut)):
            r=seg.predict(src,imgsz=1280,conf=.12,classes=[0,1,2,3,5,7],retina_masks=True,verbose=False)[0]
            if r.masks is None: continue
            for m,c,cf in zip(r.masks.data.cpu().numpy(),r.boxes.cls,r.boxes.conf):
                t=(ppl if cf>=.3 else weak) if int(c) in(0,1,3) else car
                if t is not car or cf>=.2: t[m>.5]=255
        D[i]=(cv2.LUT(im,lut),car,weak,ppl)
    np.savez('prep/raw_masks.npz',**{f'{k}{i}':D[i][n] for i in D for n,k in((1,'c'),(2,'w'),(3,'p'))})
if not os.path.exists('prep/raw_masks.npz') or '--detect' in sys.argv: detect()
R=np.load('prep/raw_masks.npz')
def ground(m):
    k,l,st,_=cv2.connectedComponentsWithStats((m>0).astype(np.uint8)); o=np.zeros_like(m)
    for q in range(1,k):
        if st[q,1]+st[q,3]>=HORIZON and st[q,4]<.4*H*W: o[l==q]=255
    return o
D={i:(cv2.LUT(np.load(f'prep/n{i}.npz')['im'],lut),*[ground(R[f'{k}{i}']) for k in 'cwp']) for i in range(A,B)}
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);g=lambda i:cv2.cvtColor(D[i][0],cv2.COLOR_BGR2GRAY)
V,U=np.mgrid[0:H,0:W].astype(np.float32);hp=[];hc=[];saved=0;n=0
for i in range(A,B):
    _,car,weak,ppl=D[i];cp=np.zeros((H,W),np.uint8);cc=cp.copy()
    if i>A:
        f=dis.calc(g(i),g(i-1),None);pull=lambda m:cv2.remap(m,U+f[...,0],V+f[...,1],cv2.INTER_NEAREST)
        hp=[pull(m) for m in hp][-3:];hc=[pull(m) for m in hc][-1:]
        for m in hp: cp|=m
        for m in hc: cc|=m
    # a weak detection counts as a person where memory agrees
    k,l=cv2.connectedComponents((weak>0).astype(np.uint8));P=ppl.copy();C=car.copy()
    for q in range(1,k):
        z=l==q
        (P if (cp[z]>0).mean()>.5 or (ppl[z]>0).mean()>.5 else C)[z]=255
    if (cp>0).sum()>150:
        n+=1; saved+=((P>0)&(cp>0)).sum()<.25*(cp>0).sum()
    a=dict(np.load(f'prep/n{i}.npz'));a['ppl']=cv2.morphologyEx(P|cp,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));a['car']=C|cc;
    if i<B-1: a['ff']=cv2.resize(dis.calc(g(i),g(i+1),None),(W//2,H//2)).astype(np.float16)
    if i>A: a['fb']=cv2.resize(f,(W//2,H//2)).astype(np.float16)
    np.savez(f'prep/n{i}.npz',**a)
    hp.append(P);hc.append(C)
print('frames with someone remembered',n,'| of those, mostly lost by the detector alone',saved)
