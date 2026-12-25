"""tonight's own picture, calmer and brighter: shadows lifted, headlights dimmed, noise reduced"""
from trk import *;import sys,os
def enhance(im):
    im=cv2.fastNlMeansDenoisingColored(im,None,4,8,5,15);f=(im.astype(np.float32)/255)**2.2;L=f.max(2);s=cv2.resize(np.log(L+.004),(320,140),interpolation=3)
    for _ in range(2):s=cv2.bilateralFilter(s,-1,1.1,9)
    B=np.exp(cv2.resize(cv2.GaussianBlur(s,(0,0),1.5),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_CUBIC));T=.40*(B/(B+.045))*(1/(1+B*1.2))+.03;g=np.clip(T/(B+.005),.17,11);o=f*g[...,None];o=o/(1+.75*np.maximum(o.max(2,keepdims=True)-.35,0));Y=o@np.array([.0722,.7152,.2126],np.float32);o=Y[...,None]+(o-Y[...,None])*np.clip(1.15-.05*g,.75,1.1)[...,None]
    o=np.clip(o,0,1)**(1/2.2)*255;b=cv2.GaussianBlur(o,(0,0),1.4);return np.clip(o+.45*(o-b),0,255).astype(np.uint8)
def plates(im,cars):
    for c in cars:
        x0,y0,x1,y1=c['b'];w,h=x1-x0,y1-y0
        if h<34 or w/h>2.3:continue
        a=[int(max(0,x0+.12*w)),int(max(0,y0+.42*h)),int(min(1280,x1-.12*w)),int(min(560,y0+.92*h))]
        if a[2]-a[0]<8 or a[3]-a[1]<6:continue
        r=im[a[1]:a[3],a[0]:a[2]];g=cv2.cvtColor(r,6).astype(np.float32);l=cv2.GaussianBlur(g,(0,0),max(3,.05*w));m=((g>l+14)|(g>205)).astype(np.uint8);n_,lb,st,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,5),np.uint8)));M=np.zeros(g.shape,np.float32)
        for k in range(1,n_):
            X,Y,W_,H_,A=st[k]
            if .06*w<W_<.45*w and .02*h<H_<.28*h and 1.1<W_/H_<5.5:p=3+int(.02*w);M[max(0,Y-p):Y+H_+p,max(0,X-p):X+W_+p]=1
        M=cv2.GaussianBlur(M,(0,0),2)[...,None];r[:]=(r*(1-M)+cv2.GaussianBlur(r,(0,0),max(4,.035*w))*M).astype(np.uint8)
    return im
if __name__=='__main__':
    p=int(sys.argv[1])
    for k,t in enumerate(F):
        if k%2!=p or os.path.exists(f'e/{t}.jpg'):continue
        im=plates(cv2.imread(f'{n}/cam/{t}.jpg')[:560].copy(),ST[t]['cars']);cv2.imwrite(f'e/{t}.r.jpg',im,[1,96]);cv2.imwrite(f'e/{t}.jpg',enhance(im),[1,96])
