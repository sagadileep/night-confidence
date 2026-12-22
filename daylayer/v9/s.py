import json,urllib.request as u,re,os,concurrent.futures as cf,time,cv2,numpy as np
A='https://huggingface.co/api/datasets/mskweon/sthereo-dataset/tree/main';B='https://huggingface.co/datasets/mskweon/sthereo-dataset/resolve/main/'
def ls(p):
    url=A+'/'+p+'?limit=1000';L=[]
    while url:
        r=u.urlopen(url,timeout=60);L+=json.load(r);m=re.search('<([^>]+)>; rel="next"',r.headers.get('Link') or '');url=m[1] if m else None
    return L
def get(p):
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p) or '.',exist_ok=True)
        for k in range(6):
            try:b=u.urlopen(B+p,timeout=60).read();open(p,'wb').write(b);break
            except Exception as e:time.sleep(3*(k+1))
    return p
if __name__=='__main__':
    I=json.load(open('idx.json')) if os.path.exists('idx.json') else {}
    for s in('kaist_afternoon','kaist_evening','snu_afternoon','snu_evening','valley_afternoon','valley_evening'):
        for k in('RGB','Thermal'):
            if s+'/'+k not in I:I[s+'/'+k]=[(x['path'].split('/')[-1],x['size']) for x in ls(s+'/'+k)]
        a=I[s+'/RGB'];print(s,len(a),a[0],a[-1],len(I[s+'/Thermal']),I[s+'/Thermal'][0])
    json.dump(I,open('idx.json','w'));rows=[]
    for s in('kaist_evening','snu_evening','valley_evening'):
        a=I[s+'/RGB'];n=[a[int(len(a)*q)][0] for q in np.linspace(.02,.98,15)]
        with cf.ThreadPoolExecutor(8) as x:P=list(x.map(lambda f:get(f'{s}/RGB/{f}'),n));
        with cf.ThreadPoolExecutor(8) as x:Q=list(x.map(lambda f:get(f'{s}/Thermal/{f}'),n))
        for p,q in zip(P,Q):
            i=cv2.imread(p);t=cv2.imread(q,-1) if os.path.exists(q) else None;m=i.mean()
            if t is None:t=np.zeros((4,5),np.uint8)
            if t.ndim==3:t=t[...,0]
            t=t.astype(np.float32);lo,hi=np.percentile(t,[1,99]);t=np.clip((t-lo)/max(hi-lo,1)*255,0,255).astype(np.uint8);h=170;g=np.hstack([cv2.resize(i,(388,h),interpolation=3),cv2.cvtColor(cv2.resize(t,(420,h)),8)]);cv2.putText(g,f'{s[:5]} {p[-10:-4]} {m:.0f}',(4,16),0,.5,(0,255,255),1);rows.append(g)
    print(i.shape,cv2.imread(Q[0],-1).shape,cv2.imread(Q[0],-1).dtype);cv2.imwrite('s.jpg',np.vstack([np.hstack(rows[k:k+3]) for k in range(0,45,3)]),[1,85])
