"""which teaching roads without animals fool the detector? They are shown more often. usage: python hard.py out nz inp steps detector.pt"""
import sys,os,json,torch,teach2 as T
net=torch.load(sys.argv[5],map_location='cpu',weights_only=False)['model'].float().eval().to(T.DEV); R=T.Lazy(('roads','roads2','roads3')); H=[]; n=int(os.environ.get('TINY','0')) or len(R)
with torch.no_grad():
    for i in range(0,n,256): D=T.run(net,[R[k] for k in range(i,min(i+256,n))],.1); H+=[(max(q[0] for q in d),i+k) for k,d in enumerate(D) if any(T.stands(q) for q in d)]
f=T.OUT+'/sort.json'; o=json.load(open(f)) if os.path.exists(f) else dict(drop=[]); o['hard']=[i for q,i in H]; json.dump(o,open(f,'w')); print('roads without animals',n,'of these fool it',len(H),'strongly',sum(q>.25 for q,_ in H),flush=True)
