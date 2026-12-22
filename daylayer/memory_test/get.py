import remotezip,os,concurrent.futures as cf,sys,threading
U='https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip'
z=remotezip.RemoteZip(U);N=z.infolist();print(len(N),[n.filename for n in N if n.filename.count('/')<4][:8])
w=[n for n in N if 'annotations/cuboids/' in n.filename and n.filename.endswith('.gz') or 'camera/front_camera/' in n.filename and n.filename.endswith('.json') or n.filename.endswith('meta/gps.json') or n.filename.endswith('meta/timestamps.json')]
print(len(w),sum(n.compress_size for n in w)/1e6,'MB');cub=[n for n in w if 'cuboids' in n.filename];seq=sorted({n.filename.split('annotations')[0] for n in cub});print(len(seq))
L=threading.local()
def g(n):
    p='d/'+n.filename.replace('..','')
    if os.path.exists(p):return 0
    for k in range(4):
        try:
            if not hasattr(L,'z'):L.z=remotezip.RemoteZip(U)
            b=L.z.read(n.filename);os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').write(b);return len(b)
        except Exception as e:
            L.__dict__.pop('z',None);err=e
    print('fail',n.filename,err);return 0
with cf.ThreadPoolExecutor(12) as x:
    t=0
    for k,s in enumerate(x.map(g,w)):
        t+=s
        if k%500==0:print(k,round(t/1e6),flush=True)
print('done')
