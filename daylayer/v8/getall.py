import remotezip,os,sys,threading,concurrent.futures as cf
U='https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip';S=sys.argv[1:]
w=[n for n in remotezip.RemoteZip(U).infolist() if n.filename.split('/')[1] in S and not n.is_dir()];L=threading.local()
def g(n):
    p='d/'+n.filename.replace('..','')
    if os.path.exists(p) and os.path.getsize(p)==n.file_size:return
    for k in range(5):
        try:
            if not hasattr(L,'z'):L.z=remotezip.RemoteZip(U)
            b=L.z.read(n.filename);os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').write(b);return
        except Exception as e:L.__dict__.pop('z',None);err=e
    print('fail',n.filename,err)
with cf.ThreadPoolExecutor(12) as x:list(x.map(g,w))
print('done')
