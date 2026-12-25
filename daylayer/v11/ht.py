import urllib.request as u,io,time
D='https://huggingface.co/datasets/Voxel51/cmht-autonomous-driving/resolve/main/data/'
class F:
    """a big remote file, read in pieces"""
    def __init__(s,n,bs=1<<20):
        s.url=D+n;s.p=0;s.bs=bs;s.c={};r=u.urlopen(u.Request(s.url,method='HEAD'),timeout=60);s.n=int(r.headers['Content-Length'])
    def seekable(s):return True
    def readable(s):return True
    def tell(s):return s.p
    def seek(s,o,w=0):s.p=[0,s.p,s.n][w]+o;return s.p
    def get(s,a,b):
        for k in range(7):
            try:return u.urlopen(u.Request(s.url,headers={'Range':f'bytes={a}-{b-1}'}),timeout=90).read()
            except Exception as e:time.sleep(2*(k+1))
        raise RuntimeError('download')
    def read(s,n=-1):
        n=s.n-s.p if n<0 else min(n,s.n-s.p)
        if n<=0:return b''
        if n>=s.bs:b=s.get(s.p,s.p+n)
        else:
            k=s.p//s.bs;o=b''
            while k*s.bs<s.p+n:
                if k not in s.c:
                    if len(s.c)>60:s.c.pop(next(iter(s.c)))
                    s.c[k]=s.get(k*s.bs,min(s.n,(k+1)*s.bs))
                o+=s.c[k];k+=1
            a=s.p-(s.p//s.bs)*s.bs;b=o[a:a+n]
        s.p+=len(b);return b
