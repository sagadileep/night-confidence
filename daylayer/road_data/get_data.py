"""Night Confidence: loads three open sets of heat pictures from roads. Only the heat pictures are taken out of the big files, the normal photos stay where they are.
Closing the window is fine: the next start goes on where it stopped. Needs nothing but Python itself."""
import os,sys,io,re,time,json,zipfile,shutil,threading,urllib.request as U,concurrent.futures as cf
H=os.path.dirname(os.path.abspath(__file__)); BLOCK=int(os.environ.get('BLOCK',16<<20)); PART=int(os.environ.get('PART',400<<20)); NET=[0,time.time()]
SETS=[
 dict(name='rwth_roadside',what='German roads (RWTH Aachen): town, country road, motorway, night, rain, fog, snow',url='https://data.mendeley.com/public-files/datasets/66grzddyb2/files/821ff34a-6154-4a6d-8d08-85e4fe33818d/file_downloaded',size=7209116126,take=lambda n:n.lower().endswith(('.png','.xml','.mp4','.mov')),gb=6.7,credit='A. Pettirsch, A. Garcia Hernandez, RWTH Aachen, doi 10.17632/66grzddyb2, CC BY-NC 4.0'),
 dict(name='rifir',what='heat camera on a car in a town (RIFIR)',url='https://zenodo.org/api/records/3754168/files/ImageSequences.zip/content',size=3944913470,take=lambda n:not n.startswith('__') and (('_FarInfrared/' in n and n.endswith('.jpg') and int(re.sub(r'\D','',n.rsplit('/',1)[1]) or 1)%3==0) or ('/Annotations/' in n and n.endswith('.txt'))),gb=1.5,credit='A. D. Miron, RIFIR, doi 10.5281/zenodo.3754168, CC BY 4.0'),
 dict(name='rlivit',what='heat camera at crossings, day and night (R-LiViT)',url='https://zenodo.org/api/records/16356714/files/R-LiViT_RGB-T.zip/content',size=3798751628,take=lambda n:not n.startswith('__') and (n.endswith(('.xml','.txt','.json')) or 'thermal' in n.lower()) and not n.endswith('/'),gb=1.,credit='R-LiViT, doi 10.5281/zenodo.16356714, CC BY 4.0')]
if os.environ.get('SETS'): exec(open(os.environ['SETS']).read())
class Far(io.RawIOBase):
    """a file on the internet that is read in blocks, only where it is needed"""
    def __init__(s,url,size): s.url,s.size,s.at,s.B,s.L,s.x,s.want=url,size,0,{},threading.Lock(),cf.ThreadPoolExecutor(3),None
    def load(s,i):
        a=i*BLOCK; b=min(a+BLOCK,s.size)-1; wait=3
        while True:
            try:
                r=U.urlopen(U.Request(s.url,headers={'Range':f'bytes={a}-{b}','User-Agent':'Mozilla/5.0 (Night Confidence student project)'}),timeout=60)
                if r.status!=206: raise RuntimeError(f'the server gave no part of the file ({r.status})')
                d=r.read()
                if len(d)!=b-a+1: raise IOError('cut off')
                NET[0]+=len(d); return d
            except RuntimeError: raise
            except Exception as e:
                if getattr(e,'code',0) in (403,404,410): raise RuntimeError(f'the server says {e.code}')
                print(f'   connection: {str(e)[:70]}, trying again in {wait} s',flush=True); time.sleep(wait); wait=min(wait*2,120)
    def block(s,i):
        J=[i]+([j for j in s.want if j>i][:2] if s.want else [])
        for j in J:
            if j not in s.B: s.B[j]=s.x.submit(s.load,j)
        for j in [j for j in s.B if j<i-1 or j>i+400]: del s.B[j]
        return s.B[i].result()
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.at
    def seek(s,o,w=0): s.at=o if w==0 else s.at+o if w==1 else s.size+o; return s.at
    def read(s,n=-1):
        n=s.size-s.at if n is None or n<0 else min(n,s.size-s.at); O=[]
        while n>0:
            i=s.at//BLOCK; k=s.at-i*BLOCK; q=s.block(i)[k:k+n]; O.append(q); s.at+=len(q); n-=len(q)
        return b''.join(O)
def one(q):
    D=os.path.join(H,q['name']); os.makedirs(D,exist_ok=True); done=os.path.join(D,'complete.txt')
    if os.path.exists(done): print(q['name'],'is already here'); return
    print(f"\n{q['what']}\n   about {q['gb']} GB",flush=True); f=Far(q['url'],q['size']); Z=zipfile.ZipFile(f); N=sorted((e for e in Z.infolist() if not e.is_dir() and q['take'](e.filename)),key=lambda e:e.header_offset)
    if not N: raise RuntimeError('nothing found inside')
    P=[[]]; c=0
    for e in N:
        if c>PART: P.append([]); c=0
        P[-1].append(e); c+=e.compress_size
    print(f'   {len(N)} files in {len(P)} parts',flush=True); t=0
    for k,L in enumerate(P):
        o=os.path.join(D,f'{q["name"]}_{k:03d}.zip')
        if os.path.exists(o): continue
        f.want=sorted({i for e in L for i in range(e.header_offset//BLOCK,(e.header_offset+e.compress_size+400)//BLOCK+1)})
        with zipfile.ZipFile(o+'.part','w',zipfile.ZIP_STORED) as W:
            for e in L:
                W.writestr(e.filename,Z.read(e))      # Z.read also checks that nothing is damaged
                if time.time()-t>15: t=time.time(); print(f"   part {k+1} of {len(P)}, {NET[0]/1e9:.2f} GB loaded, {NET[0]/1e6/(time.time()-NET[1]):.1f} MB a second",flush=True)
        os.replace(o+'.part',o)
    open(done,'w').write(q['credit']+f'\n{len(N)} files\n'); print('   finished',flush=True)
bad=[]
if __name__=='__main__':
    free=shutil.disk_usage(H).free/1e9; print(f'Free space: {free:.0f} GB, needed: about 10 GB')
    if free<12 and not os.environ.get('SETS'): print('STOPPED: not enough free space.'); sys.exit(1)
    for q in SETS:
        try: one(q)
        except Exception as e: bad.append(q['name']); print('   left out:',type(e).__name__,str(e)[:200],flush=True)
    open(os.path.join(H,'log.txt'),'w').write(json.dumps(dict(bad=bad,gb=NET[0]/1e9,when=time.strftime('%d.%m. %H:%M'))))
    print('\n'+('FINISHED. Write "data done" to Claude.' if not bad else 'Finished, but not everything came: '+', '.join(bad)+'. Write "data done" to Claude, I look at it.'))
