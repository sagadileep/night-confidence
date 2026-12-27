"""3D animals from Objaverse, only CC0 and CC BY. usage: python get.py"""
import gzip,json,os,urllib.request,concurrent.futures as cf,collections,sys
B='https://huggingface.co/datasets/allenai/objaverse/resolve/main/'; P=json.load(gzip.open('object-paths.json.gz')); L=json.load(gzip.open('lvis.json.gz'))
K='deer elk gazelle cow horned_cow calf horse pony domestic_ass goat ram_(animal) sheep lamb_(animal) hog wolf dog shepherd_dog bulldog bear rabbit cat ferret'.split()
U={u:k for k in K for u in L.get(k,[])}; print(len(U),collections.Counter(U.values()))
def get(p,f):
    if os.path.exists(f) and os.path.getsize(f): return 1
    os.makedirs(os.path.dirname(f),exist_ok=True)
    for _ in range(3):
        try: open(f+'.p','wb').write(urllib.request.urlopen(B+p,timeout=90).read()); os.replace(f+'.p',f); return 1
        except Exception as e: err=e
    print('failed',p,repr(err)[:80]); return 0
S=sorted({P[u].split('/')[1] for u in U}); 
with cf.ThreadPoolExecutor(12) as x: list(x.map(lambda s:get(f'metadata/{s}.json.gz',f'md/{s}.json.gz'),S))
M={}
for s in S:
    try: d=json.load(gzip.open(f'md/{s}.json.gz'))
    except Exception: continue
    for u in U:
        if u in d: M[u]=dict(kind=U[u],name=d[u]['name'],by=d[u]['user'].get('displayName') or d[u]['user']['username'],licence=d[u]['license'],url=d[u]['viewerUrl'],faces=d[u].get('faceCount'),size=((d[u].get('archives') or {}).get('glb') or {}).get('size'),anim=d[u].get('animationCount'),tags=[t['name'] for t in d[u].get('tags',[])][:12],likes=d[u].get('likeCount'))
print(len(M),collections.Counter(m['licence'] for m in M.values())); json.dump(M,open('meta.json','w')); G={u:m for u,m in M.items() if m['licence'] in('by','cc0') and (m['size'] or 0)<45e6}; print('usable',len(G),collections.Counter(m['kind'] for m in G.values()),sum((m['size'] or 0) for m in G.values())/1e9,'GB')
with cf.ThreadPoolExecutor(10) as x: r=list(x.map(lambda u:get(P[u],f'glb/{u}.glb'),G))
print('downloaded',sum(r))
