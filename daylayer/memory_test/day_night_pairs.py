import remotezip,os,threading,json,glob,numpy as np,cv2,concurrent.futures as cf,datetime
U='https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip'
S=sorted(os.listdir('d/pandaset'));L=threading.local();os.makedirs('mid',exist_ok=True)
def g(s):
    p=f'mid/{s}.jpg'
    if not os.path.exists(p):
        for k in range(4):
            try:
                if not hasattr(L,'z'):L.z=remotezip.RemoteZip(U)
                open(p,'wb').write(L.z.read(f'pandaset/{s}/camera/front_camera/40.jpg'));break
            except Exception as e:L.__dict__.pop('z',None);er=e
    im=cv2.imread(p);return s,(None if im is None else float(cv2.resize(im,(192,108))[:60].mean()))
with cf.ThreadPoolExecutor(8) as x:B=dict(x.map(g,S))
G={}
for s in S:
    q=json.load(open(f'd/pandaset/{s}/meta/gps.json'));t=json.load(open(f'd/pandaset/{s}/meta/timestamps.json'))[0];G[s]=(np.array([[a['lat'],a['long']] for a in q]),datetime.datetime.fromtimestamp(t-7*3600,datetime.timezone.utc).strftime('%m-%d %H:%M'))
night=[s for s in S if B[s] is not None and (int(G[s][1][6:8])>=20 or int(G[s][1][6:8])<6)]
print('night',len(night),[(s,G[s][1],round(B[s])) for s in night])
m=lambda a,b:np.hypot((a[:,None,0]-b[None,:,0])*111320,(a[:,None,1]-b[None,:,1])*111320*np.cos(np.radians(37.6)))
hd=lambda p:np.degrees(np.arctan2((p[-1,1]-p[0,1])*np.cos(.656),p[-1,0]-p[0,0]))
for n in night:
    r=[]
    for d in S:
        if d in night:continue
        D=m(G[n][0],G[d][0]).min(1);c=(D<4).mean();dh=abs((hd(G[n][0])-hd(G[d][0])+180)%360-180)
        if c>.15:r.append((d,round(float(c),2),round(dh),G[d][1]))
    print(n,'len %.0f m'%m(G[n][0][:1],G[n][0][-1:])[0,0],r)
