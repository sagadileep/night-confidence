import json,cv2,numpy as np,torch,time,concurrent.futures as cf
from scan import g,th8
from s import ls
from lightglue import LightGlue,SuperPoint
from lightglue.utils import rbd
torch.set_num_threads(2)
I=json.load(open('idx.json'))
for s in('snu_evening','snu_afternoon'):
    for k in('Depth_RGB','Depth_RGB_refined','Depth_T','Depth_T_refined'):
        if s+'/'+k not in I:I[s+'/'+k]=[(x['path'].split('/')[-1],x['size']) for x in ls(s+'/'+k)]
        a=I[s+'/'+k];n=sorted(int(f.split('.')[0]) for f,_ in a);print(s,k,len(a),a[0],n[0],n[-1])
json.dump(I,open('idx.json','w'))
SP=SuperPoint(max_num_keypoints=1024,detection_threshold=.001).eval();LG=LightGlue(features='superpoint').eval()
def ft(t):
    t=t if t.ndim==2 else t[...,0]
    with torch.no_grad():return SP.extract(torch.from_numpy(th8(t))[None].float()/255,resize=None)
def mt(a,b):
    with torch.no_grad():m=rbd(LG({'image0':a,'image1':b}))['matches'].numpy()
    if len(m)<8:return 0
    p,q=a['keypoints'][0].numpy()[m[:,0]],b['keypoints'][0].numpy()[m[:,1]]
    F,o=cv2.findFundamentalMat(p,q,cv2.USAC_MAGSAC,1.5,.999,3000);return 0 if o is None else int(o.sum())
D=sorted(f for f,_ in I['snu_afternoon/Thermal'])[::60]
with cf.ThreadPoolExecutor(8) as x:DI=[(p,ft(t)) for p,t in x.map(g,['snu_afternoon/Thermal/'+f for f in D]) if t is not None]
print(len(DI),flush=True);O={}
for n in '004592 005143 005911 008321 009520 010023 010377 011171 011761 012478'.split():
    f=ft(g(f'snu_evening/Thermal/{n}.png')[1]);t0=time.time();S=sorted(((mt(f,d),p[-10:-4]) for p,d in DI),reverse=True)[:5];O[n]=S;print(n,S,round(time.time()-t0),flush=True)
json.dump(O,open('loc.json','w'))
