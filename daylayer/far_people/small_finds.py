"""the people detectors on the Ulm night pictures at the sharpness of our camera. Finds are given in the coordinates of the sharp picture. Goes on where it stopped.
usage: python small_finds.py <NightConfidence folder> out_folder part of_parts"""
import sys,os,json; S,OUT,part,of=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); sys.path[:0]=[S+'/next_car/detectors',S+'/far_run/sharp']; ARG=sys.argv; sys.argv=['x','old',S,S,OUT]
from finds import prepare,boxes; from sharp_night import view,load; import cv2; cv2.setNumThreads(1); D=S+'/next_car/fog_night/fir_axis'; N=sorted(os.listdir(D))[part::of]; M={n:load(f'{S}/next_car/detectors/{n}.onnx') for n in('old','rain')}; f=f'{OUT}/small_{part}.jsonl'; done={json.loads(l)[0] for l in open(f) if l.endswith('\n')} if os.path.exists(f) else set(); o=open(f,'a')
for n in N:
    k=n.split('.')[0]
    if k in done: continue
    a,s,ox,oy,w,h=view(cv2.imread(f'{D}/{n}',0),439.); r={}
    for m,net in M.items():
        i=net.get_inputs()[0]; H,W=i.shape[2:]; x,g=prepare(cv2.cvtColor(a,8),H,W); r[m]=[[q,c,*[round(v,1) for v in((x0-ox)/s,(y0-oy)/s,(x1-ox)/s,(y1-oy)/s)]] for q,c,x0,y0,x1,y1 in boxes(net.run(None,{i.name:x})[0],g,[0,1]) if ox<=(x0+x1)/2<=ox+w and oy<=(y0+y1)/2<=oy+h]
    o.write(json.dumps([k,r])+'\n'); o.flush()
print(part,len(N),'done')
