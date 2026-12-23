"""restore fine detail in the cleaned day pictures (Real-ESRGAN general, small model), half mixed with the original picture"""
from base import *;import torch,torch.nn as nn,time;torch.set_num_threads(2)
class Net(nn.Module):
    def __init__(s,f=64,n=32,r=4):
        super().__init__();s.body=nn.ModuleList([nn.Conv2d(3,f,3,1,1),nn.PReLU(f)]+[m for _ in range(n) for m in(nn.Conv2d(f,f,3,1,1),nn.PReLU(f))]+[nn.Conv2d(f,3*r*r,3,1,1)]);s.up=nn.PixelShuffle(r);s.r=r
    def forward(s,x):
        o=x
        for m in s.body:o=m(o)
        return s.up(o)+nn.functional.interpolate(x,scale_factor=s.r,mode='nearest')
def load():
    a,b=[torch.load(p,map_location='cpu',weights_only=True)['params'] for p in('realesr-general-x4v3.pth','realesr-general-wdn-x4v3.pth')];n=Net();n.load_state_dict({k:a[k]*.5+b[k]*.5 for k in a});return n.eval().to(memory_format=torch.channels_last)
def up(net,im):
    x=torch.from_numpy(im[:,:,::-1].copy()).permute(2,0,1)[None].float()/255
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=False):y=net(x.contiguous(memory_format=torch.channels_last))
    y=(y[0].permute(1,2,0).numpy()[:,:,::-1].clip(0,1)*255);y=cv2.resize(y,(2*im.shape[1],2*im.shape[0]),interpolation=cv2.INTER_AREA);o=cv2.resize(im,(2*im.shape[1],2*im.shape[0]),interpolation=cv2.INTER_CUBIC).astype(np.float32);return np.clip(y*.75+o*.25,0,255).astype(np.uint8)
if __name__=='__main__':
    USE=[i for i in sorted(DT) if (i<9340 or i%2==0) and i<=9352];n=load();t0=time.time()
    for i in USE[int(sys.argv[1]) if len(sys.argv)>1 else 0::int(sys.argv[2]) if len(sys.argv)>2 else 1]:
        if os.path.exists(f'd/{i}.x.jpg') or not os.path.exists(f'd/{i}.ok'):continue
        cv2.imwrite(f'd/{i}.x.jpg',up(n,cv2.imread(f'd/{i}.jpg')),[1,95]);print(i,round(time.time()-t0),flush=True)
