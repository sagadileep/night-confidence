"""the start file had 4 of 14,000 spread values (BatchNorm) over the limit of half precision = infinite. In the teaching these 4 channels were therefore silent (x / infinite = 0). The running average turned them into 'nan'.
Mended = silent again, exactly the network that was taught."""
import torch,sys
k=torch.load(sys.argv[1],map_location='cpu',weights_only=False); m=k['model'].float(); n=0; names=[]
for q,v in m.state_dict().items():
    if v.is_floating_point():
        b=~torch.isfinite(v)
        if b.any(): assert q.endswith('running_var'),q; n+=int(b.sum()); names.append(q); v[b]=1e30
assert n==4,n; torch.save(dict(model=m,step=k.get('step'),train_args={}),sys.argv[2]); print(sys.argv[1].split('/')[-1],'mended',n,names)
m.eval(); torch.manual_seed(0)
with torch.no_grad(): y=m(torch.rand(1,3,640,800)); y=y[0] if isinstance(y,(list,tuple)) else y
print('finite',bool(torch.isfinite(y).all()))
