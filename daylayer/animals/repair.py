"""some spread values of the network were larger than the small number format can hold and were saved as infinity. That switches the channel off (or gives no numbers at all).
This measures them again on teaching pictures. usage: python repair.py out_folder data_folder input_folder in.pt out.pt batches"""
import sys; A=sys.argv[:]; sys.argv=['x',A[1],A[2],A[3],'1']; import teach2 as T; import torch,copy,numpy as np
c=torch.load(A[4],map_location='cpu',weights_only=False); m=c['model'].float().eval(); torch.manual_seed(1)
bad={n:~torch.isfinite(q.running_var) for n,q in m.named_modules() if isinstance(q,torch.nn.BatchNorm2d) and not torch.isfinite(q.running_var).all()}; print('switched off:',{n:int(b.sum()) for n,b in bad.items()},flush=True)
it=iter(T.Set()); X=[next(it)[0] for _ in range(int(A[6]))]
for n in [n for n,_ in m.named_modules() if n in bad]:             # in the order of the network: a repaired layer feeds the next one
    q=m.get_submodule(n); S=[]; h=q.register_forward_pre_hook(lambda _,i: S.append(i[0].float().var((0,2,3))))
    with torch.no_grad():
        for x in X: m(T.big(x))
    h.remove(); v=torch.stack(S).nanmean(0); ok=~bad[n]; top=torch.argsort(torch.where(ok,q.running_var,torch.zeros(1)),descending=True)[:8]; print(n,'the largest healthy ones, measured / saved:',(v[top]/q.running_var[top]).numpy().round(2).tolist(),'| switched-off ones measured:',v[bad[n]].numpy().round(0).tolist(),flush=True); f=float((v[top]/q.running_var[top]).median()); print('  one picture at a time in a finished network measures',round(f,2),'times too high, corrected'); q.running_var[bad[n]]=v[bad[n]]/f
assert all(torch.isfinite(v).all() for v in m.state_dict().values() if v.is_floating_point()); torch.save(dict(model=m,step=c.get('step'),train_args={}),A[5]); print('saved',A[5])
