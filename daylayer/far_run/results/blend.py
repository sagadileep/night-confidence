"""a network between the present one (0) and the one after the far run (1). usage: python blend.py share out.pt; share 'silent': the present one with the 4 channels silent, as the far run got it"""
import torch,sys; L=lambda f: torch.load(f,map_location='cpu',weights_only=False)['model'].float()
a=L('/home/claude/an/r8/fixed.pt'); A=a.state_dict(); B=L('/tmp/a9/m6000.pt').state_dict(); w=sys.argv[1]; P=L('/home/claude/an/r8/paint_snap_3500.pt').state_dict()
for q,v in A.items():
    if not v.is_floating_point(): continue
    bad=~torch.isfinite(P[q])
    if w=='silent': v[bad]=1e30
    else: n=v.lerp(B[q],float(w)); n[bad]=v[bad]; v.copy_(n)
torch.save(dict(model=a,step=0,train_args={}),sys.argv[2])
