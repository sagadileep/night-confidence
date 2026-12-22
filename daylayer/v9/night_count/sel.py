import sys,json,glob,collections,numpy as np;sys.path.insert(0,'/home/claude/th');from lb import load
M=json.load(open('/home/claude/th/meta.json'));C=collections.Counter();S={}
for k,m in M.items():
    if m['b']>=45:continue
    L=load(f'/home/claude/th/raw/{k}/label.pkl') if glob.glob(f'/home/claude/th/raw/{k}/label.pkl') else None
    if L is None:print('no',k);continue
    n=0
    for f in L['info']:
        a=f['annos'];C.update(map(str,a['name']))
        n+=sum(1 for c,g in zip(a['name'],a['gt_boxes_livox']) if str(c).lower()[:3] in('ped','cyc','mot','bic','rid','per','bik') and np.hypot(g[0],g[1])<60)
    print(k,round(m['b'],1),len(L['info']),n);S[k]=n
print(C);json.dump([k for k in S if S[k]],open('sel.json','w'));f=L['info'][0];print(f['sensor']);print({k:v[:2] for k,v in f['annos'].items()});print(L['meta']['calibration']['RGB_L'],L['meta']['calibration']['Thermal_L']['shape'])
