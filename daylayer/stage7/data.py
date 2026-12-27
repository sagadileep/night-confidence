from sim import *; import cv2,json
geo=json.load(open('geo.json'))
def go(tag,folder,A,Z):
    d=Drive(folder); B,V=Joined(d),Places(d); cam=[]; out=[]; g=tag=='rain'
    for k in range(Z+1):
        R=d.radar(k); c=D['cam'][f'{d.name}/{k}']; cam=c if k%2==0 else cam; x=B.step(k,cv2.imread(d.file('thermal',k),0),dict(old=D['old'][f'{d.name}/{k}'],rain=D['rain'][f'{d.name}/{k}'],cam=cam),R); p,v=V.step(k,x,R,cam,d.m['limit'])
        if k<A: continue
        ego=d.speed(k); ds=ego+ego*ego/2/d.m['grip']; m=R['z']>1; u=(R['u'][m]-d.Kt[0,2])/d.Kt[0,0]*R['z'][m]; P=[]
        for q in p:
            if q['n']<2: continue
            a=q['a']; P.append(dict(id=q['id'],b=d.th2cam(a['b']) if a else None,tb=a['b'] if a else None,cam=(a or {}).get('cam') or 0,nr=(a or {}).get('nr') or 0,X=np.asarray(q['X'][:2],float).tolist(),age=float(q['age'])))
        G=geo[k] if g else None; box=None
        if G and G[0]>3:                       # where the person must be in the pictures, from the place and the car's own movement
            w=np.array([G[0],G[1],GROUND+.9]); uu,vv,zz=d.proj(w); h=d.Kt[1,1]*1.75/zz; box=[uu-h*.22,vv-h/2,uu+h*.22,vv+h/2]
        out.append(dict(k=k,ego=ego,ds=ds,P=P,geo=G,gb=box and d.th2cam(box),gt=box,cars=[dict(X=c['X'][:2].tolist(),v=c['v']) for c in v],rad=[u.round(2).tolist(),R['z'][m].round(2).tolist(),R['own'][m].round(2).tolist()]))
    json.dump(out,open(tag+'.json','w')); return out
o=go('rain','/home/claude/lv/drives/1_heavy_rain',10,124); go('dry','/home/claude/lv/drives/3_dry_fast',0,45)
for q in o[30:90:3]: p=[z for z in q['P'] if z['id']==1]; print(q['k'],round(q['geo'][2]),p and (p[0]['b'] and [round(v) for v in p[0]['b']],round(p[0]['age'],1),p[0]['cam'],p[0]['nr']),q['gb'] and [round(v) for v in q['gb']],[ (round(c['X'][0]),round(c['v']*3.6)) for c in q['cars']][:4])
