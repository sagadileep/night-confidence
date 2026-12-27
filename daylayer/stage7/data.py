from sim import *; import json
d=Drive('/home/claude/et/drives/c'); O=pickle.load(open('/home/claude/reel/c.pkl','rb'))[44:148]; out=[]
for o in O:
    P=[]
    for q in o['P']: b=d.th2cam(q['a']['b']) if q['a'] else None; P.append(dict(id=q['id'],dist=q['dist'],sec=q['sec'],lit=bool(q['lit']),b=b,tb=q['a']['b'] if q['a'] else None,cam=(q['a'] or {}).get('cam') or 0,old=(q['a'] or {}).get('old') or 0,rain=(q['a'] or {}).get('rain') or 0,nr=(q['a'] or {}).get('nr') or 0,X=q['X'][:2].tolist(),age=q['age']))
    R=o['R']; m=R['z']>1; u=(R['u'][m]-d.Kt[0,2])/d.Kt[0,0]*R['z'][m]; ds=o['ds']; import live as L
    line=[list(map(float,d.proj(np.array([np.sqrt(ds*ds-y*y),y,GROUND]),'c')[:2])) for y in np.linspace(-min(5.5,.5*ds),min(5.5,.5*ds),15)]
    out.append(dict(k=o['k'],ego=o['ego'],ds=ds,P=P,cars=[dict(X=c['X'][:2].tolist(),v=c['v'],id=c['id']) for c in o['cars']],rad=[u.round(2).tolist(),R['z'][m].round(2).tolist(),R['own'][m].round(2).tolist()],line=line))
json.dump(out,open('/home/claude/reel/c.json','w')); 
for o in out[::6]: p=[q for q in o['P'] if q['id']==1]; print(o['k'],p and [round(p[0]['dist'],1),p[0]['lit'],p[0]['b'] and [round(v) for v in p[0]['b']],*[round(p[0][z],2) for z in('cam','old','rain')],p[0]['nr'],round(p[0]['age'],1)],len(o['cars']),len(o['rad'][0]))
