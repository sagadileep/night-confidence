import os,sys,json,pickle,glob,numpy as np; os.environ['LIVE_FAKE']='/home/claude/jn'; sys.argv=['live.py','/home/claude/reel/none']; sys.path.insert(0,'/home/claude/night-confidence/daylayer/live'); import live as L; from brain import *
D={n:json.load(open(f'/home/claude/jn/{n}.json')) for n in('old','rain','cam')}
def run(folder,name=None):
    d=Drive(folder); nm=name or d.name; B,V,S=Joined(d),Places(d),L.Screen(d); O=[]; cam=[]
    for k in range(d.n):
        R=d.radar(k); c=D['cam'][f'{nm}/{k}']; cam=c if k%2==0 else cam; import cv2; th=cv2.imread(d.file('thermal',k),0); x=B.step(k,th,dict(old=D['old'][f'{nm}/{k}'],rain=D['rain'][f'{nm}/{k}'],cam=cam),R); p,v=V.step(k,x,R,cam,d.m['limit']); ego=d.speed(k); grip=d.m['grip']; ds=ego+ego*ego/2/grip; L.least[0]=ds/ego if ego>2 else 0.; dist=lambda q: float(np.linalg.norm(q['X'])); P=[q for q in p if q['n']>=2]; f=dict(k=k,speed=ego,people=p); see=[q for q in P if q['a'] and q['n']>=3 and dist(q)<75]; mem=[q for q in P if not q['a'] and q['n']>=4 and q['age']>.05 and -4<q['X'][0] and dist(q)<20]; S.judge(f,see); lit=[q for q in see if S.J[q['id']].light and S.sure(q,k,True)]; mem=[q for q in mem if q['id'] in S.J and S.J[q['id']].light]
        rec=lambda q,l: dict(id=q['id'],X=np.array(q['X'],float).copy(),n=q['n'],age=q['age'],ride=q['ride'],a={z:q['a'].get(z) for z in('b','s','old','rain','cam','nr','mem')} if q['a'] else None,dist=dist(q),sec=dist(q)/max(ego,.5),lit=l)
        O.append(dict(k=k,ego=ego,ds=ds,red=L.red(),yel=L.yellow(),P=[rec(q,any(q is z for z in lit)) for q in see]+[rec(q,True) for q in mem],cars=[dict(c,X=np.array(c['X'])) for c in v],R={z:R[z] for z in('u','v','z','own')}))
    return d,O
if __name__=='__main__':
    for f in sorted(glob.glob('/home/claude/lv/drives/*'))+sorted(glob.glob('/home/claude/et/drives/*')):
        d,O=run(f); pickle.dump(O,open('/home/claude/reel/'+os.path.basename(f)+'.pkl','wb')); s=''.join('L' if any(q['lit'] and q['a'] for q in o['P']) else 'm' if any(q['lit'] for q in o['P']) else '.' if not o['P'] else 'p' for o in O); print(os.path.basename(f),round(np.mean([o['ego'] for o in O])*3.6),'km/h\n ',s)
