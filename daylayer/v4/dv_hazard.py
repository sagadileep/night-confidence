"""How soon could this person and our car reach the same spot? Only past pictures are used.
Memory rule: a person is never dropped because time passed or the camera lost him, only when he can no longer reach our path."""
import pickle,numpy as np
from dv_view3 import pose,rows,ts,K,H,W,HC,Tego
FRONT,REAR,HALF=1.8,-2.6,1.15      # our car seen from its camera (m), half width incl. mirror and 25 cm
HORIZON=8.; TH=np.arange(0,HORIZON+.01,.1)
def frame2d(i=185):
    T=pose(i);f=T[:3,2];r=T[:3,0];return T[:3,3],f/np.linalg.norm(f),r/np.linalg.norm(r)
O,FW_,RT=frame2d();to2=lambda p:np.array([(p-O)@FW_,(p-O)@RT])
class Person:
    def __init__(s,o):
        z=to2(o['p']);s.x=np.array([z[0],z[1],3.,0.]);s.P=np.diag([4.,.3,9.,.5]);s.t=o['t'];s.last=o['t'];s.n=1
    def go(s,t):
        d=max(0,t-s.t);F=np.eye(4);F[0,2]=F[1,3]=d;q=np.diag([.05*d,.02*d,.8*d,.25*d]);s.x=F@s.x;s.P=F@s.P@F.T+q;s.t=t
    def see(s,o):
        s.go(o['t']);z=to2(o['p']);R=np.diag([(.35+.012*o['z']**2)**2,(.12+.012*o['z'])**2]);h=np.eye(2,4);S=h@s.P@h.T+R;G=s.P@h.T@np.linalg.inv(S);s.x=s.x+G@(z-h@s.x);s.P=(np.eye(4)-G@h)@s.P;s.last=o['t'];s.n+=1
def ego(t):
    i=int(np.clip(np.searchsorted(ts,t,'right')-1,1,len(ts)-2));q=(t-ts[i])/(ts[i+1]-ts[i]);T=Tego(i,q);v=(to2(pose(i)[:3,3])-to2(pose(i-1)[:3,3]))/(ts[i]-ts[i-1]);f=T[:3,2];h=np.array([f@FW_,f@RT]);h/=np.linalg.norm(h);return to2(T[:3,3]),h,float(np.linalg.norm(v)),T
def when(x,P,t,lost=0.):
    """seconds until they could meet, or None"""
    c,h,v,_=ego(t);n=np.array([-h[1],h[0]])
    lost=max(0,lost-.6)               # not seen: he may have braked, sped up or swerved, so his area grows
    d=x[:2]-c;u=x[2:]-h*v;a=np.array([d@h,d@n]);b=np.array([u@h,u@n]);sl,sn=min(np.sqrt(P[0,0]),1.5)+min(1.2*lost,9),min(np.sqrt(P[1,1]),.4)+min(.3*lost,2)
    for q in TH:
        L,N=a+b*q;side=min(.5*1.2*q*q,1.5*q)+.3+sn;lon=.9+min(.5*1.*q*q,1.5*q)+sl
        if REAR-lon<L<FRONT+lon and abs(N)<HALF+side:return float(q)
    return None
def persons():
    tr=pickle.load(open('prep/people.pkl','rb'));left={}
    for t in tr:
        if t[0]['i']<199 and np.mean([o['u'] for o in t])<330:
            for o in t:
                if o['i'] not in left or o['box'][3]>left[o['i']]['box'][3]:left[o['i']]=o
    a=[left[k] for k in sorted(left) if not(left[k]['box'][0]<3 and left[k]['box'][2]<25)]
    b=[t for t in tr if t[0]['i']>=225 and np.mean([o['per']>.2 for o in t])>.6 and len(t)>=4]
    return [a]+b
def timeline(times):
    """for every moment: list of (id, position, seconds to meeting, seconds since last seen, radius)"""
    out=[[] for _ in times]
    for k,obs in enumerate(persons()):
        p=None;j=0;dead=False
        for n,t in enumerate(times):
            while j<len(obs) and obs[j]['t']<=t:
                if p is None or dead:p=Person(obs[j]);dead=False
                else:p.see(obs[j])
                j+=1
            if p is None or dead:continue
            import copy;g=copy.deepcopy(p);g.go(t);lost=t-g.last;w=when(g.x,g.P,t,lost)
            c,h,v,T=ego(t);d=g.x[:2]-c;L=d@h
            if lost>1.2 and w is None and L<REAR:dead=True;continue      # behind us and cannot reach us: delete the memory
            out[n].append((k,g.x.copy(),w,lost,min(1.2*max(0,lost-.6),9),L,float(d@np.array([-h[1],h[0]]))))
    return out
if __name__=='__main__':
    T_=np.arange(ts[153],ts[233],.5)
    for t,r in zip(T_,timeline(T_)):
        for k,x,w,lost,rad,L,N in r:print('%5.1f id%d ahead %5.1f side %5.1f speed %.1f lost %.1f meet %s'%(t-T_[0],k,L,N,np.linalg.norm(x[2:]),lost,w))
