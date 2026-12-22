"""The improved memory (version 3). Settings were chosen on the practice drives only.
What is new against the film version:
- people in groups: everybody in a picture is matched at once, with how well the distance is really known, so neighbours are not mixed up
- people keep walking: the speed is trusted when it was measured well, and is no longer braked
- two sightings are enough to remember somebody (before: four)"""
import numpy as np, memlive as M
from scipy.optimize import linear_sum_assignment
P3=dict(sig=.1,far=.0,q=.1,vp=2.,js=.0,tau=30.,k=2.,body=.4,gate=3.,mingate=.2,maxgate=.8,minobs=2,conf=.2,lost=.65)   # FINAL, fixed on 22 December 2026 before the exam
class Mem3(M.Mem):
    p=P3
    def __init__(s,z,t,ax,d=10.):
        v=s.p['vp'];r=s.r(d);s.R0=ax;s.x=np.r_[ax.T@z,0.,0.];s.P=np.diag([r*r,r*r,v*v,v*v]);s.t=t;s.seen=t;s.fix=False;s.n=1
    def r(s,d):return s.p['sig']+s.p['far']*d
    def go(s,t):
        p=s.p
        if t-s.seen>.45 and not s.fix:
            s.fix=True
            if p['js']>0:v2=float(s.x[2:]@np.linalg.solve(s.P[2:,2:],s.x[2:]));s.x[2:]*=max(0.,1-p['js']/max(v2,1e-6))
        d=max(0,t-s.t);g=np.exp(-d/p['tau']) if t-s.seen>.5 else 1.;F=np.eye(4);F[0,2]=F[1,3]=d;F[2,2]=F[3,3]=g;q=p['q'];s.x=F@s.x;s.P=F@s.P@F.T+np.kron(np.array([[d**3/3,d**2/2],[d**2/2,d]]),np.eye(2))*q;s.t=t
    def see(s,z,t,d):
        s.go(t);s.seen=t;s.fix=False;s.n+=1;h=np.eye(2,4);e=s.R0.T@z-h@s.x;R=np.eye(2)*s.r(d)**2;S=h@s.P@h.T+R;g=float(e@np.linalg.solve(S,e));R=R*max(1.,g/6.)**2;G=s.P@h.T@np.linalg.inv(h@s.P@h.T+R);s.x=s.x+G@e;s.P=(np.eye(4)-G@h)@s.P;s.P=(s.P+s.P.T)/2
    def area(s):return s.p['k']*np.sqrt(s.P[0,0])+s.p['body'],s.p['k']*np.sqrt(s.P[1,1])+s.p['body']
def follow(par=None):
    p={**P3,**(par or {})};Me=type('Me',(Mem3,),dict(p=p))
    def tracks(dr,DET):
        tr=[]
        for f,o in enumerate(DET):
            t=dr.T[f];h=dr.h[f];ax=np.stack([h,[h[1],-h[0]]],1);D=[(k,q,np.array(q['p'][:2])) for k,q in enumerate(o) if q['cf']>p['conf'] and q['d']<M.MAX_D];keep=[]
            for d in sorted(D,key=lambda d:-d[1]['cf']):         # one person found twice in the same picture counts once
                if all(np.linalg.norm(d[2]-e[2])>.25 for e in keep):keep.append(d)
            D=keep;live=[a for a in tr if t-a['m'].seen<=p['lost']];uj=set()
            if live and D:
                C=np.full((len(live),len(D)),1e3)
                for i,a in enumerate(live):
                    m=a['m'].at(t)
                    for j,(k,q,z) in enumerate(D):
                        e=m.R0.T@z-m.x[:2];S=m.P[:2,:2]+np.eye(2)*m.r(q['d'])**2;dist=np.hypot(*e);g=np.sqrt(e@np.linalg.solve(S,e))
                        if dist<p['mingate'] or (g<p['gate'] and dist<p['maxgate']):C[i,j]=g+.5*np.log(max(np.linalg.det(S),1e-6))*.5+.02*(f-a['obs'][-1][0])+3
                for i,j in zip(*linear_sum_assignment(np.minimum(C,50))):
                    if C[i,j]<1e2:uj.add(j);k,q,z=D[j];live[i]['m'].see(z,t,q['d']);live[i]['obs'].append((f,k))
            for j,(k,q,z) in enumerate(D):
                if j not in uj:tr.append(dict(m=Me(z,t,ax,q['d']),obs=[(f,k)]))
        return [a for a in tr if len(a['obs'])>=p['minobs']]
    return tracks
