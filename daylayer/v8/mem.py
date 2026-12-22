"""people seen by the front camera -> tracks -> temporary memory (improved version) -> seconds until car and person could meet"""
import json,pickle,re,sys,numpy as np,copy
sys.argv=['x'];from street import T,A,TT,eye,F0
src=open('../panda/memtest.py').read();ns={'np':np,'START0':False};a=src.index('PAR=dict');b=src.index("NEW=len");exec("import numpy as np\nFRONT,REAR,HALF=2.2,-3.1,1.05\nNEW=True\n"+src[a:b]+src[src.index('def when('):src.index('gap=lambda')],ns);_M2,when=ns['Mem2'],ns['when']
SIG=.2     # laser distance inside the outline: found positions are about 0.1-0.2 m from the labelled ones
class Mem2(_M2):
    def see(s,z,t,dist):
        s.go(t);s.seen=t;s.fix=False;h=np.eye(2,4);e=s.R0.T@z-h@s.x;S=h@s.P@h.T+np.eye(2)*SIG**2;g=float(e@np.linalg.solve(S,e));R=np.eye(2)*SIG**2*max(1.,g/6.)**2   # one odd measurement must not turn him around
        G=s.P@h.T@np.linalg.inv(h@s.P@h.T+R);s.x=s.x+G@e;s.P=(np.eye(4)-G@h)@s.P
DET=pickle.load(open('n_front_camera.pkl','rb'));V=np.gradient(A[:,:2,3],T,axis=0)
def ego(t):
    E=eye(t);h=E[:2,2]/np.linalg.norm(E[:2,2]);return E[:2,3],h,np.array([np.interp(t,T,V[:,0]),np.interp(t,T,V[:,1])])
def tracks():
    tr=[]
    for f,o in enumerate(DET):
        c,h,_=ego(T[f]);ax=np.stack([h,[h[1],-h[0]]],1);D=[(k,q) for k,q in enumerate(o) if q['c']==0 and q['p'] is not None and q['cf']>.2 and q['p'][3]<40]
        cost=[]
        for i,t in enumerate(tr):
            if T[f]-t['m'].t>.65:continue
            m=copy.deepcopy(t['m']);m.go(T[f]);p=m.R0@m.x[:2]
            for j,(k,q) in enumerate(D):
                d=ax.T@(q['p'][:2]-p);g=np.hypot(d[0]/(.8+.03*q['p'][3]),d[1]/(.45+.012*q['p'][3]))
                if g<2.2:cost.append((g,i,j))
        ui,uj=set(),set()
        for g,i,j in sorted(cost):
            if i in ui or j in uj:continue
            ui.add(i);uj.add(j);k,q=D[j];tr[i]['m'].see(q['p'][:2],T[f],q['p'][3]);tr[i]['obs'].append((f,k))
        for j,(k,q) in enumerate(D):
            if j not in uj:tr.append(dict(m=Mem2(q['p'][:2],T[f],ax),obs=[(f,k)]))
    return [t for t in tr if len(t['obs'])>=4]
def run(tr,times=TT):
    out=[[] for _ in times];dead={}
    for i,t in enumerate(tr):
        m=None;j=0;ob=t['obs']
        for n,s in enumerate(times):
            while j<len(ob) and T[ob[j][0]]<=s+1e-6:
                f,k=ob[j];q=DET[f][k]
                if m is None:c,h,_=ego(T[f]);m=Mem2(q['p'][:2],T[f],np.stack([h,[h[1],-h[0]]],1))
                else:m.see(q['p'][:2],T[f],q['p'][3])
                j+=1
            if m is None or i in dead or j<4:continue
            g=copy.deepcopy(m);g.go(s);lost=s-T[ob[j-1][0]];c,h,v=ego(s);w=when(g,lost,c,h,v);d=g.R0@g.x[:2]-c;L=d@h;S=d@np.array([h[1],-h[0]]);al=g.area(lost)
            if lost>1.2 and w is None and L<-3.1 and np.hypot(max(0,-3.1-L),max(0,abs(S)-1.05))>2+max(al):dead[i]=s;continue
            fz=np.mean([DET[f][k]['p'][2] for f,k in ob[max(0,j-4):j]]);out[n].append(dict(id=i,p=(g.R0@g.x[:2]).tolist(),z=fz,T=w,lost=lost,L=L,S=S,area=al,R0=g.R0,last=ob[j-1]))
    return out,dead
if __name__=='__main__':
    tr=tracks();out,dead=run(tr);print(len(tr))
    for i,t in enumerate(tr):
        r=[(n,e) for n,l in enumerate(out) for e in l if e['id']==i]
        if not r:continue
        ww=[e['T'] for _,e in r if e['T'] is not None];print(i,'frames',t['obs'][0][0],t['obs'][-1][0],len(t['obs']),'side %.1f'%np.median([e['S'] for _,e in r]),'min T',None if not ww else round(min(ww),1),'lost max %.1f'%max(e['lost'] for _,e in r),'L end %.1f'%r[-1][1]['L'],'deleted',None if i not in dead else round(dead[i]-T[F0],2))
    pickle.dump(([t['obs'] for t in tr],out,dead),open('mem.pkl','wb'))
