import json,numpy as np
def load(n):
    z=np.load(n+'/radar.npz');o=np.r_[0,np.cumsum(z['n'])];O=json.load(open(n+'/o.json'));p=z['p'];return O,z['t'],[p[o[i]:o[i+1]] for i in range(len(o)-1)]
if __name__=='__main__':
    for n in('dusk_clear_0','night_rain_0','night_rain_1'):
        O,t,P=load(n);A=np.vstack(P[::50]);print(n,'points/scan',np.median([len(p) for p in P]),'dt ms',np.median(np.diff(t))/1e6,'xyz',np.percentile(A[:,:3],[1,50,99],0).round(1).tolist(),'dop',np.percentile(A[:,3],[1,25,50,75,99]).round(2),'pow',np.percentile(A[:,4],[1,50,99]))
        # offset and time shift that put most radar echoes into the labelled vehicles
        L=[(a,[x for x in l if x[1] in('Car','Van','Truck','Bus') and 4<x[2]<45]) for a,l in O['l3']];L=[q for q in L if q[1]][::9];best=[]
        for ds in(-300,-200,-100,-50,0,50,100,200,300):
            H={}
            for a,l in L:
                p=P[int(np.argmin(abs(t-(a+ds*1e6))))]
                for x in l:
                    g=2*np.arctan2(x[5],x[6]);q=p[:,:2]-np.array(x[2:4]);
                    u=np.c_[q@[np.cos(g),np.sin(g)],q@[-np.sin(g),np.cos(g)]]
                    for dx in(-1.,-.5,0,.5,1.,1.5,2.,2.5,3.,3.5):
                        for dy in(-.6,-.3,0,.3,.6):
                            s=np.array([dx*np.cos(g)+dy*np.sin(g),-dx*np.sin(g)+dy*np.cos(g)]);H.setdefault((dx,dy),[]).append(bool(((abs(u[:,0]+s[0])<x[7]/2+.2)&(abs(u[:,1]+s[1])<x[8]/2+.2)).any()))
            k=max(H,key=lambda k:np.mean(H[k]));best.append((round(float(np.mean(H[k])),3),ds,k,len(H[k])))
        print('  best',sorted(best,reverse=True)[:4],'at zero',[b for b in best if b[1]==0])
