from trk import *
def movers(t):
    j=int(np.argmin(abs(TR-t)));r=np.vstack(RP[max(0,j-1):j+2]);v=ego(RP[j]);D=np.hypot(r[:,0],r[:,1]);res=r[:,3]+v*r[:,0]/np.maximum(np.linalg.norm(r[:,:3],axis=1),.1);k=(res<-1.2)&(abs(r[:,1])<9)&(r[:,0]>4)&(D<110)&(r[:,2]>-2.2)&(r[:,2]<2.5);p=r[k];s=res[k];o=[]
    while len(p)>=3:
        n_=[((abs(p[:,0]-q[0])<2.8)&(abs(p[:,1]-q[1])<1.6)&(abs(s-w)<1.2)) for q,w in zip(p,s)];b=max(range(len(p)),key=lambda i:n_[i].sum())
        if n_[b].sum()<4:break
        m=n_[b];o.append((float(np.percentile(p[m,0],20)),float(np.median(p[m,1])),float(np.median(s[m])),int(m.sum())));m2=(abs(p[:,0]-o[-1][0])<7)&(abs(p[:,1]-o[-1][1])<3);p,s=p[~m2],s[~m2]
    return v,o
if __name__=='__main__':
    for t in F:
        s=(t-t0)/1e9
        if s>144.4 and int(round(s*10))%5==0:v,o=movers(t);print(round(s,1),[(round(a),round(b,1),round(c*3.6),k) for a,b,c,k in o])
    c=[t for t in F if 144.5<=(t-t0)/1e9<=151.95];a=[any(abs(np.degrees(np.arctan2(h['X'][1],h['X'][0]))-0)<30 and h['X'][1]>-.5 for h in ST[t]['people']) for t in c];b=[len(ST[t]['campeople'])>0 for t in c];print('cyclist: pictures',len(c),'thermal',sum(a),'camera',sum(b),[round((t-t0)/1e9,1) for t,q in zip(c,b) if q],'first thermal',[(round((t-t0)/1e9,1),round(float(ST[t]['people'][0]['Z'])),ST[t]['people'][0]['laser']) for t,q in zip(c,a) if q][:4])
