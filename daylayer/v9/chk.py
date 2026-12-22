from base import *;import pickle
O=pickle.load(open('ppl.pkl','rb'));g=np.load('ground.npz');G=(g['g'],g['o']);prep.rays=None
def foot(n,b):
    M=NT[n]@TR;d=np.array([((b[0]+b[2])/2-KT[2])/KT[0],(b[3]-KT[3])/KT[1],1.])@M[:3,:3].T;o=M[:3,3];s=np.arange(2,90,.1);X=o+d*s[:,None];h=X[:,2]-prep.gz(G,X[:,0][None].astype(np.float32),X[:,1][None].astype(np.float32))[0];k=np.nonzero(h<0)[0];return s[k[0]] if len(k) else None
for n in (sorted(O) if __name__=="__main__" else []):
    if n%4!=3:continue
    d=dep(NS,'Depth_T',n)
    for q in O[n]:
        if q['c'] or q['b'][0]<300:continue
        b=q['b'];x=d[int(b[1]):int(b[3])+1,int(b[0]):int(b[2])+1];x=np.sort(x[x>1.5]).round(1);w=d[int(b[1])-3:int(b[3])+4,int(b[0])-6:int(b[2])+7];w=np.sort(w[w>1.5]).round(0);print(n,b.round(),'size',round(q['hd'],1),'foot',foot(n,b),'laser',x[:3],x[::max(1,len(x)//8)][:9],len(x))
