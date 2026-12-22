import sys,glob;from prep import *
s=sys.argv[1];p=np.load(f'cl_{s}.npy');G=ground(p);E=[]
np.savez(f'ground_{s}.npz',g=G[0],o=G[1])
for q in sorted(glob.glob(f'p{s}/*.d.npy')):
    o=q[:-6];c,f=o.split('/')[1].rsplit('_',1);M,K=cam(s,c,int(f)),Kc(s,c);S=sparse(p,M,K);m=np.load(o+'.npz')['m'];z,e=dense(np.load(q),S,gdepth(G,M,rays(K)),m);np.savez(o+'.npz',z=z,m=m);E.append(e)
print(len(E),'median depth error %.1f%%'%(100*np.median(E)))
