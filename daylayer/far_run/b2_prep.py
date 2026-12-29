"""the exam roads: xt_B2 of the RWTH set, never taught, never used to choose. usage: python b2_prep.py road_data out.npz"""
import sys; A=sys.argv[:]; src=open(__file__.replace('b2_prep','road_prep')).read(); sys.argv=['x',A[1],A[2]]; exec(src[:src.index('for w in WHICH')])
Z=names('rwth_roadside')
for n in sorted(Z):
    if '/xt_B2/' in n and n.endswith('.png'):
        x=Z[n[:-3]+'xml'].read(n[:-3]+'xml').decode(); L=[(re.search('<name>([^<]*)',o)[1],[float(re.search(f'<{t}>([^<]*)',o)[1]) for t in('xmin','ymin','xmax','ymax')]) for o in re.findall(r'<object>.*?</object>',x,re.S)]; keep(cv2.imdecode(np.frombuffer(Z[n].read(n),np.uint8),0),L,re.search(r'loc\d+',n)[0],36,None)
np.savez(OUT,b=np.concatenate(B_),n=np.array(N_),J=json.dumps(J_)); print(len(J_),collections.Counter(j[1] for j in J_))
