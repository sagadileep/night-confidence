"""is it the camera or the detector? The sharp picture with the frozen pair and with the detector that was taught on this camera (../next_car/teach.py, learning recordings only).
Looked at after the result of RULES.md, only to explain it. Every method gets its limit on the result recordings: 1 false alarm in 10 pictures.
usage: python why.py <NightConfidence folder> <folder with small_*.jsonl>"""
import sys,os; H=os.path.dirname(os.path.abspath(__file__)); s=open(H+'/count_people.py').read(); sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],'x']; exec(s[:s.index('BANDS=')])
B=[(5,15),(15,30),(30,50),(50,60),(60,80),(80,100),(100,130),(60,100)]
new={k:slim([(q,b) for q,c,*b in A.D['new'][k] if c==0 and q>=.03 and 0<=(b[0]+b[2])/2<=TW]) for k in K}
for n,FD in(('ours, frozen pair',join('ours')),('sharp, frozen pair',join('sharp')),('sharp, taught on this camera',new)):
    P,Q=count(FD,TE); t=sorted((q for q,_ in Q),reverse=True)[int(.1*len(TE))]; print(n.ljust(30),{f'{a}-{b}':round(100*float(np.mean([p[2]>t for p in P if a<=p[1]<b and p[3]==0])),1) for a,b in B},'60-100 by weather',{w:round(100*float(np.mean([p[2]>t for p in P if 60<=p[1]<100 and p[3]==0 and A.when[p[0]]==w]))) for w in('clear','light fog','dense fog','snow')})
