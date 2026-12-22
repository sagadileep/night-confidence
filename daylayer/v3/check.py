from dv_view3 import *
n=m=0;miss=[]
for i in range(160,233):
    for b,cf in boxes(i):
        if cf<.4 or b[3]-b[1]<18 or b[0]<3 or b[2]>W-3:continue
        n+=1;ok=any(c['first']<=ts[i]+1e-6 and (p:=proj(M,i)) and hit(p,b) for c,_,M in CARS)
        if not ok:m+=1;miss.append((i,round(cf,2),[int(x) for x in b]))
print('car sightings',n,'not in the view',m);print(miss)
