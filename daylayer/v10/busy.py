import json
R={int(k):v for k,v in json.load(open('scan2.json')).items()};I=json.load(open('idx.json'));have={k:{int(f[:6]) for f,_ in I['snu_evening/'+k]} for k in('RGB','Thermal','Depth_RGB')};K=sorted(R);W=[]
print(len(R),K[0],K[-1])
for a in range(K[0],K[-1],30):
    k=[n for n in K if a<=n<a+120]
    if len(k)<8:continue
    cov=min(sum(n in have[q] for n in range(a,a+120))/120 for q in have)
    pp=sum(sum(c==0 for c,_,_ in R[n]) for n in k)/len(k);cc=sum(sum(c in(2,5,7) for c,_,b in R[n]) for n in k)/len(k);mx=max((b[3]-b[1] for n in k for c,_,b in R[n] if c==0),default=0);W.append((round(pp,1),round(cc,1),round(mx),a,round(cov,2)))
for w in sorted(W,key=lambda w:-(w[0]+.5*w[1]))[:32]:print(w)
