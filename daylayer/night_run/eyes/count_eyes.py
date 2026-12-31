S2=open('eyes/s2.py').read().replace('/tmp/w2.py','eyes/w2.py');src=S2;a=src.index("# second sheet");b=src.index("UNSURE={26,28}")
exec(S2[:b]);exec(S2[S2.index("Z2,P=T.nights()"):S2.index("print('four, limit after his look (floor)")])
o1=lambda k:[dict(s=x[0],b=x[1:]) for x in slim(D['old'][k])];o2={n:(lambda k,n=n:[dict(s=x[0],b=x[1:]) for x in slim(D[n][k])]) for n in('med1','all1','all2')}
J2=json.load(open('results/sheet2.json'));U=J2['places'];NOT={1,2,3,6,9,10,11,12,17,19,20,27,34,35,36,37,38,41,42,43,45,53,57,76,78,94,99,100};UN={4,5,22,61}
c=collections.Counter()
for i,(k,b_,w) in enumerate(U,1):c[w,'no' if i in NOT else 'unsure' if i in UN else 'person']+=1
print(dict(c));print('empty spots called person',[i for i,u in enumerate(U,1) if u[2]=='nothing' and i not in NOT|UN],'known people called no',[(i,round(u[1][3]-u[1][1])) for i,u in enumerate(U,1) if u[2]=='known person' and i in NOT|UN])
same=lambda f,L:any(f[1]==g[1] and T.iou(f[2],g[2])>.3 for g in L)
first=J2['first_yes'];second=[(0,u[0],u[1]) for i,u in enumerate(U,1) if u[2]=='find' and i not in NOT|UN];no=[(0,u[0],u[1]) for i,u in enumerate(U,1) if u[2]=='find' and i in NOT|UN]
for nm,ppl in(('nothing taken out',[]),('both sheets',first+second)):
    print('==',nm)
    for n,fn in dict(four=join,old=o1).items():
        F=[f for f in false(fn) if not same(f,ppl)];t=F[18][0];top=F[:18];seen=sum(same(f,no) or any(f[1]==FF[i-1][1] and T.iou(f[2],FF[i-1][2])>.3 for i in(26,28)) for f in top);m,o=run(fn,t);print(n,'limit %.3f'%t,'of the 18 that set it, looked at:',seen,'| in time at 100:',m,o)
