def steady(run,gap):                                     # false lights: something found in 2 of the last 3 pictures at about the same place; one light per place
    ev=[]; last=[]
    for k,D in enumerate(run):
        for d in D:
            near=lambda e: abs((e[1]+e[3]-d[1]-d[3])/2)<25+(d[3]-d[1]) and abs((e[2]+e[4]-d[2]-d[4])/2)<20+(d[4]-d[2])*.7
            if any(near(e) for q in run[max(k-2,0):k] for e in q):
                for e in ev:
                    if k-e['k']<=gap and near(e['d']): e['k'],e['d'],e['n']=k,d,e['n']+1; break
                else: ev.append(dict(k=k,d=d,n=1,k0=k))
    return ev
