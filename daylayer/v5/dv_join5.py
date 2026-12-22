import json,subprocess
open('eye/l5.txt','w').write(''.join(f'file s{k}.mp4\n' for k in (1,2,3,4)))
subprocess.run('ffmpeg -loglevel error -y -f concat -i eye/l5.txt -c copy eye/eye5.mp4',shell=True,check=True)
j=sum((json.load(open(f'eye/s{k}.json')) for k in (1,2,3,4)),[]);last=None;fx=0;Ts={}
for n,x in enumerate(j):
    x['t']=round(n/30,3)
    for e in x['p']:
        k=e['id']
        if k==0:
            if 'pts' in e:last=e['pts']
            elif e['lost']<1 and last:e['pts']=last;fx+=1
            e['m']=1 if e['lost']>.9 else 0
        T=e['T'];p=Ts.get(k)
        # warnings come at once, but calm down by at most 1.2 s per second, so colours do not flicker
        if p is not None and (T is None or T>p):T=round(min(p+.04,8.1 if T is None else T),3);T=None if T>8 else T
        e['T']=T;Ts[k]=T
json.dump(j,open('eye/eye5.json','w'));open('site/eye.json','w').write('[\n'+',\n'.join(json.dumps(x,separators=(',',':')) for x in j)+'\n]')
q=[n for n,x in enumerate(j) if any(e['id']==0 for e in x['p'])];print(len(j),'frames, outline filled',fx,', memory deleted at %.1f s'%((q[-1]+1)/30))
subprocess.run('ffmpeg -loglevel error -y -i eye/eye5.mp4 -c:v libx264 -preset medium -crf 21.5 -g 30 -pix_fmt yuv420p -movflags +faststart site/eye.mp4',shell=True,check=True)
