# collect real animals, people and vehicles from the New Zealand videos (CDLA-Permissive)
import json,zipfile,urllib.request as u,random,sys,os,numpy as np,cv2,h5py,time,io,collections,concurrent.futures as cf,hashlib; OUT=sys.argv[1]; B='https://storage.googleapis.com/public-datasets-lila/nz-thermal/'; random.seed(7)
z=zipfile.ZipFile('/content/nz/new-zealand-wildlife-thermal-imaging-metadata.json.zip'); C=json.loads(z.read(z.namelist()[0]))['clips']
WANT=dict(deer=999,goat=99,sheep=353,dog=495,wallaby=260,cat=420,leporidae=420,possum=260,hedgehog=90,human=520,vehicle=300)
WANT['false-positive']=330; WANT['bird']=120; WANT['kiwi']=30
# whole camera places are kept back: exam (never looked at in teaching) and check (to choose the strength)
def part(q,l):
    p=q.get('location') or 0
    if p==0: return 'teach'
    h=int(hashlib.md5(f'place{p}'.encode()).hexdigest(),16)%10
    if l=='deer': return 'exam' if p in (87,571,727,811,418,706) else 'check' if p in (50,748) else 'teach'
    return 'teach' if h<7 else 'check' if h<8 else 'exam'
DEER={87:'exam',571:'exam',727:'exam',811:'exam',418:'exam',706:'exam',50:'check',748:'check'}
J=[]
used=set()
for l,n in WANT.items():
    L=[q for q in C if l in (q.get('labels') or []) and any(any(t['label']==l for t in k.get('tags',[])) for k in q['tracks']) and q['id'] not in used]; random.shuffle(L); cnt=collections.Counter()
    for q in L:
        if len([1 for x in J if x[1]==l])>=n: break
        p=q.get('location') or 0
        if p and cnt[p]>=max(12,n//12) and l!='deer': continue
        cnt[p]+=1; used.add(q['id']); J.append((q,l,DEER.get(p) or part(q,l)))
print('videos',len(J),collections.Counter((l,s) for _,l,s in J))
NF=dict(deer=14,goat=10,sheep=6,dog=6); lim=20e6
def one(a):
    q,l,s=a; m=NF.get(l,3)
    try:
        for k in range(3):
            try: d=u.urlopen(B+'hdf/'+q['hdf_filename'],timeout=60).read(); break
            except Exception as e:
                if k==2: raise
                time.sleep(2)
        h=h5py.File(io.BytesIO(d)); th=h['frames/thermals']; T=[]
        for t in h['tracks'].values():
            tag=t.attrs.get('human_tag'); tag=tag.decode() if isinstance(tag,bytes) else tag; T.append((str(tag) if tag is not None else '?',np.array(t['regions'])))
        good=sorted({int(r[4]) for g,R in T if g==l for r in R if int(r[4])<len(th)})
        if not good: return None
        pick=sorted(set(int(good[i]) for i in np.linspace(len(good)*.08,len(good)*.92-1,m).astype(int).clip(0,len(good)-1))); O=[]
        for f in pick: O.append((f,(np.array(th[f])//4).astype(np.uint16),[(g,*map(int,r[:4])) for g,R in T for r in R if int(r[4])==f]))
        med=np.median(np.array(th[::max(len(th)//15,1)])//4,0).astype(np.uint16)
        return dict(id=q['id'],label=l,part=s,place=q.get('location') or 0,n=len(th),frames=O,med=med)
    except Exception as e: return repr(e)[:150]
t=time.time(); R=[]; bad=collections.Counter()
with cf.ProcessPoolExecutor(12) as x:
    for i,r in enumerate(x.map(one,J,chunksize=2)):
        if isinstance(r,dict): R.append(r)
        else: bad[r]+=1
        if i%200==199: print(i+1,len(R),round(time.time()-t),'s',flush=True)
print('bad',bad.most_common(5)); print('pictures',sum(len(r['frames']) for r in R),collections.Counter((r['label'],r['part']) for r in R))
D=OUT+'/data'; os.makedirs(D,exist_ok=True); W=700
for i in range(0,len(R),W):
    Q=R[i:i+W]; F=np.stack([f[1] for r in Q for f in r['frames']]); idx=[dict(id=r['id'],label=r['label'],part=r['part'],place=r['place'],clip=j,frame=f[0],boxes=f[2]) for j,r in enumerate(Q) for f in r['frames']]; np.savez_compressed(f'{D}/nz{i//W}.npz',F=F,M=np.stack([r['med'] for r in Q])); json.dump(idx,open(f'{D}/nz{i//W}.json','w')); print(i,F.shape,os.path.getsize(f'{D}/nz{i//W}.npz')/1e6,'MB')
S=[]
for l in ('deer','deer','sheep','dog','goat','wallaby','human','vehicle'):
    L=[(r,f) for r in R if r['label']==l for f in r['frames']]; row=[]
    for r,f in random.sample(L,min(6,len(L))):
        a=f[1].astype(float); lo,hi=np.percentile(a,[1,99.8]); im=cv2.cvtColor(np.clip((a-lo)/max(hi-lo,12)*255,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR); im=cv2.resize(im,(320,240),interpolation=cv2.INTER_NEAREST)
        for g,x0,y0,x1,y1 in f[2]: cv2.rectangle(im,(x0*2,y0*2),(x1*2,y1*2),(80,220,80) if g==l else (60,60,230),1); cv2.putText(im,g[:9],(x0*2,y0*2-2),0,.35,(0,255,255),1)
        cv2.putText(im,f"{l} {r['part']} {r['place']}",(4,236),0,.4,(255,200,0),1); row.append(im)
    S.append(np.hstack(row+[np.zeros((240,320,3),np.uint8)]*(6-len(row))))
cv2.imwrite(OUT+'/look.jpg',np.vstack(S),[1,85])
