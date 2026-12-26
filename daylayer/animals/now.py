# where are the animals in the raw files?
import json,zipfile,urllib.request as u,random,sys,os,numpy as np,cv2,h5py,time; OUT=sys.argv[1]; B='https://storage.googleapis.com/public-datasets-lila/nz-thermal/'; random.seed(1)
z=zipfile.ZipFile('/content/nz/new-zealand-wildlife-thermal-imaging-metadata.json.zip'); C=json.loads(z.read(z.namelist()[0]))['clips']; by={q['id']:q for q in C}
D=[q for q in C if 'deer' in (q.get('labels') or [])]; f='/content/nz/a.hdf5'; t=time.time(); u.urlretrieve(B+'hdf/'+D[0]['hdf_filename'],f); print('seconds',time.time()-t,os.path.getsize(f)); h=h5py.File(f)
def show(n,o):
    print(n,getattr(o,'shape',''),getattr(o,'dtype',''),{k:(str(v)[:160]) for k,v in o.attrs.items()})
print({k:str(v)[:200] for k,v in h.attrs.items()}); h.visititems(show)
rows=[]
for l in ('deer','deer','deer','dog','sheep','wallaby'):
    L=[q for q in C if l in (q.get('labels') or [])]; row=[]
    for q in random.sample(L,6):
        try: 
            u.urlretrieve(B+'videos/'+q['video_filename'],'/content/nz/v.mp4'); T=[k for k in q['tracks'] if any(x['label']==l for x in k.get('tags',[]))]; c=cv2.VideoCapture('/content/nz/v.mp4'); c.set(1,(T[0]['start_frame']+T[0]['end_frame'])//2); ok,im=c.read(); im=cv2.resize(im,(320,240),interpolation=cv2.INTER_NEAREST); cv2.putText(im,f"{l} {q['id']} loc{q['location']}",(4,14),0,.45,(0,255,255),1); row.append(im)
        except Exception as e: print(l,q['id'],e)
    rows.append(np.hstack(row+[np.zeros((240,320,3),np.uint8)]*(6-len(row))))
cv2.imwrite(OUT+'/look.jpg',np.vstack(rows),[1,85]); import collections
for l in ('deer','sheep','dog','goat','wallaby'): print(l,collections.Counter(q['location'] for q in C if l in (q.get('labels') or [])).most_common(25))
