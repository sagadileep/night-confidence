# example pictures and what lies in the files of one video
import json,zipfile,urllib.request as u,random,sys,os,numpy as np,cv2; OUT=sys.argv[1]; B='https://storage.googleapis.com/public-datasets-lila/nz-thermal/'; random.seed(1)
z=zipfile.ZipFile('/content/nz/new-zealand-wildlife-thermal-imaging-metadata.json.zip'); C=json.loads(z.read(z.namelist()[0]))['clips']; rows=[]
import collections; print('sizes',collections.Counter((q.get('width'),q.get('height')) for q in C).most_common(5))
for l in ('deer','sheep','dog','goat','wallaby','cat','leporidae','possum','human','vehicle'):
    L=[q for q in C if l in (q.get('labels') or []) and q.get('tracks')]; print(l,len(L),'places',len({q.get('location') for q in L}),'tracks',sum(any(t['label']==l for t in k.get('tags',[])) for q in L for k in q['tracks'])); row=[]
    for q in random.sample(L,6):
        try:
            t=[k for k in q['tracks'] if any(x['label']==l for x in k.get('tags',[]))][0]; f='/content/nz/'+q['video_filename']; u.urlretrieve(B+'videos/'+q['video_filename'],f); m=json.loads(u.urlopen(B+'videos/'+q['metadata_filename']).read()) if not row and l=='deer' else None
            if m: print(json.dumps(m)[:1500])
            c=cv2.VideoCapture(f); n=int(c.get(7)); k=(t['start_frame']+t['end_frame'])//2; c.set(1,k); ok,im=c.read(); print(l,q['id'],im.shape,n,'frames',t['start_frame'],t['end_frame']); im=cv2.resize(im,(320,240),interpolation=cv2.INTER_NEAREST); cv2.putText(im,l,(4,14),0,.5,(0,255,255),1); row.append(im)
        except Exception as e: print(l,q['id'],repr(e)[:200])
    row+=[np.zeros((240,320,3),np.uint8)]*(6-len(row)); rows.append(np.hstack(row))
cv2.imwrite(OUT+'/look.jpg',np.vstack(rows),[1,85])
for p in ('hdf/','videos/'):
    try: r=u.urlopen(u.Request(B+p+C[5]['hdf_filename' if p=='hdf/' else 'filtered_video_filename'],method='HEAD')); print(p,r.headers['Content-Length'])
    except Exception as e: print(p,e)
