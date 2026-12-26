"""what is in the New Zealand heat videos (Cacophony Project, LILA, CDLA-Permissive)? Prints the labels, and packs example pictures"""
import json,zipfile,urllib.request as u,collections,os,io
B='https://storage.googleapis.com/public-datasets-lila/nz-thermal/'
os.makedirs('/content/nz',exist_ok=True)
for f in ('new-zealand-wildlife-thermal-imaging-metadata.json.zip','new-zealand-wildlife-thermal-imaging-splits.zip'):
    if not os.path.exists('/content/nz/'+f): u.urlretrieve(B+f,'/content/nz/'+f)
z=zipfile.ZipFile('/content/nz/new-zealand-wildlife-thermal-imaging-metadata.json.zip'); print([ (i.filename,i.file_size) for i in z.infolist()][:5]); d=json.loads(z.read([n for n in z.namelist() if n.endswith('.json')][0])); print(d['info']); C=d['clips']; print(len(C)); print(json.dumps(C[5])[:1800])
c=collections.Counter(l for q in C for l in set(q.get('labels') or [])); print('labels',c.most_common(60)); print('sizes',collections.Counter((q['width'],q['height']) for q in C).most_common(5)); print('places',len(set(q.get('location') for q in C)))
s=zipfile.ZipFile('/content/nz/new-zealand-wildlife-thermal-imaging-splits.zip'); print([(i.filename,i.file_size) for i in s.infolist()][:6])
q=C[5]; print(q.keys())
for k in q:
    if 'file' in k: print(k,q[k])
