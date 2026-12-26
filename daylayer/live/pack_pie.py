import glob,re,pickle,numpy as np,xml.etree.ElementTree as E,os,collections
import sys; R=sys.argv[1].rstrip('/')+'/'      # folder with the three unpacked annotation folders of PIE
R=R; F=1004.6; U0=960.; VH=573.55+F*np.tan(np.radians(10)); D={}; fps=30
for f in sorted(glob.glob(R+'annotations/set*/*_annt.xml')):
    s,v=re.findall(r'(set\d+)/(video_\d+)',f)[0]; A={p.get('id'):p.attrib for p in E.parse(R+f'annotations_attributes/{s}/{v}_attributes.xml').getroot()}; ob=[q.attrib for q in E.parse(R+f'annotations_vehicle/{s}/{v}_obd.xml').getroot()]
    n=len(ob); sp=np.array([float(q['OBD_speed']) for q in ob])/3.6; g=np.array([float(q['GPS_speed']) for q in ob])/3.6; hd=np.unwrap(np.radians([float(q['heading_angle']) for q in ob])); gy=np.array([[float(q['gyro'+a]) for a in 'XYZ'] for q in ob]); P=collections.defaultdict(list)
    for t in E.parse(f).getroot().iter('track'):
        if t.get('label')!='pedestrian': continue
        for b in t.iter('box'):
            k=int(b.get('frame'))
            if k%3 or b.get('outside')=='1': continue
            a={q.get('name'):q.text for q in b.iter('attribute')}; P[k//3].append((a['id'],float(b.get('xtl')),float(b.get('ytl')),float(b.get('xbr')),float(b.get('ybr')),a['cross'],a['action'],a['occlusion']))
    D[f'{s}/{v}']=dict(sp=sp[::3],gps=g[::3],hd=hd[::3],gy=gy[::3],P=dict(P),A=A); 
pickle.dump(D,open(sys.argv[2],'wb')); print(len(D),'videos',sum(len(d['sp']) for d in D.values())/600,'min'); print(collections.Counter(a['crossing'] for d in D.values() for a in d['A'].values())); print(collections.Counter(b[5] for d in D.values() for q in d['P'].values() for b in q))
