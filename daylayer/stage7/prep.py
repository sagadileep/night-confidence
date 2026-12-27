from sim import *; import cv2
L.CW,L.CH=1920,1200; f='/home/claude/et/drives/c'; d=Drive(f); V=L.View(d); A,Z=44,147; n=Z-A+1
raw=np.lib.format.open_memmap('raw.npy','w+',np.uint8,(n,1200,1920,3)); view=np.lib.format.open_memmap('view.npy','w+',np.uint8,(n,1200,1920,3)); th=np.zeros((n,384,480),np.uint8); L.my['light']=1.55
_n=np.float32
for k in range(A-14,Z+1):
    r=cv2.imread(d.file('rgb',k)); h=cv2.imread(d.file('thermal',k),0); m,_=V.make(r,h)
    if k>=A: raw[k-A]=r; view[k-A]=m; th[k-A]=h
np.save('th.npy',th); print(V.gain, view[60].mean(), raw[60].mean()); O=pickle.load(open('c.pkl','rb'))
import collections; C=collections.defaultdict(list)
for o in O:
    for q in o['P']: C[q['id']].append((o['k'],round(q['dist']),'L' if q['lit'] else '',int(q['a'] is not None)))
for i,v in C.items(): print(i,len(v),v[0],v[-1])
print([(o['k'],round(o['ego']*3.6,1),round(o['ds'],1),round(o['yel'],1),round(o['red'],1)) for o in O[44::15]])
