from sim import *; import cv2
L.CW,L.CH=1920,1200
for tag,f,A,Z in (('rain','/home/claude/lv/drives/1_heavy_rain',10,124),('dry','/home/claude/lv/drives/3_dry_fast',0,45)):
    d=Drive(f); V=L.View(d); L.my['light']=1.55; n=Z-A+1; raw=np.lib.format.open_memmap(tag+'_raw.npy','w+',np.uint8,(n,1200,1920,3)); view=np.lib.format.open_memmap(tag+'_view.npy','w+',np.uint8,(n,1200,1920,3)); th=np.zeros((n,384,480),np.uint8)
    for k in range(max(A-10,0),Z+1):
        r=cv2.imread(d.file('rgb',k)); h=cv2.imread(d.file('thermal',k),0); m,_=V.make(r,h)
        if k>=A: raw[k-A]=r; view[k-A]=m; th[k-A]=h
    np.save(tag+'_th.npy',th); print(tag,n,view[20].mean(),raw[20].mean())
# the whole list of people, also remembered ones, and the place of the person from the car's own movement
import live as LL; d=Drive('/home/claude/lv/drives/1_heavy_rain'); O=pickle.load(open('1_heavy_rain.pkl','rb')); W=d.pose
last=[(o['k'],q) for o in O for q in o['P'] if q['id']==1 and q['a'] and o['k']>=68]; P=np.median([(W[k]@np.array([*q['X'][:2],0,1.]))[:2] for k,q in last],0); geo=[]
for k in range(d.n): X=np.linalg.inv(W[k])@np.array([*P,W[k][2,3],1.]); geo.append([float(X[0]),float(X[1]),float(np.hypot(X[0],X[1]))])
json.dump(geo,open('geo.json','w')); print([(k,round(geo[k][2],1)) for k in range(36,100,4)])
try:
    import pickle as pk; F=pk.load(open('/home/claude/jn/fast.pkl','rb')); print(type(F),list(F)[:5] if hasattr(F,'__iter__') else '')
except Exception as e: print(repr(e)[:100])
