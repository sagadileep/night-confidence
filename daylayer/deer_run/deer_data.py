"""the teaching day of the deer filmed from a car -> one file. usage: python deer_data.py Deer.v3i.yolov8.zip out.npz. Days for the exam are never opened (RULES6.md)"""
import sys,os,re,json,zipfile,numpy as np,cv2
def take(n):
    m=re.match(r'bw_(\d{8})_(\d{6})_frame_(\d+)',os.path.basename(n)); return int(m[3]) if m and m[1]=='20250601' and m[2]<'211000' else None
def box(l):
    q=[float(v) for v in l.split()[1:]]
    if len(q)==4: x,y,a,b=q; return [(x-a/2)*256,(y-b/2)*192,(x+a/2)*256,(y+b/2)*192]
    if len(q)>4: return [min(q[::2])*256,min(q[1::2])*192,max(q[::2])*256,max(q[1::2])*192]
Z=zipfile.ZipFile(sys.argv[1]); N=sorted((n for n in Z.namelist() if n.endswith('.jpg') and '/images/' in n and take(n) is not None),key=take)[::2]; F,J,wiped=[],[],0
for n in N:
    a=cv2.imdecode(np.frombuffer(Z.read(n),np.uint8),0)
    if a.shape!=(192,256): continue
    B=[b for l in Z.read(n.replace('/images/','/labels/')[:-4]+'.txt').decode().splitlines() for b in [box(l)] if b]
    # small spots as bright as the deer that nobody named are often deer too: painted over, so nothing wrong is taught
    if B:
        top=np.median([np.percentile(a[int(max(b[1],0)):int(b[3])+1,int(max(b[0],0)):int(b[2])+1],95) for b in B]); k,l,s,_=cv2.connectedComponentsWithStats((a>max(.85*top,np.median(a)+60)).astype(np.uint8)); m=np.zeros_like(a)
        for i in range(1,k):
            x,y,w,h,c=s[i]
            if c>=4 and w<34 and h<34 and not any(x<b[2]+3 and b[0]-3<x+w and y<b[3]+3 and b[1]-3<y+h for b in B): m[max(y-2,0):y+h+2,max(x-2,0):x+w+2]=1; wiped+=1
        for b in B: m[int(max(b[1],0)):int(b[3])+1,int(max(b[0],0)):int(b[2])+1]=0
        if m.any(): a=cv2.inpaint(a,m,3,cv2.INPAINT_TELEA)
    F.append(a); J.append([[round(v,1) for v in b] for b in B])
np.savez(sys.argv[2]+'.part.npz',F=np.stack(F),J=json.dumps(J)); os.replace(sys.argv[2]+'.part.npz',sys.argv[2]); print('deer pictures from a car',len(F),'deer',sum(map(len,J)),'spots without a name painted over',wiped,flush=True)
