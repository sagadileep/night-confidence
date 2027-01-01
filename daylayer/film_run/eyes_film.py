
"""Eye test for the films: every place where the light comes on, as a short moving picture. Rules: RULES.md"""
import base64,random,zipfile; exec(open('film_count.py').read().split("if __name__=='__main__':")[0])
SEED=int(os.environ['SEED']); Z=zipfile.ZipFile(NR+'/../lynred/LYNRED_stereovision_V2.zip'); R=zipfile.ZipFile(NR+'/../lynred/LYNRED_range_estimation_V2.zip')
def dec(z,f): return cv2.imdecode(np.frombuffer(z.read(f),np.uint8),0)
pic=lambda s,i:dec(Z,f'stereo_dataset/sequence_{s}/sequence_ir_1/8bits/image_{i:07d}.png')
def follow(s,i,b,d,n):
    """the same thing in the pictures before or after, by the finds; stays where it was when there is none"""
    P={}; last=b
    for j in range(1,n+1):
        k=i+d*j
        if not 1<=k<=1800: break
        C=[f for f in J[f'{s}/1/{k:04d}'] if T.iou(f[1:],last)>.2]
        if C: last=max(C,key=lambda f:T.iou(f[1:],last))[1:]
        P[k]=last
    return P
L=[dict(l,check=c) for c in(0,1) for s in SEQ for p in range(STEP) for l in lights(s,p,c)]
for l in L: l['where']={**follow(l['s'],l['start'],l['looks'][0][1],-1,10),l['start']:l['looks'][0][1],**follow(l['s'],l['start'],l['looks'][0][1],1,25)}
G=[]                                                     # the same thing in several of the ten counts is shown once
for l in sorted(L,key=lambda l:(l['s'],l['start'])):
    for g in G:
        if g[0]['s']==l['s'] and any(T.iou(m['where'][k],l['where'][k])>.35 for m in g for k in set(m['where'])&set(l['where'])): g.append(l); break
    else: G.append([l])
random.seed(5); P=[]
for g in G: m=sorted(g,key=lambda l:l['start'])[len(g)//2]; P.append(dict(kind='light',s=m['s'],i=m['start'],where=m['where'],members=[(l['s'],l['start'],[round(v,1) for v in l['looks'][0][1]],l['check']) for l in g]))
print('places',len(P),{s:sum(p['s']==s for p in P) for s in SEQ})
random.seed(SEED); A=json.load(R.open('range_dataset/metadata/labels.json')); nm={i['id']:i['file_name'] for i in A['images']}; lab={}
for a in A['annotations']:
    n=nm[a['image_id']]
    if n.startswith('vga/') and '/night/' in n and 'no_bike' in n: x,y,w,h=a['bbox']; lab[n]=[x,y,x+w,y+h]
num=lambda n:int(n[-12:-4]); at=lambda n,k:n[:-12]+'%08d.png'%k; names=[n for n in lab if 14<=lab[n][3]-lab[n][1]<=70]; random.shuffle(names); c=0; used=set()
for n in names:
    fr={k:at(n,num(n)+k) for k in range(-10,26,5)}; d=n.rsplit('/',1)[0]
    if d in used or sum(v in lab for v in fr.values())<6: continue
    used.add(d); last=lab[n]; w={}
    for k,v in fr.items(): last=lab.get(v,last); w[k]=last
    try: [R.getinfo('range_dataset/8bits/'+v) for v in fr.values()]
    except KeyError: continue
    P.append(dict(kind='known',files={k:v for k,v in fr.items()},where=w)); c+=1
    if c==15: break
c=0
while c<20:
    s=random.choice(SEQ); i=random.randint(20,1770); im=pic(s,i).astype(np.float32); h=random.choice([18,22,28,36,46,60]); w=int(h*.42); x=random.randint(8,625-w); y=random.randint(130,270); b=[x,y,x+w,y+h]; S_=im[y:y+h,x:x+w]
    if S_.max()-np.median(im[y:y+h,max(x-2*w,0):x+3*w])<50: continue
    t=im[max(y-6,0):y+h+6,max(x-6,0):x+w+6]; W={}; ok=True
    for d in(-1,1):
        cx,cy=x,y; tt=t
        for k in range(i,i+(-15 if d<0 else 30),5*d):
            q=pic(s,k).astype(np.float32); x0,y0=max(int(cx)-30,0),max(int(cy)-22,0); r=q[y0:int(cy)+h+28,x0:int(cx)+w+36]
            if r.shape[0]<tt.shape[0] or r.shape[1]<tt.shape[1]: ok=False; break
            m=cv2.minMaxLoc(cv2.matchTemplate(r,tt,cv2.TM_CCOEFF_NORMED)); cx,cy=x0+m[3][0]+6,y0+m[3][1]+6; W[k]=[cx,cy,cx+w,cy+h]; ok&=m[1]>.5
            if any(T.iou(f[1:],W[k])>0 for f in J[f'{s}/1/{k:04d}']): ok=False
    if not ok: continue
    P.append(dict(kind='nothing',s=s,i=i,where=W)); c+=1
random.shuffle(P)
def cut(im,u,v,w,h,W,mark=None):
    s=W/w; H=int(h*s); o=cv2.warpAffine(im,np.float32([[s,0,W/2-u*s],[0,s,H/2-v*s]]),(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=50).astype(np.float32); a,z=np.percentile(o,[1,99.7]); o=cv2.cvtColor((np.clip((o-a)/max(z-a,20),0,1)*255).astype(np.uint8),8)
    if mark:
        x0,y0,x1,y1=mark; p=[int((x0-u)*s+W/2)-5,int((y0-v)*s+H/2)-5,int((x1-u)*s+W/2)+5,int((y1-v)*s+H/2)+5]
        for X,Y,i,j in((p[0],p[1],1,1),(p[2],p[1],-1,1),(p[0],p[3],1,-1),(p[2],p[3],-1,-1)): cv2.line(o,(X,Y),(X+12*i,Y),(0,220,255),2); cv2.line(o,(X,Y),(X,Y+12*j),(0,220,255),2)
    return 'data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',o,[1,82])[1]).decode()
I=[]
for p in P:
    fr={k:dec(R,'range_dataset/8bits/'+v) for k,v in p['files'].items()} if p['kind']=='known' else {k-p['i']:pic(p['s'],k) for k in range(p['i']-10,p['i']+26,5) if k in p['where']}
    wh={k:p['where'][k if p['kind']=='known' else k+p['i']] for k in fr}; b=wh[0]; z=max(max(q[3]-q[1] for q in wh.values()),16)*1.9; cu,cv_=min(max((b[0]+b[2])/2,120),520),min(max((b[1]+b[3])/2,80),400)
    I.append([[cut(fr[k],(wh[k][0]+wh[k][2])/2,(wh[k][1]+wh[k][3])/2,z,z,300) for k in sorted(fr)],cut(fr[0],cu,cv_,240,160,720,b)])
json.dump(P,open(os.environ['KEY'],'w')); html=open('eyes_film_page.html').read().replace('/*PICS*/[]',json.dumps(I)).replace('WHO',os.environ['WHO']); open(os.environ['OUTH'],'w').write(html); print('all',len(P),collections.Counter(p['kind'] for p in P),'MB',round(len(html)/1e6,1))
