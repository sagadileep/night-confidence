import subprocess,json;from comp9 import *
FW,FH=1920,1080;TOP=112;N0,N1=10296,10382;INF={int(k):v for k,v in json.load(open('inf.json')).items()} if os.path.exists('inf.json') else {}
AMB=(31,190,255);OK=(140,200,120)
def base():f=np.zeros((FH,FW,3),np.uint8);f[:]=BGC;return f
def head(f,a,b,o=1.):put(f,txt(a,40,True),56,26,o);put(f,txt(b,28,False,SOFT),FW-56,38,o,'r')
def foot_(f,a,b='',o=1.):put(f,txt(a,34,True),56,TOP+VH+26,o);put(f,txt(b,27,False,SOFT),56,TOP+VH+74,o)
@lru_cache(8)
def camr(n):return cv2.imread(f'{NS}/RGB/{n:06d}.png')
cam=lambda n:cv2.resize(camr(int(round(n))),(VW,VH),interpolation=cv2.INTER_CUBIC)
def thp(t):g=cv2.GaussianBlur(t,(0,0),.7);m=np.median(g);v=np.clip((g-m+110)/330,0,1)**.9;return (v*255).astype(np.uint8)
@lru_cache(8)
def thr_(n):
    v=cv2.resize(thp(th(n)),(1920,774),interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(v,8)
def therm(n,o=1.,s=1.):
    """thermal picture with what the detector found in exactly this picture"""
    n=int(round(n));f=np.zeros((VH,VW,3),np.uint8);f[:]=BGC;v=thr_(n).copy();e={q['id']:q for q in state(n)}
    B=[q for q in O[n] if q['c']==0 and q.get('id') in e]
    for q in B:
        b=q['b']*3;p=6;cv2.rectangle(v,(int(b[0]-p),int(b[1]-p)),(int(b[2]+p),int(b[3]+p)),AMB,3,cv2.LINE_AA)
    if B:
        d=min(e[q['id']]['p'][1]-NT[n][1,3] for q in B);x=min(q['b'][0] for q in B)*3;y=min(q['b'][1] for q in B)*3
        if d>1.5:put(v,txt(f'{d:.0f} m' if d<100 else '',34,True,(20,20,20),(255,190,31,255),9),x-4,max(4,y-66))
    f[33:33+774]=v;return f
def tag(v,k):
    for a,p,c,L in INF.get(k,[]):
        if p is None or L<1.5:continue
        p=np.array(p);w=tuple(reversed(c)) if c else (216,216,205);put(v,txt(f'{L:.0f} m',30,True,(20,20,20),(*[int(x) for x in w],255),8),float(np.clip(p[:,0].mean(),60,VW-60)),max(4,p[:,1].min()-60),1,'c')
def dayv(k,t=True):v=cv2.imread(f'f/{k:03d}.jpg');(tag(v,k) if t else 0);return v
def bar(f,x,y,w,n):
    """what each camera has found so far"""
    for r,(nm,hit) in enumerate((('Normal camera',lambda m:False),('Thermal camera',lambda m:any(q['c']==0 and q.get('id') is not None for q in O[m])))):
        yy=y+r*46;put(f,txt(nm,25,True),x,yy);X=x+230;W_=w-230;cv2.rectangle(f,(X,yy+6),(X+W_,yy+28),(52,46,43),-1)
        for m in range(10300,int(min(n,10382))+1):
            if hit(m):a=X+W_*(m-10296)/86;cv2.rectangle(f,(int(a),yy+6),(int(a+W_/86+.99),yy+28),AMB,-1)
        a=int(X+W_*(min(n,10382)-10296)/86);cv2.line(f,(a,yy),(a,yy+34),INK,2)
MOM=[4592,11761,9520,5202,10023,8321]
def moments():
    from s import B as BB;import urllib.request as u
    from ultralytics import YOLO
    Y=YOLO('/home/claude/mc/multicam_results/yolov8s_multicam.pt');R=[]
    for n in MOM:
        for k in('RGB','Thermal'):
            p=f'mo/{k}{n}.png'
            if not os.path.exists(p):open(p,'wb').write(u.urlopen(BB+f'snu_evening/{k}/{n:06d}.png').read())
        t=cv2.imread(f'mo/Thermal{n}.png',-1);t=(t if t.ndim==2 else t[...,0]).astype(np.float32);g=cv2.GaussianBlur(t,(0,0),.7);v=cv2.cvtColor(cv2.resize((np.clip((g-np.median(g)+90)/350,0,1)*255).astype(np.uint8),None,fx=2,fy=2,interpolation=2),8);b=Y.predict(v,imgsz=(544,1280),conf=.25,classes=[0],verbose=False)[0].boxes.xyxy.cpu().numpy()/2
        w=cv2.cvtColor(cv2.resize(thp(t),(940,379),interpolation=2),8)
        for q in b*(940/640):cv2.rectangle(w,(int(q[0]-3),int(q[1]-3)),(int(q[2]+3),int(q[3]+3)),AMB,3,cv2.LINE_AA)
        R.append((cv2.resize(cv2.imread(f'mo/RGB{n}.png'),(940,411),interpolation=3)[16:395],w,len(b)));print(n,len(b))
    return R
def res(f,o=1.):
    D=json.load(open('/home/claude/dt/res.json'));head(f,'How often is a person found at night?','10 other night drives, labelled by hand',o);C=(('Normal camera','c',(150,140,135)),('Normal camera, brightened','b',(205,190,180)),('Thermal camera','t',AMB),('Both together','e',(120,200,110)))
    x0,w,y=500,1200,150
    for nm,t in(('All, up to 60 m','All, up to 60 m'),('30 to 60 m','Far away, 30 to 60 m'),('Rain','In the rain')):
        put(f,txt(t,32,True),56,y+48,o);put(f,txt(f"{D[nm]['n']} labelled people",24,False,SOFT),56,y+94,o)
        for j,(l,k,c) in enumerate(C):
            v=D[nm][k];yy=y+j*50;cv2.rectangle(f,(x0,yy),(x0+int(w*max(v,.003)),yy+36),tuple(int(q*o+b*(1-o)) for q,b in zip(c,BGC)),-1,cv2.LINE_AA);put(f,txt(f'{100*v:.0f} %',28,True),x0+w*v+14,yy-1,o)
        y+=250
    x=56
    for l,k,c in C:cv2.rectangle(f,(x,912),(x+26,938),c,-1);put(f,txt(l,26),x+38,908,o);x+=txt(l,26).shape[1]+90
    put(f,txt('Same number of false alarms for each: 1 in 10 pictures. Few drives, so the numbers can still move a lot.',26,False,SOFT),56,968,o);put(f,txt('In the rain people are visible to the thermal camera, but our detector misses them. That is the next thing to fix.',26,False,SOFT),56,1008,o)
FPS=30
def clip():
    k=1/3
    # 0 title
    for i in range(90):
        f=base();o=ez(i/15)*ez((90-i)/12);put(f,txt('Night Confidence',84,True),FW/2,400,o,'c');put(f,txt('A dark road with people on it, seen by three kinds of eyes',38,False,SOFT),FW/2,525,o,'c');put(f,txt('Real recording, Seoul, 1 September 2021',28,False,SOFT),FW/2,600,o,'c');yield f
    n=258
    for i in range(n+66):
        j=min(i,n-1);x=N0+j*k;f=base();f[TOP:TOP+VH]=cam(x);head(f,'1  The normal camera','real speed' if i<n else 'stopped')
        if i<n:foot_(f,'Can you see the two people?','They are standing beside the road on the right.' if i>110 else '',ez(i/12))
        else:foot_(f,'The person detector found nobody in all 83 pictures.','Also not after brightening the pictures. By eye there is a faint shape in the last second.',ez((i-n)/8))
        yield f
    for i in range(n):
        x=N0+i*k;f=base();f[TOP:TOP+VH]=therm(x);head(f,'2  The thermal camera','same seconds, real speed')
        foot_(f,'It sees body heat, not light.','First found 65 m away, almost 9 seconds before we reach them. No light needed.' if i>30 else '',ez(i/12));yield f
    m=516
    for i in range(m):
        f=base();f[TOP:TOP+VH]=dayv(i);x=N0+i/6;head(f,'3  What the driver would see','half speed');s=next(iter(INF.get(i,[])),None);c=s[2] if s else None;L=s[3] if s else 99
        if x<10300.5:a=('The same road, from a drive on a sunny afternoon three days later.','Drawn from where our car is now. Nobody found yet.')
        elif c is None and L>30:a=('Thin outline: people found, still far away.','Only the thermal camera found them. They are drawn from tonight\'s heat picture.')
        elif c is not None and L>9.6:a=('Yellow to red: they could still step in front of us.','The colour gets stronger the closer we are. Each driver can choose the range.')
        elif L>1:a=('Calm again: at walking speed they can no longer reach our lane in time.','')
        else:a=('Passed. The memory lets them go.','')
        foot_(f,*a);yield f
    for i in range(n):
        x=N0+i*k;f=base();W1=1280;v=cv2.resize(dayv(i*2),(W1,560),interpolation=3);f[TOP:TOP+560,24:24+W1]=v;w=568
        for q,(im,l) in enumerate(((cam(x),'Normal camera'),(therm(x)[33:807],'Thermal camera'))):
            h=int(w*im.shape[0]/im.shape[1]);y=TOP+q*292;f[y+34:y+34+h,1328:1328+w]=cv2.resize(im,(w,h),interpolation=3);put(f,txt(l,25,True),1328,y-2)
        head(f,'All together','same seconds, real speed');put(f,txt('What the driver would see',25,True,INK,(21,23,28,170),8),34,TOP+10);bar(f,56,760,1800,x);foot_(f,'Yellow: a person was found in this picture.','Thermal camera 68 of 83 pictures, normal camera 0 of 83. The memory fills the short gaps.');yield f
    for g,(a,b,c) in enumerate(R_):
        for i in range(42):
            f=base();o=ez(i/6);head(f,'Not one lucky moment','the same night drive');y=290;f[y:y+379,14:954]=a;f[y:y+379,966:1906]=b;put(f,txt('Normal camera',28,True),14,y-46);put(f,txt('Thermal camera',28,True),966,y-46);put(f,txt(f'{g+1} of {len(R_)}',28,False,SOFT),FW/2,y+410,1,'c');foot_(f,'Six other places on this drive. The normal camera\'s detector found nobody in any of them.','Chosen because the thermal camera shows people clearly. The next page is the fair count.');yield f
    if os.path.exists('/home/claude/dt/res.json'):
        for i in range(210):f=base();res(f,ez(i/12));yield f
    for i in range(165):
        f=base();o=ez(i/12)*ez((165-i)/12);put(f,txt('What to know',48,True),160,190,o)
        for j,l in enumerate(('Calculated afterwards from recorded drives. It is not live and not a driving aid.','Distance comes from how tall a person looks, so far away it can be off by several metres, more for children.','That day\'s cars were removed from the daytime pictures and the gaps painted in.','This normal camera is darker than a driver\'s own eyes.','An alert colour means "could still step out", not "will".')):put(f,txt(l,32),160,300+j*74,o)
        put(f,txt('Data: STheReO (SNU and KAIST), DSERT-RoLL (KAIST), modified. Private version, not for publishing.',25,False,SOFT),160,760,o);put(f,txt('Independent student project by Saga Dileep Sai, made with AI help.',25,False,SOFT),160,804,o);yield f
if __name__=='__main__':
    mode=sys.argv[1];R_=moments()
    if mode=='still':
        want=[int(x) for x in sys.argv[2:]];L=[]
        for i,f in enumerate(clip()):
            if i in want:L.append(cv2.resize(f,(960,540),interpolation=3))
            if i>=max(want):break
        while len(L)%2:L.append(L[0]*0)
        cv2.imwrite('st.jpg',np.vstack([np.hstack(L[i:i+2]) for i in range(0,len(L),2)]))
    else:
        p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-c:v','libx264','-crf','19','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart','out.part.mp4'],stdin=subprocess.PIPE);c=0
        for f in clip():p.stdin.write(f.tobytes());c+=1
        p.stdin.close();assert p.wait()==0;os.replace('out.part.mp4','out.mp4');print(c/30,'s')
