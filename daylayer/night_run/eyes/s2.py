src=open('/tmp/w2.py').read();a=src.index("F=[]\nfor _,s,_,k,G in Q:");exec(src[:a])
import random
def false(fn):
    F=[]
    for _,s,_,k,G in Q:
        K=[]
        for c in sorted(fn(k),key=lambda c:-c['s']):
            b=c['b']
            if any(T.iou(b,x)>.5 for x in K):continue
            K.append(b)
            if not any(T.iou(b,x)>.1 or T.on(b,x) or (x[0]<=(b[0]+b[2])/2<=x[2] and x[1]<=(b[1]+b[3])/2<=x[3]) for _,x in G):F.append((c['s'],k,b))
    return sorted(F,key=lambda f:-f[0])
FF=false(join);FO=false(lambda k:[dict(s=x[0],b=x[1:]) for x in slim(D['old'][k])])
UNSURE={26,28};yes=[f for i,f in enumerate(FF[:30],1) if i not in UNSURE];same=lambda f,L:any(f[1]==g[1] and T.iou(f[2],g[2])>.3 for g in L)
print('strict limit now',round(FF[18][0],3));R=[f for f in FF if not same(f,yes)];RO=[f for f in FO if not same(f,yes)];tf,to=R[18][0],RO[18][0];print('four: limit after his look',round(tf,3),'old',round(FO[18][0],3),'->',round(to,3),'| of the 18 strongest of old he has seen',sum(same(f,FF[:30]) for f in FO[:18]))
Z2,P=T.nights();g=np.random.default_rng(0);need=97.4
def run(fn,t):
    S=collections.defaultdict(list)
    for _,s,d,k,b in P:S[s,d].append(max([c['s'] for c in fn(k) if T.on(c['b'],b)],default=0))
    out={}
    for s in sorted({s for s,_ in S}):
        DI=sorted(d for q,d in S if q==s);c=0
        for _ in range(2000):
            x=200-g.random()*9.26;last=False;got=0
            while x>0:
                d=next((q for q in DI if q>=x),None);h=d is not None and S[s,d][g.integers(len(S[s,d]))]>t
                if h and last:got=x;break
                last=h;x-=9.26
            c+=got>=need
        out[s.split('/night/')[0]+' '+('dog' if 'dog_no_bike' in s and 'no_dog' not in s else s[-5:])]=round(c/20)
    return round(np.mean(list(out.values()))),out
o1=lambda k:[dict(s=x[0],b=x[1:]) for x in slim(D['old'][k])]
print('four, limit after his look (floor):',run(join,tf));print('old, same:',run(o1,to))
# second sheet: next finds of both, plus hidden controls
random.seed(12);U=[]
for f in FF[25:75]+FO[:45]:
    if not same(f,FF[:30]) and not any(f[1]==u[1] and T.iou(f[2],u[2])>.3 for u in U):U.append((f[1],f[2],'find'))
print('new places',len(U))
lab=[(k,b) for _,s,_,k,G in Q for c,b in G if c==2 and 16<=b[3]-b[1]<=60];U+=[(k,b,'known person') for k,b in random.sample(lab,12)]
ir=[q for q in Q];n=0;seen={(u[0]) for u in U}
while n<12:                                              # warm or busy spots where no detector and no label sees anybody
    _,s,_,k,G=random.choice(ir);im=cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/'+k),np.uint8),0).astype(np.float32);h=random.choice([18,22,28,36,46]);w=int(h*.42);x=random.randint(5,630-w);y=random.randint(120,260);b=[x,y,x+w,y+h];A=im[y:y+h,x:x+w]
    if A.max()-np.median(im[y:y+h,max(x-2*w,0):x+3*w])<60:continue
    if any(T.iou(b,c['b'])>0 for c in join(k)) or any(T.iou(b,x_)>0 for _,x_ in G):continue
    U.append((k,b,'nothing'));n+=1
random.shuffle(U)
def cut(im,b):
    x0,y0,x1,y1=b;h=max(y1-y0,18)*1.25;u,v=(x0+x1)/2,(y0+y1)/2;s=240/(2*h);o=cv2.warpAffine(im,np.float32([[s,0,120-u*s],[0,s,120-v*s]]),(240,240),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=60).astype(np.float32);lo_,hi=np.percentile(o,[1,99.7]);o=cv2.cvtColor((np.clip((o-lo_)/max(hi-lo_,20),0,1)*255).astype(np.uint8),8);p=[int((x0-u)*s+120)-4,int((y0-v)*s+120)-4,int((x1-u)*s+120)+4,int((y1-v)*s+120)+4]
    for X,Y,a,c in((p[0],p[1],1,1),(p[2],p[1],-1,1),(p[0],p[3],1,-1),(p[2],p[3],-1,-1)):cv2.line(o,(X,Y),(X+14*a,Y),(0,220,255),2);cv2.line(o,(X,Y),(X,Y+14*c),(0,220,255),2)
    return o
TT=[]
for i,(k,b,_) in enumerate(U,1):
    im=cv2.imdecode(np.frombuffer(Z.read('detection_dataset/infrared/'+k),np.uint8),0);t=cv2.copyMakeBorder(cut(im,b),36,6,5,5,cv2.BORDER_CONSTANT,value=(35,30,28));cv2.putText(t,str(i),(8,28),cv2.FONT_HERSHEY_DUPLEX,.95,(255,255,255),1,cv2.LINE_AA);TT.append(t)
while len(TT)%8:TT.append(np.full_like(TT[0],25))
cv2.imwrite('../Is_this_a_person_2_PRIVATE.png',np.vstack([np.hstack(TT[r:r+8]) for r in range(0,len(TT),8)]));json.dump(dict(places=U,first_yes=[[f[0],f[1],f[2]] for f in yes]),open('results/sheet2.json','w'));print('sheet 2 has',len(U),'places')
