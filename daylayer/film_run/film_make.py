
"""The film from the moving car (private, LYNRED): left what the driver sees with our light spots, right what the heat camera sees. Finds and light exactly as counted (first of the ten counts)."""
import zipfile,subprocess; exec(open('film_count.py').read().split("if __name__=='__main__':")[0])
Z=zipfile.ZipFile(NR+'/../lynred/LYNRED_stereovision_V2.zip'); C=json.loads(Z.read('stereo_dataset/metadata/intrinsic_extrinsic_parameters.json')); W,H=1920,1080; PW,PH=952,714; X0,X1,Y0=4,964,128
def rgbmap(s,x,y,Zm):
    c=C[f'sequence_{s}_1.yaml']['cameras']; K1=np.array(c['IR']['intrinsics'])[:3,:3]; K0=np.array(c['RGB']['intrinsics'])[:3,:3]; E=np.array(c['IR']['extrinsics']); p=np.array([(x-K1[0,2])/K1[0,0]*Zm,(y-K1[1,2])/K1[1,1]*Zm,Zm]); q=E[:3,:3].T@(p-E[:3,3]); return K0[0,0]*q[0]/q[2]+K0[0,2],K0[1,1]*q[1]/q[2]+K0[1,2]
def dec(f,m): return cv2.imdecode(np.frombuffer(Z.read(f),np.uint8),m)
def txt(o,t,x,y,s=.8,c=(235,235,235),w=1): cv2.putText(o,t,(x,y),cv2.FONT_HERSHEY_DUPLEX,s,c,w,cv2.LINE_AA)
def timeline(s):
    """for every picture the lit people: box, how far the light is faded in, metres"""
    O=collections.defaultdict(list)
    for l in lights(s,0,0):
        K=[(i,b) for i,b,_ in l['looks'] if b]; end=l['looks'][-1][0]; box={}; last=K[0][1]; kn=dict(K)
        for i in range(l['start'],min(K[-1][0]+STEP,1801)):
            F=J[f'{s}/1/{i:04d}']; 
            if i in kn: last=kn[i]
            else:
                Cn=[f for f in F if T.iou(f[1:],last)>.3]
                if Cn: last=max(Cn,key=lambda f:T.iou(f[1:],last))[1:]
            box[i]=last
        I=sorted(box); B_=np.array([box[i] for i in I]); S_=np.stack([B_[max(j-2,0):j+3].mean(0) for j in range(len(I))]); ms=[]
        for i in I:
            o=[q for q in size(s,i,box[i]) if 1.<=q[1]<=2.3]; ms.append(o[0][3] if o else np.nan)
        for j,i in enumerate(I):
            v=[x for x in ms[max(j-12,0):j+1] if x==x]; O[i].append((S_[j],min((i-l['start']+1)/5,1)*min((I[-1]-i+1)/5,1),float(np.median(v)) if len(v)>=4 else None))
    for i in O:                                          # one person, one spot: of two lights on the same place the stronger stays
        K=[]
        for p in sorted(O[i],key=lambda p:-p[1]):
            if not any(T.iou(p[0],q[0])>.45 for q in K): K.append(p)
        O[i]=K
    return O
def frame(s,i,P,n):
    v=dec(f'stereo_dataset/sequence_{s}/sequence_vis_1/image_{i:07d}.jpg',1); h=dec(f'stereo_dataset/sequence_{s}/sequence_ir_1/8bits/image_{i:07d}.png',0); v=cv2.resize(v,(PW,PH),interpolation=cv2.INTER_AREA).astype(np.float32); k=PW/1280; m=np.zeros((PH,PW),np.float32); hh=cv2.cvtColor(cv2.resize(h,(PW,PH),interpolation=cv2.INTER_CUBIC),8); r=PW/640
    for b,a,z in P:
        D_=z or 40; x0,y0=rgbmap(s,b[0],b[1],D_); x1,y1=rgbmap(s,b[2],b[3],D_); cx,cy,bw,bh=(x0+x1)/2*k,(y0+y1)/2*k,max((x1-x0)*k,8),max((y1-y0)*k,16); sx,sy=bw*.75+5,bh*.55+5; R=int(3*max(sx,sy))+1; u0,u1,v0,v1=max(int(cx)-R,0),min(int(cx)+R,PW),max(int(cy)-R,0),min(int(cy)+R,PH)
        if u1<=u0 or v1<=v0: continue
        yy,xx=np.mgrid[v0:v1,u0:u1]; g=np.exp(-.5*(((xx-cx)/sx)**2+((yy-cy)/sy)**2)**1.5); m[v0:v1,u0:u1]=np.maximum(m[v0:v1,u0:u1],a*g)
    v=v*(1+1.5*m[...,None])+m[...,None]*np.array([10,24,30],np.float32); o=np.full((H,W,3),(26,22,20),np.uint8); o[Y0:Y0+PH,X0:X0+PW]=np.clip(v,0,255); 
    for b,a,z in P:
        q=[int(b[0]*r)-4,int(b[1]*r)-4,int(b[2]*r)+4,int(b[3]*r)+4]; L_=max(5,min(14,(q[2]-q[0])//3)); c=(0,int(120+100*a),int(155+100*a))
        for X,Y,sx,sy in((q[0],q[1],1,1),(q[2],q[1],-1,1),(q[0],q[3],1,-1),(q[2],q[3],-1,-1)): cv2.line(hh,(X,Y),(X+L_*sx,Y),c,2,cv2.LINE_AA); cv2.line(hh,(X,Y),(X,Y+L_*sy),c,2,cv2.LINE_AA)
    used=[]
    for b,a,z in sorted(P,key=lambda p:p[0][1]-p[0][3]):   # the nearest first; no text over another text
        if z and z<120:
            x,y=int(b[0]*r)-4,int(b[1]*r)-12; w=62
            if y>22 and x+w<PW and not any(abs(x-p)<w+6 and abs(y-t)<22 for p,t in used): txt(hh,f'{z:.0f} m',x,y,.62,(0,225,255)); used.append((x,y))
    o[Y0:Y0+PH,X1-8:X1-8+PW]=hh; txt(o,'Night Confidence',30,58,1.35,w=2); txt(o,'The heat camera finds people, the light shows them to the driver. Real night drive in town, nothing staged.',30,98,.72,(175,175,175))
    y=Y0+PH+44; txt(o,'What the driver sees, with our light spots (drawn in)',X0+14,y,.8); txt(o,'What the heat camera sees. Metres: from two heat cameras',X1+6,y,.8)
    txt(o,f'People in the light now: {sum(a>=.5 for _,a,_ in P)}',X0+14,y+62,1.1,(0,225,255),2); txt(o,f'Film {n} of 3,  {i/30:4.1f} s',X1+6,y+62,1.,(215,215,215)); near_=[z for _,_,z in P if z and z<120]; txt(o,f'Nearest: {min(near_):.0f} m' if near_ else 'Nearest: -',X1+440,y+62,1.,(215,215,215))
    txt(o,'3 looks a second. The light needs two looks in a row. Pictures: LYNRED Mobility Dataset V2 (2026), private research use only. Not for sharing.',X0+14,y+120,.66,(150,150,150)); return o
if __name__=='__main__':
    s=int(sys.argv[1]); n=SEQ.index(s)+1; out=sys.argv[2]; TL=timeline(s); ff=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',out+'.part.mp4'],stdin=subprocess.PIPE)
    for i in range(1,1801): ff.stdin.write(frame(s,i,TL.get(i,[]),n).tobytes())
    ff.stdin.close(); assert ff.wait()==0; os.replace(out+'.part.mp4',out); print(s,'people in the light a picture, mean %.1f most %d'%(np.mean([len(TL.get(i,[])) for i in range(1,1801)]),max(len(v) for v in TL.values())))
