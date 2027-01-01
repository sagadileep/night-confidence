
import sys,os,json,collections,zipfile,numpy as np
Z=zipfile.ZipFile(os.environ['R']+'/lynred/LYNRED_multimodal_detection_V2.zip'); E=[]; M=0
for p in('test','train'):
    J=json.load(Z.open(f'detection_dataset/metadata/ir_{p}.json')); I={i['id']:i for i in J['images']}; D=collections.defaultdict(lambda:collections.defaultdict(list))
    for a in J['annotations']:
        i=I[a['image_id']]; x,y,w,h=a['bbox']
        if a['category_id']==2 and i['time_of_day']!='night' and y>3 and h>=10: D[i['sequence_id']][int(i['file_name'][6:-4])].append((y,h))
    for s,F in D.items():
        past=collections.deque(maxlen=60)
        for k in sorted(F):                                # only what was seen before counts, as in the car
            if len(past)>=10:
                m=np.median(past)
                for y,h in F[k]: E.append((y-m,h,s,k))
            else: M+=len(F[k])
            for y,h in F[k]: past.append(y)
e=np.array(E); print('day people',len(e),'without a line yet',M)
for lo,hi in((10,20),(20,40),(40,80),(80,400)):
    q=e[(e[:,1]>=lo)&(e[:,1]<hi)]; print(lo,hi,len(q),'head minus line .25 .5 1 5 50 95 99 99.5 %',np.round(np.percentile(q[:,0],[.25,.5,1,5,50,95,99,99.5])))
for t in(25,30,35,40,45,50): print('higher than',t,'points and',0,': %.2f%% lost;'%(100*np.mean(e[:,0]<-t)),' t+0.15h: %.2f%%'%(100*np.mean(e[:,0]<-(t+.15*e[:,1]))),' lower than t+.3h: %.2f%%'%(100*np.mean(e[:,0]>t+.3*e[:,1])))
