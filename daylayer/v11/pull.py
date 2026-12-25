import sys,os,json,numpy as np,cv2,time,concurrent.futures as cf
from ht import F
from mcap.reader import SeekingReader
from mcap.stream_reader import StreamReader
from mcap.records import Chunk,Message,Schema,Channel
from mcap.stream_reader import breakup_chunk
from mcap_ros2.decoder import DecoderFactory
import io
n=sys.argv[1];f=F(n+'.mcap');s=SeekingReader(f).get_summary();T={i:c.topic for i,c in s.channels.items()};SC={i:s.schemas[c.schema_id] for i,c in s.channels.items()};D={};df=DecoderFactory()
for i in T:D[i]=df.decoder_for('cdr',SC[i])
for k in('cam','ir','pcl'):os.makedirs(f'{n}/{k}',exist_ok=True)
L=sorted(s.chunk_indexes,key=lambda c:c.chunk_start_offset);G=[];a=0
while a<len(L):   # neighbours in one request, about 24 MB
    b=a
    while b+1<len(L) and L[b+1].chunk_start_offset+L[b+1].chunk_length-L[a].chunk_start_offset<24e6:b+=1
    G.append(L[a:b+1]);a=b+1
O=dict(cam=[],ir=[],pcl=[],gps=[],imu=[],l3=[],l2=[],lt=[],radar=[]);RD=[];seen=set();t0=time.time()
def grab(g):o=g[0].chunk_start_offset;return g,o,f.get(o,g[-1].chunk_start_offset+g[-1].chunk_length)
def xy(d):return {x.name:x.offset for x in d.fields}
def do(m):
    t=m.log_time;k=T[m.channel_id];d=D[m.channel_id](m.data)
    if (k,t) in seen:return
    seen.add((k,t))
    if 'Image' in k and not len(d.data):return
    if k in('/Cam_Image','/Camera'):cv2.imwrite(f'{n}/cam/{t}.jpg',np.frombuffer(d.data,np.uint8).reshape(d.height,d.width,3),[1,93]);O['cam'].append(t)
    elif k=='/IR_Image':
        a=np.frombuffer(d.data,np.uint8).reshape(d.height,d.width,-1)[...,0];cv2.imwrite(f'{n}/ir/{t}.jpg',a,[1,96]);O['ir'].append(t)
    elif k in('/PCL','/Lidar'):
        o=xy(d);a=np.frombuffer(d.data,np.uint8).reshape(-1,d.point_step);g=lambda c:a[:,o[c]:o[c]+4].copy().view(np.float32)[:,0];p=np.c_[g('x'),g('y'),g('z')];q=np.isfinite(p).all(1)&(np.hypot(p[:,0],p[:,1])>1.5);np.savez(f'{n}/pcl/{t}.npz',p=np.rint(p[q]*100).clip(-32000,32000).astype(np.int16),i=g('intensity')[q].clip(0,255).astype(np.uint8));O['pcl'].append(t)
    elif k=='/Radar':
        o=xy(d);a=np.frombuffer(d.data,np.uint8).reshape(-1,d.point_step);g=lambda c:a[:,o[c]:o[c]+4].copy().view(np.float32)[:,0];w=a[:,o['power']:o['power']+4].copy().view(np.uint32)[:,0].astype(np.float32);RD.append(np.c_[g('x'),g('y'),g('z'),g('doppler'),w].astype(np.float32));O['radar'].append(t)
    elif k=='/Gps':O['gps'].append((t,d.latitude,d.longitude,d.altitude))
    elif k=='/Imu':O['imu'].append((t,d.angular_velocity.z,d.linear_acceleration.x,d.orientation.z,d.orientation.w))
    elif k=='/Labels_3D':O['l3'].append((t,[(str(x.id),x.results[0].hypothesis.class_id,x.bbox.center.position.x,x.bbox.center.position.y,x.bbox.center.position.z,x.bbox.center.orientation.z,x.bbox.center.orientation.w,x.bbox.size.x,x.bbox.size.y,x.bbox.size.z) for x in d.detections]))
    else:O['l2' if 'front' in k else 'lt'].append((t,[(str(x.id),x.results[0].hypothesis.class_id,x.bbox.center.position.x if hasattr(x.bbox.center,'position') else x.bbox.center.x,x.bbox.center.position.y if hasattr(x.bbox.center,'position') else x.bbox.center.y,x.bbox.size_x,x.bbox.size_y) for x in d.detections]))
with cf.ThreadPoolExecutor(3) as x:
    for w in range(0,len(G),6):
        for g,o,b in x.map(grab,G[w:w+6]):
            for c in g:
                st=StreamReader(io.BytesIO(b[c.chunk_start_offset-o:c.chunk_start_offset-o+c.chunk_length]),skip_magic=True,emit_chunks=True)
                for r in st.records:
                    if isinstance(r,Chunk):
                        for q in breakup_chunk(r):
                            if isinstance(q,Message):do(q)
                    break
        if w%60==0:print(n,w,len(G),round(time.time()-t0),flush=True)
json.dump(O,open(f'{n}/o.json','w'));np.savez(f'{n}/radar.npz',n=np.array([len(r) for r in RD]),p=np.vstack(RD),t=np.array(O['radar']));print(n,{k:len(v) for k,v in O.items()},round(time.time()-t0),flush=True)
