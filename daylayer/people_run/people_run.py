"""The people run on the laptop. Waits until the run in the other window (Iron Rein) is finished, then starts by itself. Closing the window is fine: the next start goes on."""
import os,sys,time,json,hashlib,subprocess,shutil,threading,queue,zipfile,importlib.util; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ['NC_HOME']; RES,HERE,CAR=os.environ['RES'],os.environ['HERE'],os.environ['CAR']; LOG=B+'/people9/log.txt'; SHOW=queue.Queue(); NAP=float(os.environ.get('NAP','60'))
def screen():
    """prints on its own: a click into the black window stops the printing there, but never the teaching"""
    while True:
        t=SHOW.get()
        try: sys.stdout.write(t); sys.stdout.flush()
        except Exception: pass
        SHOW.task_done()
threading.Thread(target=screen,daemon=True).start()
def note():
    try: shutil.copyfile(LOG,RES+'/log.txt')
    except OSError: pass
def say(*a):
    t=' '.join(map(str,a))+'\n'; SHOW.put(t); open(LOG,'a',encoding='utf-8').write(t); note()
def bye(t,code=0):
    say(t); t0=time.time()
    while SHOW.unfinished_tasks and time.time()-t0<20: time.sleep(.1)
    os._exit(code)
def run(*a):
    p=subprocess.Popen([sys.executable,'-u',H+'/teach_people.py',*map(str,a)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',YOLO_OFFLINE='True')); t=0.
    with open(LOG,'a',encoding='utf-8') as o:
        for l in p.stdout:
            o.write(l); o.flush(); SHOW.put(l)
            if time.time()-t>60: t=time.time(); note()
    note()
    if p.wait(): bye(f'\nSTOPPED with an error in {" ".join(map(str,a))} ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
def busy():
    """another of our runs is at work"""
    for p in os.listdir('/proc'):
        if p.isdigit():
            try: c=open(f'/proc/{p}/cmdline','rb').read().replace(b'\0',b' ')
            except OSError: continue
            if c.startswith(b'/root/ironrein/') or c.startswith(b'bash night.sh') or any(x in c for x in(b'nightconf/code6/',b'nightconf/code7/',b'nightconf/code8/')): return True
    return False
def checked():
    """everything the run needs, looked at BEFORE the waiting: a mistake shows now and not in the middle of the night"""
    F=json.load(open(HERE+'/files.json')); bad=[]
    for n,(size,sha) in F.items():
        f=HERE+'/'+n
        if not os.path.exists(f) or os.path.getsize(f)!=size: bad.append(n); continue
        h=hashlib.sha256()
        with open(f,'rb') as o:
            for q in iter(lambda:o.read(1<<22),b''): h.update(q)
        if h.hexdigest()!=sha: bad.append(n)
    for n in('fog_night/small/cam_left_labels_TMP.zip','fog_night/small/radar_targets.zip','fog_night/small/filtered_relevant_can_data.zip','found/old.jsonl','found/rain.jsonl','found/new.jsonl','found/lens.json','test/train_clear_night.txt'):
        if not os.path.exists(f'{CAR}/{n}'): bad.append(n)
    if len(os.listdir(CAR+'/fog_night/fir_axis'))<int(os.environ.get('LEAST','5700')): bad.append('fir_axis')
    for m in('torch','ultralytics','cv2','numpy'):
        if importlib.util.find_spec(m) is None: bad.append('tool '+m)
    free=shutil.disk_usage(B).free/1e9
    if free<float(os.environ.get("SPACE","6")): bad.append(f'space, only {free:.0f} GB free')
    if bad: bye('STOPPED, missing or damaged: '+', '.join(bad)+'\nWrite "stopped" to Claude.',1)
    say('Everything is here and undamaged. Free space',round(free),'GB')
if __name__=='__main__':
    os.makedirs(B+'/people9',exist_ok=True); os.makedirs(RES,exist_ok=True); say('\n'+time.strftime('%d %b %H:%M'),'people run'); checked(); W=0
    while busy():
        if W%15==0: say(time.strftime('%H:%M'),'waiting for Iron Rein. When it is finished, this one starts by itself. Leave both windows open.')
        W+=1; time.sleep(NAP)
        if not busy(): time.sleep(NAP*3)      # really finished, not only between two parts
    if W: say(time.strftime('%H:%M'),'Iron Rein is finished, now it is my turn.')
    if not os.environ.get('CPU_OK'):
        r=subprocess.run([sys.executable,'-c','import torch;assert torch.cuda.is_available();f,t=torch.cuda.mem_get_info();print("card",torch.cuda.get_device_name(0),"free",round(f/1e9,1),"of",round(t/1e9,1),"GB")'],capture_output=True,text=True)
        if r.returncode: bye('STOPPED: the graphics card was not found. '+r.stderr[-200:]+'\nWrite "stopped" to Claude.',1)
        say(r.stdout.strip())
    t0=time.time(); run('unpack'); J=[(a,s) for s in(1,2) for a in('own','mix')]
    for i,(a,s) in enumerate(J): say(f'\n==== Teaching {i+1} of 4: {a}, try {s} ===='); run('train',a,s)
    say('\n==== The exam ====')
    for a,s in J: run('finds',a,s)
    run('count'); open(RES+'/people.done','w').write('ok'); bye(f'\nFINISHED after {(time.time()-t0)/60:.0f} minutes. Write "people done" to Claude.')
