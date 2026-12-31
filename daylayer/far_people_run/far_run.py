"""The far-people run on the laptop. Waits while another of our runs is at work, then starts by itself. Closing the window is fine: the next start goes on."""
import os,sys,time,json,hashlib,subprocess,shutil,threading,queue,zipfile,importlib.util; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ['NC_HOME']; RES,HERE,CAR=os.environ['RES'],os.environ['HERE'],os.environ['CAR']; LOG=B+'/people11/log.txt'; SHOW=queue.Queue(); NAP=float(os.environ.get('NAP','60'))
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
QUIET=dict(train=1500,look=1800,rides=1800); TRIES=8      # a part that says nothing for so many seconds is frozen
def state(why):
    """what the computer was doing, written down for the search afterwards"""
    say('  what I see:',why)
    for c in(['free','-m'],['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=memory.used,utilization.gpu,temperature.gpu,clocks_throttle_reasons.active','--format=csv'],['ps','-eo','pid,stat,etimes,rss,wchan:24,args','--sort=-rss'],['dmesg']):
        try: o=subprocess.run(c,capture_output=True,text=True,timeout=20).stdout.strip().split('\n'); say('  '+'\n  '.join(q[:150] for q in(o[-12:] if c[0]=='dmesg' else o[:9])))
        except Exception as e: say('  ',c[0],'gave no answer:',type(e).__name__)
def run(*a):
    """one part. If it freezes it is closed and started again; it goes on where the last finished round or look was saved"""
    limit=float(os.environ.get('QUIET',QUIET.get(a[0],3600)))
    for n in range(TRIES):
        p=subprocess.Popen([sys.executable,'-u',H+'/teach_far.py',*map(str,a)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',YOLO_OFFLINE='True')); I=queue.Queue()
        def listen(p=p,I=I):
            for l in p.stdout: I.put(l)
            I.put(None)
        threading.Thread(target=listen,daemon=True).start(); t=0.; frozen=False
        with open(LOG,'a',encoding='utf-8') as o:
            while True:
                try: l=I.get(timeout=limit)
                except queue.Empty: frozen=True; break
                if l is None: break
                o.write(l); o.flush(); SHOW.put(l)
                if time.time()-t>60: t=time.time(); note()
        note()
        if not frozen:
            if p.wait(): bye(f'\nSTOPPED with an error in {" ".join(map(str,a))} ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
            return
        say(f'\n{time.strftime("%H:%M")} no sign of life for {limit/60:.0f} minutes: frozen. I start this part again by myself ({n+1}).'); state(' '.join(map(str,a)))
        subprocess.run(['pkill','-9','-f',H+'/teach_far.py']); p.kill()
        try: p.wait(timeout=90)
        except subprocess.TimeoutExpired: bye('STOPPED: the frozen part cannot be closed, the graphics card hangs. Restart the laptop, then start this again. Nothing that was saved is lost.',1)
        time.sleep(NAP if NAP<15 else 15)
    bye(f'STOPPED: frozen {TRIES} times. Write "stopped" to Claude.',1)
def busy():
    """another of our runs is at work"""
    for p in os.listdir('/proc'):
        if p.isdigit():
            try: c=open(f'/proc/{p}/cmdline','rb').read().replace(b'\0',b' ')
            except OSError: continue
            if c.startswith(b'/root/ironrein/') or c.startswith(b'bash night.sh') or any(x in c for x in(b'nightconf/code6/',b'nightconf/code7/',b'nightconf/code8/',b'nightconf/code9/',b'nightconf/code10/')): return True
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
    for m in('torch','ultralytics','cv2','numpy'):
        if importlib.util.find_spec(m) is None: bad.append('tool '+m)
    free=shutil.disk_usage(B).free/1e9
    if free<float(os.environ.get("SPACE","6")): bad.append(f'space, only {free:.0f} GB free')
    if bad: bye('STOPPED, missing or damaged: '+', '.join(bad)+'\nWrite "stopped" to Claude.',1)
    say('Everything is here and undamaged. Free space',round(free),'GB')
if __name__=='__main__':
    os.makedirs(B+'/people11',exist_ok=True); os.makedirs(RES,exist_ok=True); say('\n'+time.strftime('%d %b %H:%M'),'far-people run'); checked(); W=0
    while busy():
        if W%15==0: say(time.strftime('%H:%M'),'waiting for Iron Rein. When it is finished, this one starts by itself. Leave both windows open.')
        W+=1; time.sleep(NAP)
        if not busy(): time.sleep(NAP*3)      # really finished, not only between two parts
    if W: say(time.strftime('%H:%M'),'Iron Rein is finished, now it is my turn.')
    if not os.environ.get('CPU_OK'):
        r=subprocess.run([sys.executable,'-c','import torch;assert torch.cuda.is_available();f,t=torch.cuda.mem_get_info();print("card",torch.cuda.get_device_name(0),"free",round(f/1e9,1),"of",round(t/1e9,1),"GB")'],capture_output=True,text=True)
        if r.returncode: bye('STOPPED: the graphics card was not found. '+r.stderr[-200:]+'\nWrite "stopped" to Claude.',1)
        say(r.stdout.strip())
    t0=time.time(); run('unpack')
    say('\n==== First a short test: a larger input ====')
    for n in('old','all2','med1'): run('look',n,1280)
    run('count')
    for i,n in enumerate(('far1','fars')): say(f'\n==== Teaching {i+1} of 2: {n} ===='); run('train',n); run('look',n); run('look',n,1280); run('rides',n); say('\n==== The exam so far, each alone ===='); run('count')
    open(RES+'/far.done','w').write('ok'); bye(f'\nFINISHED after {(time.time()-t0)/60:.0f} minutes. Write "check" to Claude.')
