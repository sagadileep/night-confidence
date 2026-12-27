"""the lesson on the laptop: fetches the teaching material from our GitHub, teaches, saves in out/. Closing the window is fine: the next start goes on"""
import os,sys,time,shutil,json,hashlib,subprocess,urllib.request as U; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); RES=os.environ.get('RES',B+'/results'); OUT,INP=B+'/out',B+'/in'; ALL=int(os.environ.get('ALL','9000')); MIN=os.environ.get('MIN2','40')
import threading,queue; SHOW=queue.Queue()
def screen():
    """prints on its own: a click into the black window stops the printing there, but never the teaching"""
    while True:
        t=SHOW.get()
        try: sys.stdout.write(t); sys.stdout.flush()
        except Exception: pass
        SHOW.task_done()
threading.Thread(target=screen,daemon=True).start()
def say(*a): SHOW.put(' '.join(map(str,a))+'\n')
def bye(t=None,code=0):
    if t: say(t)
    t0=time.time()
    while SHOW.unfinished_tasks and time.time()-t0<20: time.sleep(.1)
    os._exit(code)
def fetch(L):
    n=sum(q[3] for q in L); done=0
    for br,p,to,size,sha in L:
        f=f'{B}/{to}'; os.makedirs(os.path.dirname(f),exist_ok=True)
        if not (os.path.exists(f) and os.path.getsize(f)==size):
            for k in range(6):
                try:
                    h=hashlib.sha1(b'blob %d\0'%size)
                    with U.urlopen(f'https://raw.githubusercontent.com/sagadileep/night-confidence/{br}/{p}',timeout=60) as r,open(f+'.part','wb') as o:
                        while b:=r.read(1<<20): o.write(b); h.update(b)
                    assert h.hexdigest()==sha,'broken download'; os.replace(f+'.part',f); break
                except Exception as e: say('  again:',repr(e)[:100]); time.sleep(5*(k+1))
            else: bye('STOPPED: could not load '+to,1)
        done+=size; say(f'  {done/1e6:.0f} of {n/1e6:.0f} MB')
def keep():
    """copies what Claude needs into the folder results next to the program"""
    for n in('log.txt','animal.pt','second.pt','second.onnx','second_check.json','round3.done','all.done'):
        if os.path.exists(OUT+'/'+n): shutil.copyfile(OUT+'/'+n,RES+'/'+n)
def run(a,**e):
    p=subprocess.Popen([sys.executable,'-u']+a,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',**e))
    with open(OUT+'/log.txt','a',encoding='utf-8') as o:
        for l in p.stdout:
            o.write(l); o.flush(); SHOW.put(l)
            if l.startswith(('saved','  1.00')): keep()
            elif ' loss ' in l or 'steps, loss' in l: shutil.copyfile(OUT+'/log.txt',RES+'/log.txt')      # a sign of life every few minutes
    keep()
    if p.wait(): bye(f'STOPPED with an error ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
if __name__=='__main__':
    os.environ.setdefault('EVB','8')
    os.makedirs(OUT,exist_ok=True); os.makedirs(RES,exist_ok=True)
    def log(t): open(OUT+'/log.txt','a',encoding='utf-8').write(t+'\n'); keep()
    try: import torch,cv2,numpy; from ultralytics.nn.tasks import DetectionModel; import torchvision
    except Exception as e: log('IMPORT '+repr(e)); say('\nSTOPPED: a helper did not start:\n ',repr(e)[:300],'\nJust write "stopped" to Claude.'); bye(code=1)
    if not torch.cuda.is_available() and not os.environ.get('CPU_OK'): log(f'NO CARD {torch.__version__}'); say('\nSTOPPED: the graphics card was not found. Write "stopped" to Claude.'); bye(code=1)
    if torch.cuda.is_available(): t=f'{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB, torch {torch.__version__}'; say('Graphics card:',t); log(t)
    say('Step 1 of 3: teaching pictures'); fetch(json.load(open(H+'/files.json')))
    a=OUT+'/animal.pt'; g=OUT+'/round3.gone'; b=OUT+'/round3b.pt'; gone=int(open(g).read()) if os.path.exists(g) else 0
    if not os.path.exists(OUT+'/round3.done'):
        have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0
        if have: gone+=have; os.replace(a,b); open(g,'w').write(str(gone))
        say(f'Step 2 of 3: teaching, {gone} of {ALL} done'); run([H+'/teach2.py',OUT,OUT+'/data',INP,str(max(ALL-gone,int(os.environ.get('LEAST','500')))),b if os.path.exists(b) else OUT+'/round3a.pt'],CHECK='0',LR='6e-4',EV=os.environ.get('EV','500'),MICRO=os.environ.get('MICRO','8'),NW=os.environ.get('NW','1')); open(OUT+'/round3.done','w').write('ok')
    say('Step 3 of 3: the second look'); run([H+'/second.py',OUT,OUT+'/data',INP,a,MIN],XCPU='1',BUF=os.environ.get('BUF','22000'),NW=os.environ.get('NW','1')); open(OUT+'/all.done','w').write('ok'); keep(); bye('\nFINISHED. Write "done" to Claude.')
