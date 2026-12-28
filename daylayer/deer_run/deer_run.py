"""The deer run on the laptop: real deer filmed from a car. Waits for the gentle run. Second version: less memory. Closing the window is fine: the next start goes on."""
import os,sys,time,shutil,json,subprocess; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); RES=os.environ.get('RES',B+'/results'); OLD,A5,A6=B+'/out',B+'/out5',B+'/out6'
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
LOG=A6+'/log.txt'
def log(t):
    with open(LOG,'a',encoding='utf-8') as o: o.write(t+'\n')
    shutil.copyfile(LOG,RES+'/deer_log.txt')
def run(a,**e):
    p=subprocess.Popen([sys.executable,'-u']+a,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',**e)); t=0.
    with open(LOG,'a',encoding='utf-8') as o:
        for l in p.stdout:
            o.write(l); o.flush(); SHOW.put(l)
            if time.time()-t>60: t=time.time(); shutil.copyfile(LOG,RES+'/deer_log.txt')
    shutil.copyfile(LOG,RES+'/deer_log.txt')
    if p.wait(): bye(f'STOPPED with an error ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
def busy():
    """another of our runs is at work on the graphics card"""
    n=0
    for p in os.listdir('/proc'):
        if p.isdigit():
            try: c=open(f'/proc/{p}/cmdline','rb').read().replace(b'\0',b' ')
            except Exception: continue
            n+=b'nightconf/code5/' in c and (b'gentle' in c or b'big.py' in c)
    return n
if __name__=='__main__':
    os.makedirs(A6,exist_ok=True); os.makedirs(RES,exist_ok=True); W=0
    try:
        import cv2,numpy
        CAR=A6+'/real2.npz'
        if not os.path.exists(CAR): run([H+'/deer_data.py',os.environ['DEER'],CAR])
        while busy():
            if W%10==0: say('version 3,',time.strftime('%H:%M'),'waiting until the run in the other window is finished. Leave both windows open.')
            W+=1; time.sleep(60)
        import torch,ultralytics,torchvision
    except Exception as e: log('IMPORT '+repr(e)); bye('\nSTOPPED: a helper did not start: '+repr(e)[:200]+'\nWrite "stopped" to Claude.',1)
    if not torch.cuda.is_available() and not os.environ.get('CPU_OK'): log('NO CARD'); bye('\nSTOPPED: the graphics card was not found. Write "stopped" to Claude.',1)
    log(f"version 3, start {time.strftime('%H:%M')}, torch {torch.__version__}"); START=next((f for f in(A5+'/animal.pt',RES+'/../../big_run/results/animal.pt') if os.path.exists(f)),None)
    if not START: bye('STOPPED: the animal detector of yesterday was not found. Write "stopped" to Claude.',1)
    for n in('clean.json','sort.json'):
        f=next((f'{d}/{n}' for d in(A5,OLD) if os.path.exists(f'{d}/{n}')),None)
        if f and not os.path.exists(f'{A6}/{n}'): shutil.copyfile(f,f'{A6}/{n}')
    ALL=int(os.environ.get('ANIMALS','8000')); e=dict(CAR=CAR,BF='1',SOLID='.35',PALE='.25',NW=os.environ.get('NW','1'),EVB='8'); a,b,g=A6+'/animal.pt',A6+'/before.pt',A6+'/gone'; gone=int(open(g).read()) if os.path.exists(g) else 0
    say('\n==== Part 1 of 2: the detector learns real animals ====')
    if not os.path.exists(A6+'/round.done'):
        have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0
        if have: gone+=have; os.replace(a,b); open(g,'w').write(str(gone))
        say(f'{gone} of {ALL} done'); run([H+'/teach2.py',A6,OLD+'/data',B+'/in',str(max(ALL-gone,int(os.environ.get('LEAST','300')))),b if os.path.exists(b) else START],CHECK='0',LR='2e-4',EV=os.environ.get('EV','1000'),SNAP=str(gone) if gone else '00',MICRO='8',**e); open(A6+'/round.done','w').write('ok')
    for n in os.listdir(A6):
        if n.startswith('snap_') and not os.path.exists(f'{RES}/{n}'): shutil.copyfile(f'{A6}/{n}',f'{RES}/{n}')
    say('\n==== Part 2 of 2: the second look learns them too ====')
    if not os.path.exists(A6+'/second.done'): run([H+'/second.py',A6,OLD+'/data',B+'/in',a,os.environ.get('MIN2','40')],XCPU='1',BUF=os.environ.get('BUF','22000'),**e); open(A6+'/second.done','w').write('ok')
    for n in('second.pt','second.onnx','second_check.json'):
        if os.path.exists(f'{A6}/{n}'): shutil.copyfile(f'{A6}/{n}',f'{RES}/{n}')
    open(RES+'/deer.done','w').write('ok'); bye('\nFINISHED. Write "deer done" to Claude.')
