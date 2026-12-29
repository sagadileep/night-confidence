"""The far run on the laptop: new roads, small animals far away, road paint. Goes on from the paint run. Closing the window is fine: the next start goes on."""
import os,sys,time,shutil,json,subprocess; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); RES=os.environ.get('RES',B+'/results'); OLD,A6,A7,A8=B+'/out',B+'/out6',B+'/out7',B+'/out8'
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
LOG=A8+'/log.txt'
def log(t):
    with open(LOG,'a',encoding='utf-8') as o: o.write(t+'\n')
    shutil.copyfile(LOG,RES+'/far_log.txt')
def run(a,**e):
    p=subprocess.Popen([sys.executable,'-u']+a,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',**e)); t=0.
    with open(LOG,'a',encoding='utf-8') as o:
        for l in p.stdout:
            o.write(l); o.flush(); SHOW.put(l)
            if time.time()-t>60: t=time.time(); shutil.copyfile(LOG,RES+'/far_log.txt')
    shutil.copyfile(LOG,RES+'/far_log.txt')
    if p.wait(): bye(f'STOPPED with an error ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
def busy():
    """another of our runs is at work on the graphics card"""
    n=0
    for p in os.listdir('/proc'):
        if p.isdigit():
            try: c=open(f'/proc/{p}/cmdline','rb').read().replace(b'\0',b' ')
            except Exception: continue
            n+=b'nightconf/code6/deer_run' in c or b'nightconf/code7/paint_run' in c or c.startswith(b'/root/ironrein/env_llm/bin/')      # the last one: Iron Rein, fills the whole card
    return n
if __name__=='__main__':
    os.makedirs(A8,exist_ok=True); os.makedirs(RES,exist_ok=True); W=0
    try:
        import cv2,numpy
        CAR=next((A6+'/'+n for n in('real2.npz','real.npz') if os.path.exists(A6+'/'+n)),A6+'/real2.npz'); new=os.path.join(os.environ['HERE'],'roads4.npz'); to=B+'/in/roads4.npz'
        if not os.path.exists(to) or os.path.getsize(to)!=os.path.getsize(new): shutil.copyfile(new,to+'.part'); os.replace(to+'.part',to)
        if not os.path.exists(CAR): run([H+'/deer_data.py',os.environ['DEER'],CAR])
        while busy():
            if W%10==0: say(time.strftime('%H:%M'),'waiting until the run in the other window (Iron Rein) is finished, then this one starts by itself. Leave both windows open.')
            W+=1; time.sleep(float(os.environ.get('NAP','60')))
            if not busy(): time.sleep(float(os.environ.get('NAP','60'))*2)      # really finished, not only between two parts
        import torch,ultralytics,torchvision
    except Exception as e: log('IMPORT '+repr(e)); bye('\nSTOPPED: a helper did not start: '+repr(e)[:200]+'\nWrite "stopped" to Claude.',1)
    if not torch.cuda.is_available() and not os.environ.get('CPU_OK'): log('NO CARD'); bye('\nSTOPPED: the graphics card was not found. Write "stopped" to Claude.',1)
    log(f"far run, start {time.strftime('%H:%M')}, torch {torch.__version__}"); START=A7+'/animal.pt'
    if not os.path.exists(START) or not os.path.exists(A7+'/round.done'): bye('STOPPED: the detector of the paint run was not found. Write "stopped" to Claude.',1)
    for n in('clean.json','sort.json'):
        if not os.path.exists(f'{A8}/{n}'): shutil.copyfile(f'{A7}/{n}',f'{A8}/{n}')
    ALL=int(os.environ.get('ANIMALS','6000')); e=dict(CAR=CAR,BF='1',PAINT='1',FARRUN='1',SOLID='.35',PALE='.25',NW=os.environ.get('NW','1'),EVB='8'); a,b,g=A8+'/animal.pt',A8+'/before.pt',A8+'/gone'; gone=int(open(g).read()) if os.path.exists(g) else 0
    say('\n==== Part 1 of 2: which roads fool it? (about 5 minutes) ====')
    if not os.path.exists(A8+'/hard.done'): run([H+'/hard.py',A8,OLD+'/data',B+'/in','1',START],**e); open(A8+'/hard.done','w').write('ok')
    say('\n==== Part 2 of 2: small animals far away, new roads ====')
    if not os.path.exists(A8+'/round.done'):
        have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0
        if have: gone+=have; os.replace(a,b); open(g,'w').write(str(gone))
        say(f'{gone} of {ALL} done'); run([H+'/teach2.py',A8,OLD+'/data',B+'/in',str(max(ALL-gone,int(os.environ.get('LEAST','300')))),b if os.path.exists(b) else START],CHECK='0',LR='2e-4',EV=os.environ.get('EV','500'),SNAP=str(gone) if gone else '00',MICRO='8',**e); open(A8+'/round.done','w').write('ok')
    for n in os.listdir(A8):
        if n.startswith('snap_'): shutil.copyfile(f'{A8}/{n}',f'{RES}/far_{n}')
    open(RES+'/far.done','w').write('ok'); bye('\nFINISHED. Write "far done" to Claude.')
