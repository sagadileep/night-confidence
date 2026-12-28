"""The gentle run on the laptop: people that are far and pale, in two versions. Closing the window is fine: the next start goes on."""
import os,sys,time,shutil,json,subprocess; H=os.path.dirname(os.path.abspath(__file__)); B=os.environ.get('NC_HOME',H); RES=os.environ.get('RES',B+'/results'); P=B+'/people'; OLD,A5=B+'/out',B+'/out5'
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
LOG=P+'/log.txt'
def log(t):
    with open(LOG,'a',encoding='utf-8') as o: o.write(t+'\n')
    shutil.copyfile(LOG,RES+'/log.txt')
def run(a,**e):
    p=subprocess.Popen([sys.executable,'-u']+a,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=dict(os.environ,PYTHONIOENCODING='utf-8',YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',**e)); t=0.
    with open(LOG,'a',encoding='utf-8') as o:
        for l in p.stdout:
            o.write(l); o.flush(); SHOW.put(l)
            if time.time()-t>60: t=time.time(); shutil.copyfile(LOG,RES+'/log.txt')
    shutil.copyfile(LOG,RES+'/log.txt')
    if p.wait(): bye(f'STOPPED with an error ({p.returncode}). Write "stopped" to Claude, the reason is saved.',1)
def animals():
    """goes on from the last run, with more real animals and fewer models and pale pictures, to win back the five that were lost"""
    ALL=int(os.environ.get('ANIMALS','7000')); os.makedirs(A5,exist_ok=True); e=dict(SOLID='.35',PALE='.25')
    for n in('clean.json','sort.json'):
        if os.path.exists(f'{OLD}/{n}') and not os.path.exists(f'{A5}/{n}'): shutil.copyfile(f'{OLD}/{n}',f'{A5}/{n}')
    a,b,g=A5+'/animal.pt',A5+'/before.pt',A5+'/gone'; gone=int(open(g).read()) if os.path.exists(g) else 0
    if not os.path.exists(A5+'/round.done'):
        import torch; have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0
        if have: gone+=have; os.replace(a,b); open(g,'w').write(str(gone))
        say(f'animals: {gone} of {ALL} done'); run([H+'/teach2.py',A5,OLD+'/data',B+'/in',str(max(ALL-gone,int(os.environ.get('LEAST','500')))),b if os.path.exists(b) else OLD+'/animal.pt'],CHECK='0',LR='5e-4',EV=os.environ.get('EV','500'),MICRO='8',NW=os.environ.get('NW','1'),EVB='8',**e); open(A5+'/round.done','w').write('ok')
    shutil.copyfile(a,RES+'/animal.pt')
    if not os.path.exists(A5+'/second.done'): run([H+'/second.py',A5,OLD+'/data',B+'/in',a,os.environ.get('MIN2','40')],XCPU='1',BUF=os.environ.get('BUF','22000'),NW=os.environ.get('NW','1'),EVB='8',**e); open(A5+'/second.done','w').write('ok')
    for n in('second.pt','second.onnx','second_check.json'):
        if os.path.exists(f'{A5}/{n}'): shutil.copyfile(f'{A5}/{n}',f'{RES}/{n}')
if __name__=='__main__':
    os.makedirs(P,exist_ok=True); os.makedirs(RES,exist_ok=True)
    try: import torch,cv2,numpy,ultralytics,torchvision
    except Exception as e: log('IMPORT '+repr(e)); bye('\nSTOPPED: a helper did not start: '+repr(e)[:200]+'\nWrite "stopped" to Claude.',1)
    if not torch.cuda.is_available() and not os.environ.get('CPU_OK'): log('NO CARD'); bye('\nSTOPPED: the graphics card was not found. Write "stopped" to Claude.',1)
    free=shutil.disk_usage(P).free/1e9; log(f"start {time.strftime('%H:%M')}, torch {torch.__version__}, ultralytics {ultralytics.__version__}, {free:.0f} GB free, "+(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'processor'))
    LY=os.environ['LYNRED']
    for n in('LYNRED_multimodal_detection_V2.zip','LYNRED_range_estimation_V2.zip'):
        if not os.path.exists(f'{LY}/{n}'): bye(f'STOPPED: {n} is not in the folder lynred. Write "stopped" to Claude.',1)
    if free<15: bye(f'STOPPED: only {free:.0f} GB free on the disk. Write "stopped" to Claude.',1)
    W=[('data',['people.py','data'],'the teaching pictures'),('g_clean',['gentle.py','clean'],'cleaning them'),('g_open',['gentle.py','open'],'people, version for GitHub and the car'),('g_french',['gentle.py','french'],'people, private version with the French pictures'),('g_exam',['gentle.py','exam'],'the exam')]
    for i,(w,a,t) in enumerate(W):
        say(f'\n==== Part {i+1} of {len(W)}: {t} ====')
        if os.path.exists(f'{P}/{w}.part'): say('already done'); continue
        run([H+'/'+a[0]]+a[1:]); open(f'{P}/{w}.part','w').write('ok'); log(f"part {w} done {time.strftime('%H:%M')}")
    open(RES+'/all2.done','w').write('ok'); bye('\nFINISHED. Write "done" to Claude.')
