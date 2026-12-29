"""The far run on Colab, GitHub only (far_run_colab.ipynb). Same teaching as START_FAR_RUN.bat. Stopped? Run all again, it goes on from the save point ckpt/far1."""
import sys,os,time,json,glob,hashlib,shutil,subprocess; REPO=os.environ.get('REPO','/content/night-confidence'); sys.path.insert(0,REPO+'/carla_sim'); import ghrun
W=os.environ.get('WORK','/content/far'); IN,NZ,CODE=W+'/in',W+'/nz',W+'/code'; gh=ghrun.Run('far1',repo_dir=REPO,results_rel='daylayer/far_run/results'); OUT=gh.dir; LOG=OUT+'/log.txt'; ALL=int(os.environ.get('ANIMALS','6000')); D=REPO+'/daylayer'
def say(*a):
    t=' '.join(map(str,a)); print(t,flush=True)
    with open(LOG,'a') as o: o.write(t+'\n')
def stop(t):
    say('STOPPED:',t)
    try: gh.save('stopped')
    except Exception as e: print(e)
    print('\nWrite "stopped" to Claude, the reason is saved on GitHub.'); os._exit(1)
sha=lambda f: hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()
def get():
    """loads the teaching pictures from the two input branches and checks every file"""
    for d in(IN,NZ,CODE): os.makedirs(d,exist_ok=True)
    L={}
    for b in('far1-in','animals3-in'):
        ref=f'refs/remotes/origin/ckpt/{b}'; gh.git('fetch','--no-tags','--depth','1','origin',f'+refs/heads/ckpt/{b}:{ref}')
        L[b]={l.split('\t')[1]:l.split()[2] for l in gh.git('ls-tree','-r','--full-tree',ref).splitlines()}
    cat=lambda b,n: subprocess.run(['git','-C',REPO,'cat-file','blob',L[b][n]],capture_output=True,check=True).stdout
    M=json.loads(cat('far1-in','files.json'))
    for n,q in M.items():
        to=f"{dict(nz=NZ).get(q['to'],IN)}/{n}"
        if not(os.path.exists(to) and sha(to)==q['sha256']):
            with open(to,'wb') as o:
                for p in q['parts']: o.write(cat(q['from'],p))
            if sha(to)!=q['sha256']: stop(f'the file {n} did not arrive complete. Run all again')
    print('teaching pictures ready:',len(M),'files, all checked',flush=True)
def run(a,watch=False,**e):
    p=subprocess.Popen([sys.executable,'-u']+a,cwd=CODE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=dict(os.environ,YOLO_VERBOSE='False',PYTHONWARNINGS='ignore',**e))
    for l in p.stdout:
        say(l.rstrip())
        if watch and l.startswith('saved '):      # half of a minute or so, the teaching goes on meanwhile
            try: gh.save(l.strip())
            except Exception as x: say('this save point did not work, the next one follows:',str(x)[:200])
    if p.wait(): stop(f'error {p.returncode}')
if __name__=='__main__':
    import torch,ultralytics; cuda=torch.cuda.is_available(); done=OUT+'/teach.done'
    if not cuda and not os.environ.get('CPU_OK'): print('STOPPED: no graphics card. Menu Runtime -> Change runtime type -> T4 GPU, then Run all.'); os._exit(1)
    if os.path.exists(done): print('FINISHED already. Write "far done" to Claude.'); os._exit(0)
    bf=cuda and torch.cuda.is_bf16_supported(including_emulation=False); say('far run on Colab,',time.strftime('%d %b %H:%M'),'|',torch.cuda.get_device_name(0) if cuda else 'cpu','| torch',torch.__version__,'| ultralytics',ultralytics.__version__,'|','calm number format' if bf or not cuda else 'half precision with a safety net'); get()
    for f in('mix','teach2','hard','compose','second','see3','steady'): shutil.copyfile(f'{D}/animals/{f}.py',f'{CODE}/{f}.py')
    shutil.copyfile(D+'/animals/too_alike.json',CODE+'/too_alike.json'); shutil.copyfile(D+'/far_run/drop4.json',CODE+'/drop4.json')
    for n in('clean.json','sort.json'):
        if not os.path.exists(f'{OUT}/{n}'): shutil.copyfile(f'{IN}/{n}',f'{OUT}/{n}')
    e=dict(CAR=IN+'/car.npz',BF='1' if bf or not cuda else '',SAFE='' if bf or not cuda else '1',PAINT='1',FARRUN='1',SOLID='.35',PALE='.25',EVB='16'); a,b,g=OUT+'/animal.pt',OUT+'/before.pt',OUT+'/gone'; START=IN+'/start.pt'; gone=int(open(g).read()) if os.path.exists(g) else 0
    say('==== Part 1 of 2: which roads fool it? (a few minutes) ====')
    if not os.path.exists(OUT+'/hard.done'): run([CODE+'/hard.py',OUT,NZ,IN,'1',START],**e); open(OUT+'/hard.done','w').write('ok'); gh.save('part 1')
    say('==== Part 2 of 2: small animals far away, new roads ====')
    have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0
    if have: gone+=have; os.replace(a,b); open(g,'w').write(str(gone))
    say(f'{gone} of {ALL} steps done')
    if gone<ALL: run([CODE+'/teach2.py',OUT,NZ,IN,str(max(ALL-gone,int(os.environ.get('LEAST','300')))),b if os.path.exists(b) else START],watch=True,CHECK='0',LR='2e-4',EV=os.environ.get('EV','500'),SNAP=str(gone) if gone else '00',MICRO='8',**e)
    open(done,'w').write('ok')
    try: gh.save('done')
    except Exception as x: print(x); print('\nThe teaching is finished, but GitHub did not answer. Leave this open and Run all again.'); os.remove(done); os._exit(1)
    print('\nFINISHED. Everything is on GitHub. Write "far done" to Claude, then Runtime -> Disconnect and delete runtime.'); os._exit(0)
