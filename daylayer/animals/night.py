"""works through the steps that lie in this folder on GitHub (now.py), one after the other, and saves log and results to ckpt/<run>. Used by night_colab.ipynb"""
import sys,os,time,subprocess,hashlib; REPO='/content/night-confidence'; sys.path.insert(0,REPO+'/carla_sim'); import ghrun
RUN=sys.argv[1]; gh=ghrun.Run(RUN,repo_dir=REPO,results_rel='daylayer/animals/results'); last=None; idle=time.time()
def sh(*a): return subprocess.run(a,cwd=REPO,capture_output=True,text=True)
while True:
    sh('git','fetch','-q','origin','main'); sh('git','checkout','-q','origin/main','--','daylayer/animals','daylayer/live'); f=REPO+'/daylayer/animals/now.py'; s=open(f).read() if os.path.exists(f) else ''; h=hashlib.md5(s.encode()).hexdigest()[:8]
    if s.startswith('# stop'): print('finished for now'); gh.save('stop'); break
    if h==last or not s:
        if time.time()-idle>float(os.environ.get('IDLE','2700')): print('nothing to do, stopping'); break
        time.sleep(15); continue
    last=h; print('=== step',h,s.split('\n')[0],flush=True); log=f'{gh.dir}/log.txt'; o=open(log,'w'); o.write(f'step {h}\n'); o.flush(); t=time.time(); p=subprocess.Popen([sys.executable,'-u',f,gh.dir],stdout=o,stderr=subprocess.STDOUT,cwd=REPO); sv=time.time()
    while p.poll() is None:
        time.sleep(5)
        if time.time()-sv>float(os.environ.get('EVERY','90')):
            try: gh.save(h)
            except Exception as e: print(e)
            sv=time.time()
    o.write(f'\n=== done {h} code {p.returncode} after {time.time()-t:.0f} s\n'); o.close(); print(open(log).read()[-1500:],flush=True); idle=time.time()
    try: gh.save(h+' done')
    except Exception as e: print(e)
