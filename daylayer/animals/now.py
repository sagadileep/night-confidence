# stop: the third round is finished (27 December 2026). The next step needs new material.
# third round goes on, now with more far animals and hot engines, then the second look
import os,sys,subprocess,torch; OUT=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'); assert torch.cuda.is_available()
subprocess.run('pip -q install ultralytics onnx',shell=True); I='/content/in'
if not os.path.exists(I+'/kept2.npz'): subprocess.run('rm -rf /content/in; git clone -q --depth 1 -b ckpt/animals2-in https://github.com/sagadileep/night-confidence /content/in',shell=True,check=True)
print(os.listdir(I),flush=True)
if not os.path.exists(OUT+'/round3a.pt'): os.rename(OUT+'/animal.pt',OUT+'/round3a.pt')
if not os.path.exists(OUT+'/round3.done'):
    ALL=6000; a=OUT+'/animal.pt'; have=torch.load(a,map_location='cpu',weights_only=False)['step'] if os.path.exists(a) else 0; gone=int(open(OUT+'/round3.gone').read()) if os.path.exists(OUT+'/round3.gone') else 0
    if have: gone+=have; os.replace(a,OUT+'/round3b.pt'); open(OUT+'/round3.gone','w').write(str(gone))          # Colab stopped us: go on from the last saved state
    start=OUT+('/round3b.pt' if os.path.exists(OUT+'/round3b.pt') else '/round3a.pt'); print('already taught',gone,'of',ALL,flush=True)
    subprocess.run([sys.executable,'-u',H+'/teach2.py',OUT,OUT+'/data',I,str(max(ALL-gone,500)),start],env=dict(os.environ,LR='6e-4',EV='1000'),check=True); open(OUT+'/round3.done','w').write('ok')
os.execv(sys.executable,[sys.executable,'-u',H+'/second.py',OUT,OUT+'/data',I,OUT+'/animal.pt','32'])
