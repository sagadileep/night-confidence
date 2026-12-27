# third round: 133 more drives as roads, every earlier mistake again
import os,sys,subprocess,torch; OUT=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'); assert torch.cuda.is_available()
subprocess.run('pip -q install ultralytics onnx',shell=True); I='/content/in'
if not os.path.exists(I+'/kept2.npz'): subprocess.run('rm -rf /content/in; git clone -q --depth 1 -b ckpt/animals2-in https://github.com/sagadileep/night-confidence /content/in',shell=True,check=True)
print(os.listdir(I),flush=True)
if not os.path.exists(OUT+'/round2.pt'): os.rename(OUT+'/animal.pt',OUT+'/round2.pt'); [os.path.exists(OUT+'/'+f) and os.remove(OUT+'/'+f) for f in('clean.json','sort.json')]
os.environ.update(LR='7e-4',EV='1500'); os.execv(sys.executable,[sys.executable,'-u',H+'/teach2.py',OUT,OUT+'/data',I,'7500',OUT+'/round2.pt'])
