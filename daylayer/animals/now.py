# third round goes on where it stopped (Colab ended the session), then the second look
import os,sys,subprocess,torch; OUT=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'); assert torch.cuda.is_available()
subprocess.run('pip -q install ultralytics onnx',shell=True); I='/content/in'
if not os.path.exists(I+'/kept2.npz'): subprocess.run('rm -rf /content/in; git clone -q --depth 1 -b ckpt/animals2-in https://github.com/sagadileep/night-confidence /content/in',shell=True,check=True)
print(os.listdir(I),flush=True)
if not os.path.exists(OUT+'/round3a.pt'): os.rename(OUT+'/animal.pt',OUT+'/round3a.pt')
if not os.path.exists(OUT+'/round3.done'):
    e=dict(os.environ,LR='6e-4',EV='1100'); subprocess.run([sys.executable,'-u',H+'/teach2.py',OUT,OUT+'/data',I,'4400',OUT+'/round3a.pt'],env=e,check=True); open(OUT+'/round3.done','w').write('ok')
os.execv(sys.executable,[sys.executable,'-u',H+'/second.py',OUT,OUT+'/data',I,OUT+'/animal.pt','32'])
