# teach on the graphics card, second round
import os,sys,subprocess,torch; OUT=sys.argv[1]; H=os.path.dirname(os.path.abspath(__file__)); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'); assert torch.cuda.is_available()
subprocess.run('pip -q install ultralytics onnx',shell=True); I='/content/in'
if not os.path.exists(I+'/shapes.npz'): subprocess.run('rm -rf /content/in; git clone -q --depth 1 -b ckpt/animals2-in https://github.com/sagadileep/night-confidence /content/in',shell=True,check=True)
print(os.listdir(I),flush=True)
if not os.path.exists(OUT+'/first.pt'): os.rename(OUT+'/animal.pt',OUT+'/first.pt')
os.environ['LR']='9e-4';  os.execv(sys.executable,[sys.executable,'-u',H+'/teach2.py',OUT,OUT+'/data',I,'9000',OUT+'/first.pt'])
