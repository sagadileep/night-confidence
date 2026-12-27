"""usage: python export.py animal.pt out.onnx"""
import sys,torch,onnx,numpy as np,onnxruntime as rt; m=torch.load(sys.argv[1],map_location='cpu',weights_only=False)['model'].float().eval(); m=m.fuse() if hasattr(m,'fuse') else m
for l in m.modules():
    if l.__class__.__name__ in('Detect',): l.export=True; l.format='onnx'
x=torch.rand(1,3,640,800); torch.onnx.export(m,x,'/tmp/a32.onnx',input_names=['images'],output_names=['out'],opset_version=17,dynamo=False); from onnxconverter_common import float16; onnx.save(float16.convert_float_to_float16(onnx.load('/tmp/a32.onnx'),keep_io_types=True),sys.argv[2])
with torch.no_grad(): y=m(x); y=(y[0] if isinstance(y,(list,tuple)) else y).numpy()
a=rt.InferenceSession('/tmp/a32.onnx',providers=['CPUExecutionProvider']).run(None,{'images':x.numpy()})[0]; print(a.shape,'same as before saving:',abs(a[:,4]-y[:,4]).max(),abs(a[:,:4]-y[:,:4]).max())
