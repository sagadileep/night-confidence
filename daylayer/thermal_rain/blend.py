"""one detector from two: the average of the old detector and the one trained further on rain"""
import torch, copy, sys
from ultralytics import YOLO
a, b = YOLO('start.pt'), YOLO('results/rain2/C.pt'); A, B = a.model.float().state_dict(), b.model.float().state_dict()
assert A.keys() == B.keys() and all(A[k].shape == B[k].shape for k in A)
b.model.load_state_dict({k: (.5 * A[k] + .5 * B[k]) if A[k].is_floating_point() else B[k] for k in A}); b.model.half(); b.ckpt = dict(b.ckpt or {}, model=copy.deepcopy(b.model), ema=None, optimizer=None); torch.save(b.ckpt, 'results/rain2/M.pt'); print('ok', len(A))
