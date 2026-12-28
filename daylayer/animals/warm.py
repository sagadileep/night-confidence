"""an animal is warm: a find has to be warmer than its surroundings. Paint and patches on the road often are not. Set on kept-back roads and on the teaching evening of the deer (RULES6.md)"""
import numpy as np
NEED, SD = 12., 18.      # grey steps; how much a normal dry night picture spreads. A pale picture (rain, fog) asks for less
def warm(im, b):
    """the warm half of the find against a ring around it"""
    x0, y0, x1, y1 = [int(round(v)) for v in b]; w, h = max(x1 - x0, 2), max(y1 - y0, 2); H, W = im.shape; q = im[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]; X0, Y0, X1, Y1 = max(x0 - w, 0), max(y0 - h // 2, 0), min(x1 + w, W), min(y1 + h // 2, H)
    r = im[Y0:Y1, X0:X1].astype(float); m = np.ones(r.shape, bool); m[max(y0 - 1 - Y0, 0):y1 + 2 - Y0, max(x0 - 1 - X0, 0):x1 + 2 - X0] = False; return float(np.percentile(q, 75) - np.median(r[m])) if q.size and m.any() else 0.
def need(im): return NEED * min(1., float(im[im.shape[0] // 4:].std()) / SD)
