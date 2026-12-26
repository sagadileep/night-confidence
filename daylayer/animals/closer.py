"""the close look: cuts a find out of the heat picture the same way in teaching and in the live program"""
import numpy as np, cv2
def cut(im, b):
    """b: x0 y0 x1 y1. -> 2 x 48 x 48: the place, stretched to its own range, and where the find is in it"""
    w, h = max(b[2] - b[0], 2.), max(b[3] - b[1], 2.); s = 1.9 * max(w, h) + 6; k = 48 / s; x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; M = np.float32([[k, 0, 24 - k * x], [0, k, 24 - k * y]]); src = im
    if k < .5: q = max(int(1 / k), 1); src = cv2.blur(im, (q, q))
    c = cv2.warpAffine(src, M, (48, 48), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32); lo, hi = np.percentile(c, [2, 99]); r = max(hi - lo, 10.); m = np.zeros((48, 48), np.float32); a = [int(round(v)) for v in (24 - k * w / 2, 24 - k * h / 2, 24 + k * w / 2, 24 + k * h / 2)]; m[max(a[1], 0):a[3], max(a[0], 0):a[2]] = 1; return np.stack([np.clip((c - lo) / r, -.2, 1.2) - .5, m - .5])
