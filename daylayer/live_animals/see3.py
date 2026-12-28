"""three ways to look at one heat picture: as it is, stretched over the whole range, and only what stands out from its surroundings. The same in teaching and live"""
import numpy as np, cv2
def three(im):
    """im: grey uint8. -> h x w x 3 uint8, last one is the plain picture"""
    lo, hi = np.percentile(im[::4, ::4], [1, 99.8]); a = cv2.convertScaleAbs(cv2.subtract(im, int(lo)), alpha=255. / max(hi - lo, 12)); f = im.astype(np.float32); m = cv2.blur(f, (41, 41)); d = f - m; s = cv2.sqrt(cv2.blur(d * d, (41, 41))); s = cv2.max(s, 2.) ; c = np.clip(110 + 32 * d / s, 0, 255).astype(np.uint8); return cv2.merge([c, a, im])
