"""Skyline of the sea in every frame: for each column the row where the sky ends (strongest dark step going down from the sky), and the far horizon as a robust line. -> ref/sky.npz
python horizon.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import cv2, numpy as np, sys

sys.path.insert(0, (PROJ + "src"))
from track import im, R, N


def skyline(f):
    a = cv2.GaussianBlur(im(f), (0, 0), 1.2).astype(np.float32)
    L = a @ np.array([0.114, 0.587, 0.299], np.float32)
    S = a[:200].copy()
    # the sky: smooth, bright, no colour. Reference = median of the rows at the top of each column block
    top = np.median(L[4:26], 0)
    top = cv2.GaussianBlur(top[None], (0, 0), 25)[0]
    d = top[None] - L
    g = cv2.GaussianBlur(d, (0, 0), 1.0)
    y = np.full(626, np.nan)
    thr = 14.0
    for x in range(626):
        q = np.where(g[6:300, x] > thr)[0]
        if len(q):
            y[x] = q[0] + 6
    return y, top, L


if __name__ == "__main__":
    Y = np.stack([skyline(f)[0] for f in range(N)])
    np.save(R + "ref/skyline_raw.npy", Y.astype(np.float32))
    print(np.isfinite(Y).mean(1)[::100].round(2))
