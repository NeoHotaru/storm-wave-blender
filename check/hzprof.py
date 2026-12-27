"""Light across the horizon, original against mine: median over the columns along lines parallel to my horizon. hzprof.py f,f,... [folder]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, cv2, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft, seacam

d = sys.argv[2] if len(sys.argv) > 2 else (HEAVY + "parts_1920")
P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob(d + "/[0-9][0-9][0-9][0-9].mkv"))
O = yuv.Reader("ref/orig.mp4")
off = list(range(-24, 64, 4))
print("offset px   ", *(f"{q:4d}" for q in off))
for f in [int(q) for q in sys.argv[1].split(",")]:
    a, p = max(q for q in P if q[0] <= f)
    m = soft.picture(yuv.Reader(p)(f - a).astype(np.float32))
    o = O(f)[:360, :626].astype(np.float32)
    _, A, _, _ = seacam.cam(f)
    u = np.arange(626) + 0.5
    y0 = 179.5 - 506.6 * (((u - 312.5) / 506.6) * A[0, 2] + A[2, 2]) / A[1, 2]  # where the view is level
    for nm, x0, x1 in (("left ", 10, 210), ("mid  ", 210, 420), ("right", 420, 616)):
        for who, im in (("orig", o), ("mine", m)):
            Y = im @ np.array([0.114, 0.587, 0.299], np.float32)
            r = []
            for q in off:
                y = np.round(y0[x0:x1] + q).astype(int)
                ok = (y >= 0) & (y < 358)
                r.append(np.median(Y[y[ok], np.arange(x0, x1)[ok]]) if ok.sum() > 30 else np.nan)
            print(f"{f:4d} {nm}{who}", *("   ." if np.isnan(v) else f"{v:4.0f}" for v in r))
