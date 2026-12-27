"""Light across the horizon, original against mine (pictures of live.py): median over the columns along lines parallel to my horizon. hzprof2.py tag f0 f1 step"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, cv2, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, seacam

O = yuv.Reader("ref/orig.mp4")
t, f0, f1, st = sys.argv[1], *map(int, sys.argv[2:5])
off = list(range(-16, 60, 4))
print("offset px       ", *(f"{q:4d}" for q in off))
for f in range(f0, f1, st):
    fn = f"{HEAVY}look/{t}/{f:04d}.npy"
    if not os.path.exists(fn):
        continue
    m, o = np.load(fn).astype(np.float32), O(f)[:360, :626].astype(np.float32)
    _, A, _, _ = seacam.cam(f)
    u = np.arange(626) + 0.5
    y0 = 179.5 - 506.6 * (((u - 312.5) / 506.6) * A[0, 2] + A[2, 2]) / A[1, 2]
    for nm, x0, x1 in (("left ", 10, 210), ("mid  ", 210, 420), ("right", 420, 616)):
        R_ = []
        for who, im in (("orig", o), ("mine", m)):
            Y = im @ np.array([0.114, 0.587, 0.299], np.float32)
            r = []
            for q in off:
                y = np.round(y0[x0:x1] + q).astype(int)
                ok = (y >= 0) & (y < 358)
                r.append(np.median(Y[y[ok], np.arange(x0, x1)[ok]]) if ok.sum() > 60 else np.nan)
            R_.append(r)
        if np.isfinite(R_[0]).sum() < 6:
            continue
        for who, r in zip(("orig", "mine"), R_):
            print(f"{f:4d} {nm} {who}", *("   ." if np.isnan(v) else f"{v:4.0f}" for v in r))
