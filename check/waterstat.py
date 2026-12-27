"""Dark water per distance: original against a render. waterstat.py exrdir frames [L]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
from look import *
import seamask

d = sys.argv[1]
L = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
A = {}
for f in map(int, sys.argv[2].split(",")):
    C, Z, I = load(f"{d}/{f:04d}.exr")
    h, w = Z.shape
    im = lin(cv2.resize(cv2.imread(f"ref/f/{f+1:04d}.png"), (w, h), interpolation=cv2.INTER_LINEAR)[..., ::-1] / 255.0)
    us = lin(comp(f"{d}/{f:04d}.exr", L))
    m = cv2.resize(seamask.mask(f, 6).astype(np.uint8), (w, h)) > 0
    us = cv2.GaussianBlur(us, (0, 0), w / 626 * 0.7)
    yy, xx = np.mgrid[0:h, 0:w]
    r = Z * np.sqrt(1 + ((xx / w * 626 - 312.5) / 506.6) ** 2 + ((yy / h * 360 - 179.5) / 506.6) ** 2)
    for a, b in ((12, 20), (20, 30), (30, 42), (42, 60), (60, 85), (85, 120), (120, 170)):
        q = (I == 1) & ~m & (r > a) & (r <= b)
        if q.sum() > 500:
            A.setdefault((a, b), []).append(
                [np.r_[np.percentile(t[q], 22, 0), np.percentile(t[q], 50, 0), np.percentile(t[q], 92, 0)] for t in (im, us)]
            )
print("distance | original p22, p50, p92 (R G B linear x1000) | ours")
for k, v in A.items():
    v = (np.mean(v, 0) * 1000).round().astype(int)
    print(k, "|", v[0][:3], v[0][3:6], v[0][6:], "|", v[1][:3], v[1][3:6], v[1][6:])
