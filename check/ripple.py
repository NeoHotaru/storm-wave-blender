"""How rough is the water, original against mine: spread of the fine detail (below 2 px and 2-6 px) in calm water by distance. ripple.py f,f,... tag   (pictures of live.py with DOWN=1)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.argv, A_ = [sys.argv[0]], sys.argv[1:]
import os, glob, cv2, numpy as np, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft, seacam, final
from seamap_try import P, O, calm, g

d = A_[1] if len(A_) > 1 else None
for f in [int(q) for q in A_[0].split(",")]:
    n = final.runs(f)[-1][0]
    C = {
        k: v.pixels
        for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, v in q.channels.items()
        if "Index" in k or "Depth" in k
    }
    sea = cv2.resize((np.abs(C["ViewLayer.Object Index.X"] - 1) < 0.5).astype(np.float32), (626, 368), interpolation=cv2.INTER_AREA)[:360]
    Z = cv2.resize(C["ViewLayer.Depth.Z"].astype(np.float32), (626, 368), interpolation=cv2.INTER_NEAREST)[:360]
    sea = cv2.erode(sea, np.ones((9, 9)))
    m = np.load(f"{HEAVY}look/{d}/{f:04d}.npy").astype(np.float32)
    o = O(f)[:360, :626].astype(np.float32)
    for lo, hi in ((15, 40), (40, 80), (80, 160), (160, 400)):
        r = []
        for im in (o, m):
            Y = im @ np.array([0.114, 0.587, 0.299], np.float32)
            k = (sea > 0.98) & (Z > lo) & (Z < hi)
            c = calm(Y, sea) > 0.5
            h1, h2 = Y - g(Y, 1.0), g(Y, 1.0) - g(Y, 3.0)
            h3 = g(Y, 3.0) - g(Y, 12.0)
            r.append([h1[k & c].std(), h2[k & c].std(), h3[k & c].std(), np.percentile(h1[k] + h2[k], 98), np.percentile(h1[k] + h2[k], 99.7)])
        print(
            f"{f:5d} {lo:3d}-{hi:3d} m  fine o/m {r[0][0]:4.1f} {r[1][0]:4.1f} | middle {r[0][1]:4.1f} {r[1][1]:4.1f} | broad {r[0][2]:4.1f} {r[1][2]:4.1f} | bright 98 % {r[0][3]:4.0f} {r[1][3]:4.0f}  99.7 % {r[0][4]:4.0f} {r[1][4]:4.0f}"
        )
