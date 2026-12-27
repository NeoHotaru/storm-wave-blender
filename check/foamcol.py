"""Colour of closed white water on the sea, clip against mine, over the film: foamcol.py tag step"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, numpy as np, cv2, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv
from seamap import RUN

O = yuv.Reader("ref/orig.mp4")
st = int(sys.argv[2])
for p in sorted(glob.glob(f"{HEAVY}look/{sys.argv[1]}/*.npy"))[::st]:
    f = int(os.path.basename(p)[:4])
    n = next(r for r, a, b in RUN if a <= f <= b)
    C = {
        k: v.pixels[::3, ::3]
        for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, v in q.channels.items()
        if "Index" in k or "Depth" in k
    }
    I, Z = C["ViewLayer.Object Index.X"], C["ViewLayer.Depth.Z"].astype(np.float32)
    sea = (
        cv2.erode(
            cv2.resize(((np.abs(I - 1) < 0.5) & (Z < 170)).astype(np.uint8), (626, 368), interpolation=cv2.INTER_NEAREST)[:360], np.ones((9, 9))
        )
        > 0
    )
    r = []
    for im in (O(f)[:360, :626], np.load(p)):
        L = im @ np.array([0.114, 0.587, 0.299])
        q = im[sea][:, ::-1].astype(float)
        l = L[sea]
        k = l > max(205, np.percentile(l, 99.2))
        h = l > np.percentile(l, 98)
        r.append((q[k].mean(0).round() if k.sum() > 25 else None, int(k.sum()), q[h].mean(0).round()))
    print(f, "white o/m", r[0][0], r[1][0], r[0][1], r[1][1], "| brightest 2 %", r[0][2], r[1][2])
