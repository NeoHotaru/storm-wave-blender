"""Where do my waves hide the water behind them? (steps in the depth) crestview.py f out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import seacam, yuv, final

f = int(sys.argv[1])
n = final.runs(f)[-1][0]
C = {k: v.pixels for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts for k, v in q.channels.items()}
print({k: (v.shape, v.dtype) for k, v in C.items()})
Z = C["ViewLayer.Depth.Z"].astype(np.float32)
I = C["ViewLayer.Object Index.X"]
sea = (np.abs(I - 1) < 0.5) & (Z < 3000)
L = np.log(np.maximum(Z, 1))
J = np.zeros_like(L)
J[1:] = L[:-1] - L[1:]
J[~sea] = 0
J[np.roll(~sea, 1, 0)] = 0
for a, b in ((20, 40), (40, 80), (80, 160), (160, 320), (320, 640)):
    q = sea & (Z > a) & (Z < b)
    print(
        a,
        b,
        "share of steps > .02 .05 .10 .2",
        [(J[q] > t).mean().round(4) for t in (0.02, 0.05, 0.1, 0.2)],
        "typical step per row",
        np.median(J[q]).round(5),
    )
im = np.clip(J / 0.2, 0, 1)
im = cv2.dilate(im, np.ones((3, 3)))
im = (im * 255).astype(np.uint8)
o = cv2.resize(yuv.Reader("ref/orig.mp4")(f)[:360, :626], (1252, 720), interpolation=cv2.INTER_CUBIC)
im = cv2.resize(im, (1252, 736), interpolation=cv2.INTER_AREA)[:720]
cv2.imwrite(sys.argv[2], np.vstack([o, cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)]), [1, 90])
