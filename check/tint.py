"""Mean colour of the whole picture, of its upper third and of its lower right part (deck), clip against mine: tint.py tag"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, numpy as np

sys.path.append((PROJ + "src"))
import yuv

O = yuv.Reader("ref/orig.mp4")
lin = lambda x: np.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
sr = lambda x: np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055) * 255
print("frame | all o m | top o m | deck o m   (sRGB of the mean light)")
for p in sorted(glob.glob(f"{HEAVY}look/{sys.argv[1]}/*.npy")):
    f = int(os.path.basename(p)[:4])
    a, b = [lin(x[:360, :626, ::-1] / 255.0) for x in (O(f), np.load(p))]
    r = []
    for s in ((slice(0, 360), slice(0, 626)), (slice(0, 60), slice(0, 626)), (slice(290, 360), slice(400, 620))):
        r += [sr(x[s].mean((0, 1))).round().astype(int) for x in (a, b)]
    if f >= int(sys.argv[2]):
        print(f, "|", r[0], r[1], "|", r[2], r[3], "|", r[4], r[5])
