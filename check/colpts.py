"""Mean colours (R G B) at points of the clip, original and mine: colpts.py f x,y x,y ... (box of 9 x 9)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft

O = yuv.Reader((PROJ + "ref/orig.mp4"))
P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob((HEAVY + "parts_1920/[0-9][0-9][0-9][0-9].mkv")))
for q in sys.argv[1:]:
    f, *pts = q.split(":")
    f = int(f)
    a, p = max(z for z in P if z[0] <= f)
    m = soft.picture(yuv.Reader(p)(f - a).astype(np.float32))[..., ::-1]
    o = O(f)[:360, :626, ::-1].astype(np.float32)
    for t in pts:
        x, y = map(int, t.split(","))
        b = slice(max(y - 4, 0), y + 5), slice(x - 4, x + 5)
        print(f, (x, y), "orig", o[b].mean((0, 1)).round().astype(int), "mine", m[b].mean((0, 1)).round().astype(int))
