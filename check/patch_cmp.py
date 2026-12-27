"""Mean colours of small fields, original beside ours: python patch_cmp.py exrdir simdir 'frame:x0,y0,x1,y1;...' (626 px)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
import comp
from glass import Glass

ex, sim = sys.argv[1:3]
G = None
C = {}
for q in sys.argv[3].split(";"):
    f, b = q.split(":")
    f = int(f)
    x0, y0, x1, y1 = map(int, b.split(","))
    if f not in C:
        im = comp.scene(ex, sim, f)
        G = G or Glass(im.shape[1])
        C[f] = ((G.shoot(f, im) * 255).cpu().numpy(), cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1])
    v, Q = C[f]
    k = v.shape[1] / 626
    a = Q[y0:y1, x0:x1].reshape(-1, 3).mean(0)
    e = v[int(y0 * k) : int(y1 * k), int(x0 * k) : int(x1 * k)].reshape(-1, 3).mean(0)
    lin = lambda s: np.where(s / 255 <= 0.04045, s / 255 / 12.92, ((s / 255 + 0.055) / 1.055) ** 2.4)
    print(f, b, "original", a.round().astype(int), "ours", e.round().astype(int), "ratio lin", (lin(a) / lin(e)).round(2))
