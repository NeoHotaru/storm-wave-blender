"""sea and ship without any flying water, next to the original: bare.py exrdir simdir out.jpg frames [per row] [scale]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
import comp

comp.white = lambda *a, **k: []
a = sys.argv
T = []
n = int(a[5]) if len(a) > 5 else 2
sc = float(a[6]) if len(a) > 6 else 0.5
for f in map(int, a[4].split(",")):
    v = (comp.srgb(comp.scene(a[1], a[2], f)).clamp(0, 1) * 255).cpu().numpy()[..., ::-1].astype(np.uint8)
    Q = cv2.resize(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png"), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_CUBIC)
    r = cv2.resize(np.hstack([Q, v]), None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    cv2.putText(r, str(f), (8, 24), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(r, str(f), (8, 24), 0, 0.7, (80, 255, 255), 2)
    T.append(r)
while len(T) % n:
    T.append(T[-1] * 0)
cv2.imwrite(a[3], np.vstack([np.hstack(T[i : i + n]) for i in range(0, len(T), n)]), [1, 90])
