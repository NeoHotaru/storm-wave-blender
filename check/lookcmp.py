"""Original | state A | state B ... one row per frame: lookcmp.py f,f tagA,tagB out.jpg [scale] [x0,y0,x1,y1]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

O = yuv.Reader((PROJ + "ref/orig.mp4"))
s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
c = [int(q) for q in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 0, 626, 360]
rows = []
for f in [int(q) for q in sys.argv[1].split(",")]:
    L = [O(f)[:360, :626].copy()] + [np.load(f"{HEAVY}look/{t}/{f:04d}.npy") for t in sys.argv[2].split(",")]
    L = [cv2.resize(x[c[1] : c[3], c[0] : c[2]], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA) for x in L]
    [cv2.putText(x, f"{f} {t}", (6, 18), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA) for x, t in zip(L, ["orig"] + sys.argv[2].split(","))]
    rows.append(np.hstack(L))
cv2.imwrite(sys.argv[3], np.vstack(rows), [1, 92])
