"""Whole frames of the clip, untouched, side by side: refsheet.py f,f,... out.jpg per_row [scale]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.append((PROJ + "src"))
import yuv

O = yuv.Reader("ref/orig.mp4")
n = int(sys.argv[3])
s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
L = []
for f in [int(q) for q in sys.argv[1].split(",")]:
    o = O(f).copy()
    o = cv2.resize(o, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    cv2.putText(o, str(f), (6, 18), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(o, str(f), (6, 18), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    L.append(o)
L += [L[0] * 0] * (-len(L) % n)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i : i + n]) for i in range(0, len(L), n)]), [1, 92])
