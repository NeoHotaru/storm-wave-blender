"""Upper part of single frames of the clip with a scale of rows, my horizon (old: yellow, new: red): hzread.py f,f,... out.jpg per_row [rows]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, seacam

O = yuv.Reader("ref/orig.mp4")
L = []
n = int(sys.argv[3])
R = int(sys.argv[4]) if len(sys.argv) > 4 else 170
s = 1.5
for f in [int(q) for q in sys.argv[1].split(",")]:
    o = O(f)[:R, :626].astype(np.float32)
    m = o.mean((0, 1))
    o = (o - cv2.GaussianBlur(o, (0, 0), 60)) * 1.9 + 128
    o = cv2.resize(o.clip(0, 255).astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for y in range(0, R, 20):
        cv2.line(o, (0, int(y * s)), (8 if y % 40 else 16, int(y * s)), (255, 255, 255), 1)
        y % 40 == 0 and cv2.putText(o, str(y), (18, int(y * s) + 5), 0, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for fix, c in ((False, (0, 255, 255)), (True, (60, 60, 255))):
        A = seacam.cam(f, fix)[1]
        u = np.array([60.0, 626.0])
        y = 179.5 - 506.6 * (((u - 312.5) / 506.6) * A[0, 2] + A[2, 2]) / A[1, 2]
        cv2.line(o, (int(u[0] * s), int(y[0] * s)), (int(u[1] * s), int(y[1] * s)), c, 1, cv2.LINE_AA)
    cv2.putText(o, str(f), (420, 20), 0, 0.6, (0, 255, 0), 2)
    L.append(o)
L += [L[0] * 0] * (-len(L) % n)
cv2.imwrite(sys.argv[2], np.vstack([np.hstack(L[i : i + n]) for i in range(0, len(L), n)]), [1, 88])
