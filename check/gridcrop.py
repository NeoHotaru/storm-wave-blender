"""Enlarged piece of original frames with a coordinate grid (points of the clip): gridcrop.py f,f,f x0,y0,x1,y1 out.jpg scale per_row [step]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

fr = [int(q) for q in sys.argv[1].split(",")]
x0, y0, x1, y1 = [int(q) for q in sys.argv[2].split(",")]
s = float(sys.argv[4])
n = int(sys.argv[5])
st = int(sys.argv[6]) if len(sys.argv) > 6 else 20
O = yuv.Reader((PROJ + "ref/orig.mp4"))
L = []
for f in fr:
    im = O(f)[:360, :626].copy()
    c = im[max(y0, 0) : y1, x0:x1]
    c = cv2.copyMakeBorder(c, max(-y0, 0), 0, 0, 0, cv2.BORDER_CONSTANT)
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for x in range((x0 + st - 1) // st * st, x1, st):
        X = int((x - x0 + 0.5) * s)
        c[:, X] = c[:, X] * 0.72 + np.array([0, 0, 255]) * 0.28 if x % (5 * st) else c[:, X] * 0.45 + np.array([0, 0, 255]) * 0.55
        cv2.putText(c, str(x), (X + 2, c.shape[0] - 4), 0, 0.36, (0, 0, 200), 1, cv2.LINE_AA)
    for y in range((y0 + st - 1) // st * st, y1, st):
        Y = int((y - y0 + 0.5) * s)
        c[Y] = c[Y] * 0.72 + np.array([0, 0, 255]) * 0.28 if y % (5 * st) else c[Y] * 0.45 + np.array([0, 0, 255]) * 0.55
        cv2.putText(c, str(y), (2, Y - 2), 0, 0.36, (0, 0, 200), 1, cv2.LINE_AA)
    cv2.putText(c, str(f), (30, 24), 0, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
    L.append(np.hstack([c, c[:, :4] * 0]))
L += [L[-1] * 0] * (-len(L) % n)
cv2.imwrite(sys.argv[3], np.vstack([np.hstack(L[i : i + n]) for i in range(0, len(L), n)]), [1, 94])
