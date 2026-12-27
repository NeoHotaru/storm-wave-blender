"""Enlarged piece of frames, original above, mine (soft.picture) below: zoomcmp.py f,f,f x0,y0,x1,y1 out.jpg scale [folder] + mean colours of the piece in a 3 x 3 raster"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, cv2, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft

fr = [int(q) for q in sys.argv[1].split(",")]
x0, y0, x1, y1 = [int(q) for q in sys.argv[2].split(",")]
s = float(sys.argv[4])
d = sys.argv[5] if len(sys.argv) > 5 else (HEAVY + "parts_1920")
P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob(d + "/[0-9][0-9][0-9][0-9].mkv"))
O = yuv.Reader((PROJ + "ref/orig.mp4"))
R = {}
A = []
B = []
for f in fr:
    a, p = max(q for q in P if q[0] <= f)
    r = R.setdefault(p, yuv.Reader(p))
    m = soft.picture(r(f - a).astype(np.float32)).clip(0, 255).astype(np.uint8)
    o = O(f)[:360, :626].copy()
    for im, L in ((o, A), (m, B)):
        c = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, str(f), (6, 18), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        L.append(np.hstack([c, c[:, :4] * 0]))
cv2.imwrite(sys.argv[3], np.vstack([np.hstack(A), np.hstack(B)]), [1, 93])
