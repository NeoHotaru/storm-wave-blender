"""Crop of a frame after soft.picture beside the original, enlarged: softcrop.py f x0,y0,x1,y1 scale out.jpg [folder]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, cv2, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft

d = sys.argv[5] if len(sys.argv) > 5 else (HEAVY + "parts_1920")
P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob(d + "/[0-9][0-9][0-9][0-9].mkv"))
O = yuv.Reader("ref/orig.mp4")
rows = []
for f in [int(q) for q in sys.argv[1].split(",")]:
    x0, y0, x1, y1 = map(int, sys.argv[2].split(","))
    s = float(sys.argv[3])
    a, p = max(q for q in P if q[0] <= f)
    m = soft.picture(yuv.Reader(p)(f - a).astype(np.float32)).clip(0, 255).astype(np.uint8)
    o = O(f)[:360, :626]
    e = lambda im: cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    rows.append(np.hstack([e(o), np.zeros((int(round((y1 - y0) * s)), 8, 3), np.uint8), e(m)]))
    b = lambda im: im[y0:y1, x0:x1].reshape(-1, 3)[:, ::-1]
    print(
        f,
        "original median rgb",
        np.median(b(o), 0),
        "mine",
        np.median(b(m), 0),
        "| 90 %",
        np.percentile(b(o), 90, 0),
        np.percentile(b(m), 90, 0),
        "| 10 %",
        np.percentile(b(o), 10, 0),
        np.percentile(b(m), 10, 0),
    )
cv2.imwrite(sys.argv[4], np.vstack(rows), [1, 93])
