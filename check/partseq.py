"""Consecutive frames out of finished parts (heavy/parts_1920/####.mkv or another folder), mine and the original in alternating rows: partseq.py f0 f1 step out.jpg per_row width [folder]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

f0, f1, st, out, per, w = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
d = sys.argv[7] if len(sys.argv) > 7 else (HEAVY + "parts_1920")
P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob(d + "/[0-9][0-9][0-9][0-9].mkv"))
O = yuv.Reader((PROJ + "ref/orig.mp4"))
R = {}


def mine(f):
    a, p = max(q for q in P if q[0] <= f)
    r = R.get(p)
    if r is None:
        r = R[p] = yuv.Reader(p)
    return r(f - a)


h = round(w * 360 / 626)
fr = list(range(f0, f1 + 1, st))
rows = []


def small(im, f):
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    cv2.putText(im, str(f), (5, 14), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return im


for i in range(0, len(fr), per):
    q = fr[i : i + per]
    a = [small(O(f).copy(), f) for f in q]
    b = [small(mine(f).copy(), f) for f in q]
    pad = [np.zeros((h, w, 3), np.uint8)] * (per - len(q))
    rows += [np.hstack(a + pad), np.hstack(b + pad), np.zeros((6, w * per, 3), np.uint8)]
cv2.imwrite(out, np.vstack(rows), [1, 90])
