"""Consecutive frames of a crop, clip above mine, and the flicker in numbers (second difference in time over the water): steady.py tag f0 f1 step x0,y0,x1,y1 scale per_row out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

O = yuv.Reader("ref/orig.mp4")
t, f0, f1, st = sys.argv[1], *map(int, sys.argv[2:5])
x0, y0, x1, y1 = map(int, sys.argv[5].split(","))
s = float(sys.argv[6])
n = int(sys.argv[7])
g = lambda im: im[y0:y1, x0:x1].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
A = {f: O(f)[:360, :626].copy() for f in range(f0, f1)}
B = {f: np.load(f"{HEAVY}look/{t}/{f:04d}.npy") for f in range(f0, f1)}
for nm, D in (("clip", A), ("mine", B)):
    d = np.stack([np.abs(g(D[f + 1]) - 2 * g(D[f]) + g(D[f - 1])) for f in range(f0 + 1, f1 - 1)])
    print(
        nm,
        "second difference: mean",
        d.mean().round(2),
        "99 %",
        np.percentile(d, 99).round(1),
        "first difference",
        np.mean([np.abs(g(D[f + 1]) - g(D[f])).mean() for f in range(f0, f1 - 1)]).round(2),
    )
fr = list(range(f0, f1, st))
rows = []
for i in range(0, len(fr), n):
    for nm, D in (("clip", A), ("mine", B)):
        L = [cv2.resize(D[f][y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) for f in fr[i : i + n]]
        [cv2.putText(q, f"{f} {nm}", (4, 14), 0, 0.42, (0, 255, 255), 1, cv2.LINE_AA) for q, f in zip(L, fr[i : i + n])]
        L += [L[0] * 0] * (n - len(L))
        rows.append(np.hstack(L))
cv2.imwrite(sys.argv[8], np.vstack(rows), [1, 90])
