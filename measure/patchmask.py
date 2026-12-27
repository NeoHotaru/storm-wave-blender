"""Outline of the one large white patch beside the ship while thin spray blows over it (frames 158-238): there the foam map lost it. Only the outline is read from the clip (threshold, one closed area, smoothed); its white is mine (comp.py).
patchmask.py -> ref/patch.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

rd = yuv.Reader("ref/orig.mp4")
F, M = [], []
c = (165.0, 272.0)
for f in range(156, 240):
    v = rd(f)[:360, :626].astype(np.float32)
    L = v @ np.array([0.114, 0.587, 0.299], np.float32)
    L = cv2.GaussianBlur(L, (0, 0), 0.7)
    m = np.zeros((360, 626), np.uint8)
    x0, y0 = int(c[0] - 75), int(c[1] - 34)
    x0, y0 = max(x0, 0), max(y0, 0)
    bg = float(np.percentile(L[y0 : y0 + 68, x0 : x0 + 150], 35))
    pk = float(np.percentile(L[y0 : y0 + 68, x0 : x0 + 150], 97))
    th = bg + 0.58 * (pk - bg)
    m[y0 : y0 + 68, x0 : x0 + 150] = L[y0 : y0 + 68, x0 : x0 + 150] > th
    xr = int(np.interp(f, [212, 222, 239], [400, 196, 172]))
    m[:, xr:] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    k = 1 + int(np.argmax([st[j][4] - 6 * np.hypot(ce[j][0] - c[0], ce[j][1] - c[1]) for j in range(1, n)]))
    a = (lb == k).astype(np.uint8)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    c = tuple(ce[k])
    print(f, "area", int(a.sum()), "middle", np.round(c, 1), "box", st[k][:4], "levels", round(bg), round(pk))
    F.append(f)
    M.append(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.6))
M = np.stack(M)
M = np.stack([np.average(M[max(0, i - 1) : i + 2], 0) for i in range(len(M))])
np.savez_compressed("ref/patch.npz", f=np.array(F), m=(M * 255).astype(np.uint8))
