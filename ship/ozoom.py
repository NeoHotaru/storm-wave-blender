"""Model outlines over the enlarged original: python ozoom.py u0 v0 u1 v1 scale out.jpg   (needs out/k0_edges.npy from check_key0.py)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, cv2, numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import compare as C

w = tuple(map(float, sys.argv[1:5]))
s = float(sys.argv[5])
e = np.load((PROJ + "ship/out/k0_edges.npy"))
A = C.ref(*w, s, "ship_sr.png")
E = C.crop(cv2.merge([e.astype(np.float32)] * 3), (225, 170, 715, 430), w, s)[..., 0]
al = np.clip(E * 1.2, 0, 0.8)[..., None]
O = (A * (1 - al) + np.array([40, 60, 255]) * al).astype(np.uint8)
st = 5 if s > 7 else 10
for q in (O, A):
    for u in np.arange(np.ceil(w[0] / st) * st, w[2], st):
        x = int((u - w[0] + 0.5) * s)
        cv2.line(q, (x, 0), (x, 6), (0, 255, 255), 1)
        cv2.putText(q, str(int(u)), (x + 1, 16), 0, 0.35, (0, 255, 255), 1)
    for v in np.arange(np.ceil(w[1] / st) * st, w[3], st):
        y = int((v - w[1] + 0.5) * s)
        cv2.line(q, (0, y), (6, y), (0, 255, 255), 1)
        cv2.putText(q, str(int(v)), (8, y + 4), 0, 0.35, (0, 255, 255), 1)
cv2.imwrite(sys.argv[6], np.hstack([A, O]) if A.shape[0] > A.shape[1] * 0.8 else np.vstack([A, O]), [1, 93])
