"""Enlarged original above the render at the same softness, both sharpened a little, with a pixel grid: python wcmp.py render.exr box(u0,v0,u1,v1 of the render) u0 v0 u1 v1 scale out.jpg"""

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

im = C.load(sys.argv[1])
box = tuple(map(float, sys.argv[2].split(",")))
w = tuple(map(float, sys.argv[3:7]))
s = float(sys.argv[7])
a = C.ref(*w, s, "ship_sr.png")
q = C.film(C.crop(im, box, w, s), s).astype(np.float32)
b = np.clip(2 * q - cv2.GaussianBlur(q, (0, 0), s * 0.8), 0, 255).astype(np.uint8)
st = 5 if s > 7 else 10
for q in (a, b):
    for u in np.arange(np.ceil(w[0] / st) * st, w[2], st):
        x = int((u - w[0] + 0.5) * s)
        cv2.line(q, (x, 0), (x, 6), (0, 255, 255), 1)
        cv2.putText(q, str(int(u)), (x + 1, 16), 0, 0.35, (0, 255, 255), 1)
    for v in np.arange(np.ceil(w[1] / st) * st, w[3], st):
        y = int((v - w[1] + 0.5) * s)
        cv2.line(q, (0, y), (6, y), (0, 255, 255), 1)
        cv2.putText(q, str(int(v)), (8, y + 4), 0, 0.35, (0, 255, 255), 1)
cv2.imwrite(sys.argv[8], np.hstack([a, b]) if a.shape[0] > a.shape[1] * 1.15 else np.vstack([a, b]), [1, 93])
