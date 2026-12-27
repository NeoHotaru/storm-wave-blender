"""Render of one film frame next to the film: python cmpframe.py render.exr <file number> out.jpg [u0 v0 u1 v1 scale]   (film pixels, 626 x 360)"""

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
a = cv2.imread(f"{PROJ}ref/f/{int(sys.argv[2]):04d}.png")
w = tuple(map(float, sys.argv[4:8])) if len(sys.argv) > 7 else (0, 0, 626, 360)
s = float(sys.argv[8]) if len(sys.argv) > 8 else 2.0
A = np.array([[1 / s, 0, w[0] + (1 / s - 1) / 2], [0, 1 / s, w[1] + (1 / s - 1) / 2], [0, 0, 1.0]])
z = (int((w[2] - w[0]) * s), int((w[3] - w[1]) * s))
o = cv2.warpPerspective(a, A, z, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
b = C.film(C.crop(im, (0, 0, 626, 360), w, s), s)
n = np.clip(C.srgb(C.crop(im, (0, 0, 626, 360), w, s)) * 255, 0, 255).astype(np.uint8)
st = np.hstack if z[0] < z[1] * 1.3 else np.vstack
cv2.imwrite(sys.argv[3], st([o, b]), [1, 93])
