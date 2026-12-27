"""Whole key-0 picture under the stacked original: python check_full.py out/final_k0.exr  -> qa/ship_1_full.jpg, ship_1_full_clean.jpg"""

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
s, w, Q = 3.0, (0, 0, 626, 360), (PROJ + "qa/")
lab = lambda i, t: cv2.putText(i.copy(), t, (12, 34), 0, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
cv2.imwrite(
    Q + "ship_1_full.jpg",
    np.vstack(
        [
            lab(C.ref(*w, s, "ship_sr.png"), "original, 526 frames stacked"),
            lab(C.film(C.crop(im, w, w, s), s), "render, softness and haze of the film"),
        ]
    ),
    [1, 92],
)
cv2.imwrite(Q + "ship_1_full_clean.jpg", np.clip(C.srgb(im) * 255, 0, 255).astype(np.uint8), [1, 94])
