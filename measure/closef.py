"""564-571: the water closes over the window. Light of the clip in fields of 4 points (156 x 90), small steps of the codec taken out -> ref/closef.npz (f, v b g r 0..255)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv

if __name__ == "__main__":
    rd = yuv.Reader((PROJ + "ref/orig.mp4"))
    F = np.arange(560, 575)
    O = []
    for f in F:
        v = rd(int(f))[:360, :626].astype(np.float32)
        p = cv2.copyMakeBorder(v, 24, 24, 24, 24, cv2.BORDER_REFLECT)
        for _ in range(2):
            p = cv2.bilateralFilter(p, 25, 9.0, 7.0)
        O.append(cv2.resize(cv2.GaussianBlur(p, (0, 0), 1.9)[24:-24, 24:-24], (156, 90), interpolation=cv2.INTER_AREA))
    np.savez_compressed((PROJ + "ref/closef.npz"), f=F, v=np.stack(O).astype(np.float16))
    print(np.stack(O).shape)
