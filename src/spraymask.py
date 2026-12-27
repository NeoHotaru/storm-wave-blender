"""Where spray hides the water in the original (True), from the measured clouds of plume.py; kept in heavy/tex/spray_####.npy"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))


def mask(f, grow=8, th=0.05):
    fn = f"{HEAVY}tex/spray/{f:04d}.npy"
    src = os.path.getmtime((PROJ + "src/plume.py"))
    if not os.path.exists(fn) or os.path.getmtime(fn) < src:
        import torch, seacam, plume

        os.makedirs(os.path.dirname(fn), exist_ok=True)
        T = np.zeros((360, 626), np.float32)
        if any(a < f < b for a, b, *_ in plume.events()):
            import vol

            h = vol.C["h"]
            vol.C["h"] = 0.2
            eye, A, S, M = seacam.cam(f)
            L = plume.layers(f, eye, A, 626, 360, torch.full((360, 626), 60.0, device="cuda"))
            vol.C["h"] = h
            T = sum(l[0] for l in L).cpu().numpy() if L else T
        np.save(fn, T.astype(np.float32))
    return cv2.dilate((np.load(fn) > th).astype(np.uint8), np.ones((2 * grow + 1,) * 2, np.uint8)) > 0
