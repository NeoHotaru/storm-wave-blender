"""Broad colour of whole picture regions, clip against mine, with window and phone: wbcal.py dir f,f,... -> ratio (linear) for the bright and the middle part of the left, middle and right third"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "1")
import sys, cv2, numpy as np

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, yuv
from glass import Glass

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
O = yuv.Reader("ref/orig.mp4")
G = Glass(626 if os.environ["DOWN"] == "1" else 1920 // int(os.environ["DOWN"]))
b = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 7)
for f in [int(q) for q in sys.argv[2].split(",")]:
    if not os.path.exists(f"{sys.argv[1]}/{f:04d}.exr"):
        continue
    v = cv2.resize(
        G.shoot(f, comp.scene(sys.argv[1], (HEAVY + "full/") + ("e1" if f < 1048 else "e"), f), grain=0.0).cpu().numpy(),
        (626, 360),
        interpolation=cv2.INTER_AREA,
    )
    np.save(f"{HEAVY}look/wb_{f:04d}.npy", v[..., ::-1])
    o, m = b(lin(O(f)[:360, :626, ::-1] / 255.0)), b(lin(v))
    t = []
    for x0, x1 in ((4, 210), (210, 420), (420, 560)):
        for y0, y1 in ((0, 120), (120, 240), (240, 356)):
            t.append(np.median((o[y0:y1, x0:x1] / m[y0:y1, x0:x1]).reshape(-1, 3), 0))
    print(f, " ".join("%.2f/%.2f/%.2f" % tuple(q) + (" |" if i % 3 == 2 else "") for i, q in enumerate(t)))
