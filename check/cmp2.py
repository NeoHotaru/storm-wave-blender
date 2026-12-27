"""Finished look of any frames beside the clip, right run for each frame. cmp2.py f,f out.jpg [per_row] [scale] [crop=x0,y0,x1,y1]   env DOWN (picture size 1920 / DOWN), LOOK ...; soft=1: both as they look in the small film"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "2")
import sys, cv2, numpy as np, torch

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, yuv, soft
from glass import Glass

a = [x for x in sys.argv[1:] if "=" not in x]
o = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
n = int(a[2]) if len(a) > 2 else 2
sc = float(a[3]) if len(a) > 3 else 1.0
c = [int(v) for v in o.get("crop", "0,0,626,360").split(",")]
G = Glass(1920 // int(os.environ["DOWN"]))
T = []
for f in map(int, a[0].split(",")):
    v = (G.shoot(f, None if 572 <= f <= 725 else final.scene((HEAVY + "r1920"), f)) * 255).cpu().numpy()[..., ::-1]
    v = soft.picture(v.astype(np.float32), soft.MASS(f)).clip(0, 255) if "soft" in o else cv2.resize(v, (626, 360), interpolation=cv2.INTER_AREA)
    q = yuv.Reader("ref/orig.mp4")(f)[:360, :626]
    import sealook

    print(f, "rms", getattr(sealook.detail, "rms", None), getattr(sealook.detail, "rms2", None))
    r = np.hstack(
        [cv2.resize(p[c[1] : c[3], c[0] : c[2]].astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) for p in (q, v)]
    ).copy()
    cv2.putText(r, str(f), (6, 20), 0, 0.6, (0, 0, 0), 3)
    cv2.putText(r, str(f), (6, 20), 0, 0.6, (80, 255, 255), 1)
    T.append(r)
while len(T) % n:
    T.append(T[-1] * 0)
cv2.imwrite(a[1], np.vstack([np.hstack(T[i : i + n]) for i in range(0, len(T), n)]), [1, 92])
