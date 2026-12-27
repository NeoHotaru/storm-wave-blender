"""consecutive frames of the great wave, mine only, small: heroseq.py f0 f1 step out.jpg per_row scale"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("DOWN", "3")
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import comp, final, yuv, soft
from glass import Glass

W = 1920 // int(os.environ["DOWN"])
G = Glass(W)
L = []
f0, f1, st, out, n, s = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
for f in range(f0, f1, st):
    v = (G.shoot(f, final.scene((HEAVY + "r1920"), f)) * 255).cpu().numpy()[..., ::-1]
    m = soft.picture(v.astype(np.float32)).clip(0, 255).astype(np.uint8)
    np.save(f"{HEAVY}soft/h_{f:04d}.npy", m)
    m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(m, str(f), (6, 20), 0, 0.6, (0, 0, 255), 2)
    L.append(m)
L += [L[-1] * 0] * (-len(L) % n)
cv2.imwrite(out, np.vstack([np.hstack(L[i : i + n]) for i in range(0, len(L), n)]), [1, 90])
