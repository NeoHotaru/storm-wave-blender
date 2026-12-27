"""frames f0..f1 out of the live pipeline under the original, also where the window is under water: closeseq.py f0 f1 step out.jpg per_row scale"""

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

G = Glass(640)
O = yuv.Reader("ref/orig.mp4")
f0, f1, st, out, n, s = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), float(sys.argv[6])
A, B = [], []
for f in range(f0, f1 + 1, st):
    im = None if 572 <= f <= 725 else final.scene((HEAVY + "r1920"), f)
    v = (G.shoot(f, im) * 255).cpu().numpy()[..., ::-1]
    m = soft.picture(v.astype(np.float32)).clip(0, 255).astype(np.uint8)
    o = O(f)[:360, :626].copy()
    for q, L in ((o, A), (m, B)):
        q = cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(q, str(f), (5, 16), 0, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        L.append(q)
R = []
for i in range(0, len(A), n):
    R += [np.hstack(q[i : i + n] + [q[0] * 0] * (n - len(q[i : i + n]))) for q in (A, B)]
cv2.imwrite(out, np.vstack(R), [1, 92])
