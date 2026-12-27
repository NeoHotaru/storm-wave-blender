"""Piece of the picture out of the live pipeline under the original: herocrop.py f,f,f x0,y0,x1,y1 out.jpg scale"""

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
O = yuv.Reader("ref/orig.mp4")
x0, y0, x1, y1 = [int(q) for q in sys.argv[2].split(",")]
s = float(sys.argv[4])
A = []
B = []
for f in map(int, sys.argv[1].split(",")):
    v = (G.shoot(f, final.scene((HEAVY + "r1920"), f)) * 255).cpu().numpy()[..., ::-1]
    m = soft.picture(v.astype(np.float32)).clip(0, 255).astype(np.uint8)
    o = O(f)[:360, :626].copy()
    for im, L in ((o, A), (m, B)):
        c = cv2.resize(im[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, str(f), (6, 18), 0, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        L.append(np.hstack([c, c[:, :4] * 0]))
cv2.imwrite(sys.argv[3], np.vstack([np.hstack(A), np.hstack(B)]), [1, 93])
