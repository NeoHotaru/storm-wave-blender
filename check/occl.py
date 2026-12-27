"""Original frames with the model's crest lines (jumps of distance) in red and distance rings (20, 40, 80, 160 m) in cyan. occl.py out.jpg f,f,... [cols]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
from mesh import *

S = Sea(626)
S.pad = 0
O = []
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 2
for f in map(int, sys.argv[2].split(",")):
    eye, A, d, W, H, k = S.rays(f)
    v = d.reshape(-1, 3)
    t, hit, dx, dy, _ = S.hit(f, v, eye)
    vd = v / v.norm(dim=1, keepdim=True)
    r = torch.where(hit, t / vd[:, :2].norm(dim=1), torch.full_like(t, 3000.0)).view(H, W).cpu().numpy()
    im = cv2.resize(cv2.imread(f"ref/f/{f+1:04d}.png"), None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    r = cv2.resize(r.astype(np.float32), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    j = np.zeros(r.shape, bool)
    j[1:] = r[:-1] > r[1:] * 1.12 + 3
    im[j] = (0, 0, 255)
    for q in (20, 40, 80, 160):
        c = np.zeros(r.shape, bool)
        c[1:] = (r[:-1] > q) & (r[1:] <= q)
        im[c] = (255, 255, 0)
    cv2.putText(im, str(f), (10, 30), 0, 0.9, (0, 255, 255), 2)
    O.append(im)
while len(O) % cols:
    O.append(O[-1] * 0)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(O[i : i + cols]) for i in range(0, len(O), cols)]), [1, 88])
