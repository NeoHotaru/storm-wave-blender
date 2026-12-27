"""Finished look (scene + glass + phone) next to the original. cmp.py exrdir simdir out.jpg frames [pairs per row] [scale] [crop=x0,y0,x1,y1 in 626 px]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
import comp
from glass import Glass

a = [x for x in sys.argv[1:] if "=" not in x]
o = dict(x.split("=") for x in sys.argv[1:] if "=" in x)
ex, sim, out = a[:3]
n = int(a[4]) if len(a) > 4 else 2
sc = float(a[5]) if len(a) > 5 else 0.5
G = None
T = []
for f in map(int, a[3].split(",")):
    im = comp.scene(ex, sim, f)
    G = G or Glass(im.shape[1])
    v = (G.shoot(f, im) * 255).cpu().numpy()[..., ::-1].astype(np.uint8)
    Q = cv2.resize(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png"), (v.shape[1], v.shape[0]), interpolation=cv2.INTER_CUBIC)
    if "crop" in o:
        k = v.shape[1] / 626
        c = [int(round(float(q) * k)) for q in o["crop"].split(",")]
        v, Q = v[c[1] : c[3], c[0] : c[2]], Q[c[1] : c[3], c[0] : c[2]]
    r = np.hstack([Q, v]).copy()
    r = cv2.resize(r, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc != 1 else r
    cv2.putText(r, str(f), (8, 24), 0, 0.7, (0, 0, 0), 4)
    cv2.putText(r, str(f), (8, 24), 0, 0.7, (80, 255, 255), 2)
    T.append(r)
while len(T) % n:
    T.append(T[-1] * 0)
cv2.imwrite(out, np.vstack([np.hstack(T[i : i + n]) for i in range(0, len(T), n)]), [1, 91])
