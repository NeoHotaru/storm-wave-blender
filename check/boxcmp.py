"""Mean picture colours (sRGB 0-255) of the original and mine in boxes. boxcmp.py exrdir 'run frame x0,y0,x1,y1;...'"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, sys

sys.path.insert(0, (PROJ + "src"))
import cv2, numpy as np, comp
from glass import Glass

G = None
last = None
for q in sys.argv[2].split(";"):
    r, f, b = q.split()
    f = int(f)
    x0, y0, x1, y1 = map(int, b.split(","))
    if last != (r, f):
        im = comp.scene(sys.argv[1], f"{HEAVY}full/{r}", f)
        G = G or Glass(im.shape[1])
        v = (G.shoot(f, im) * 255).cpu().numpy()
        v = cv2.resize(v, (626, 360), interpolation=cv2.INTER_AREA)
        Q = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1].astype(float)
        last = (r, f)
    a, c = Q[y0:y1, x0:x1].mean((0, 1)), v[y0:y1, x0:x1].mean((0, 1))
    L = lambda s: (np.clip(s, 1, 255) / 255) ** 2.2
    print(f"{r} {f} {b:18s} original {a.round().astype(int)} mine {c.round().astype(int)} linear ratio {np.round(L(a) / L(c), 2)}")
