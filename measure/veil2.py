"""Light on the gun deck (always in the picture, dark, matt) over time in the original: shows the veil of the wet window. -> ref/veil.json {frame: [r,g,b linear]}"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
import seacam

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
X, Y = np.meshgrid(np.arange(4.2, 7.5, 0.1), np.arange(0.9, 3.6, 0.1), indexing="ij")
P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel() + 2.40], 1)
O = {}
for f in list(range(0, 570, 10)) + list(range(735, 1301, 5)):
    eye, A, S, M = seacam.cam(f)
    q = ((P - seacam.G) @ M.T + S - eye) @ A.T
    u, v = 506.6 * q[:, 0] / q[:, 2] + 312.5, 506.6 * q[:, 1] / q[:, 2] + 179.5
    k = (q[:, 2] > 0.5) & (u > 3) & (u < 622) & (v > 3) & (v < 356)
    if k.sum() < 60:
        continue
    im = lin(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1] / 255.0)
    c = im[np.round(v[k]).astype(int), np.round(u[k]).astype(int)]
    O[f] = [round(float(a), 4) for a in np.percentile(c, 40, axis=0)]
json.dump(O, open((PROJ + "ref/veil.json"), "w"))
[print(f, O[f]) for f in list(O)[::4]]
