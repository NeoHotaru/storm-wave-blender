"""Brightness of points on the ship, original against render. python shipcol.py exrdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.path.insert(0, (PROJ + "src"))
import numpy as np, cv2, comp, seacam

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
P = {
    "gundeck": (7.0, 0.3, 2.4),
    "fore12": (12.6, 2.6, 0.0),
    "fore13": (13.0, 3.4, 0.0),
    "fore17": (17.5, 1.8, 0.0),
    "fore19": (19.5, 0.2, 0.0),
    "bulw_p": (17.5, 3.75, 0.6),
    "bulw_s": (17.5, -3.9, 0.6),
    "gun": (5.2, -1.2, 4.1),
}
R = {k: [] for k in P}
for f in map(int, sys.argv[2].split(",")):
    C, Z, I = [t.cpu().numpy() for t in comp.load(f"{sys.argv[1]}/{f:04d}.exr")]
    H, W = Z.shape
    im = lin(cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")[..., ::-1] / 255.0)
    o = cv2.resize(C[..., :3], (626, 360), interpolation=cv2.INTER_AREA)
    eye, A, S, M = seacam.cam(f)
    r = []
    for n, p in P.items():
        q = A @ ((np.array(p) - seacam.G) @ M.T + S - eye)
        u, v = int(506.6 * q[0] / q[2] + 312.5), int(506.6 * q[1] / q[2] + 179.5)
        if not (8 <= u < 618 and 6 <= v < 352):
            continue
        w = np.s_[v - 4 : v + 5, u - 6 : u + 7]
        a, b = np.median(im[w].reshape(-1, 3), 0), np.median(o[w].reshape(-1, 3), 0)
        R[n].append(a / b)
        r.append(f"{n} o{(a*1e3).round().astype(int).tolist()} b{(b*1e3).round().astype(int).tolist()}")
    print(f, " | ".join(r))
print("ratio", {n: np.median(v, 0).round(2).tolist() for n, v in R.items() if v})
