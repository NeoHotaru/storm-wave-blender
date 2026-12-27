"""Brightness across rail and stringers, original against render at the same softness: python prof.py render.exr box  -> for each place: plating level, darkest and brightest value across the line (linear, haze removed)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import sys, cv2, numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import compare as C, geom as G, pick
from scipy.ndimage import map_coordinates as mc

im = C.load(sys.argv[1])
box = tuple(map(float, sys.argv[2].split(",")))
s = 6.0
w = (280, 172, 520, 300)
a = C.lin(C.ref(*w, s).astype(np.float32) / 255).mean(2) - 0.040
b = cv2.GaussianBlur(C.crop(im, box, w, s), (0, 0), 0.55 * s).mean(2)


def pl(s_, h):
    q = G.plating(np.abs([s_]), h)[0].copy()
    q[1] *= np.sign(s_) or 1
    return q


get = lambda A, P: mc(A, [(P[:, 1] - w[1] + 0.5) * s - 0.5, (P[:, 0] - w[0] + 0.5) * s - 0.5], order=1)
for nm, h in (("rail", 1.0), ("stringer up", G.STRINGER[0][0]), ("stringer low", G.STRINGER[1][0])):
    for q in (-7.2, -5.6, -4.1, -2.6, -1.3, -0.55, 0.55, 1.3, 2.6, 4.1, 5.6):
        p0 = pick.px(pl(q, h))[0]
        p1 = pick.px(pl(q, h - 0.10))[0]
        d = p1 - p0
        d /= np.linalg.norm(d)
        t = np.arange(-5, 7.01, 0.25)
        P = p0 + t[:, None] * d
        if not (w[0] + 1 < P[:, 0].min() and P[:, 0].max() < w[2] - 1 and w[1] + 1 < P[:, 1].min() and P[:, 1].max() < w[3] - 1):
            continue
        A, B = get(a, P), get(b, P)
        k = (t > -2.5) & (t < 3.5)
        f = (
            lambda X: f"plate {np.median(X[t > 3.5]):.3f} dark {X[k].min():.3f}@{t[k][X[k].argmin()]:+.1f} light {X[k].max():.3f}@{t[k][X[k].argmax()]:+.1f}"
        )
        print(f"{nm:13s} s {q:+.2f} px {p0.round(0)}  orig {f(A)} | render {f(B)}")
