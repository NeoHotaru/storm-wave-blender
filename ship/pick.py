"""key-0 pixel <-> ship point.  from pick import on, px"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np

m = np.load((PROJ + "ref/motion.npz"))
M0, E0 = m["M0"], m["E0"]
F, CX, CY = 506.612, 312.5, 179.5


def ray(u, v):
    d = np.array([(u - CX) / F, (v - CY) / F, 1.0])
    return M0.T @ d


def on(u, v, **k):
    """point on the plane x= / y= / z="""
    ((a, q),) = k.items()
    i = "xyz".index(a)
    d = ray(u, v)
    t = (q - E0[i]) / d[i]
    return E0 + d * t


def px(P):
    P = np.atleast_2d(np.asarray(P, float))
    c = (P - E0) @ M0.T
    return np.c_[c[:, 0] / c[:, 2] * F + CX, c[:, 1] / c[:, 2] * F + CY]
