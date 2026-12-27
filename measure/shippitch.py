"""Pitch and roll of the ship after the great wave out of (a) the phone against the ship (camfix) and (b) the sea edge in the clip (hztrack.py + rows read by eye) -> table"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np

sys.path.insert(0, (PROJ + "src"))
import seacam

deg = np.degrees
OFF = 22.0


def rel(f):
    S, M = seacam.ship(f)
    return seacam.cam(f, True)[1] @ M  # rows right/down/forward in ship axes


def att(f, row, slope, off=OFF):  # horizon line in the picture: row at x = 140 minus off, slope
    y0 = (row - off + slope * (312.5 - 140) - 179.5) / 506.6
    n = np.array([slope, -1.0, 0.0])
    n[2] = -(n[1] * y0)
    n /= np.linalg.norm(n)
    u = rel(f).T @ n
    return deg(np.arcsin(u[0])), deg(np.arctan2(u[1], u[2]))


if __name__ == "__main__":
    z = np.load("qa/hz_e.npz")
    R = {
        753: (6, 0.03),
        756: (12, 0.03),
        759: (10, 0.03),
        768: (33, 0.03),
        771: (35, 0.03),
        774: (37, 0.03),
        777: (38, 0.03),
        780: (38, 0.03),
        783: (38, 0.03),
    }
    for f, r, s in zip(z["f"], z["row"], z["slope"]):
        R.setdefault(int(f), (r, s)) if f >= 784 else None
    for f in sorted(R):
        if f % 3 == 0:
            p, r = att(f, *R[f])
            g = seacam.ship(f)[1]
            print(
                f,
                "row %5.1f slope %.2f" % R[f],
                "pitch %6.2f roll %6.2f" % (p, r),
                "| old model %6.2f %6.2f" % (deg(np.arcsin(g[2, 0])), deg(np.arctan2(g[2, 1], g[2, 2]))),
            )
