"""How far water and spray have come over the deck (ship x of the front). python front.py dirs frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np

sys.path.insert(0, (PROJ + "src"))
import seacam

print("aim y=0: 521 23.5 | 527 21 | 533 18.5 | 541 14.5 | 551 9.5 | 561 5 | 572 .7")
for d in sys.argv[1].split(","):
    for f in map(int, sys.argv[2].split(",")):
        z = np.load(f"{d}/w_{f:04d}.npz")
        den = z["den"]
        o = z["o"]
        dx = float(z["dx"])
        eye, A, S, M = seacam.cam(f)
        i, j, k = np.where(den > 100)
        Q = (np.stack([i, j, k], 1) * dx + dx / 2 + o - S) @ M + seacam.G
        r = []
        for y0 in (-5, 0, 5):
            u = (np.abs(Q[:, 1] - y0) < 1.2) & (Q[:, 0] > 0) & (Q[:, 0] < 56)
            v = Q[u & (Q[:, 2] > 2.5), 0]
            w = Q[u & (Q[:, 2] > 5.0), 0]
            r.append(f"{np.sort(v)[min(8, len(v)-1)] if len(v) else 99:5.1f}/{np.sort(w)[min(8, len(w)-1)] if len(w) else 99:5.1f}")
        P = ((z["dp"] / 65535.0 * z["L"] + o - S) @ M) + seacam.G if "dp" in z.files else np.zeros((0, 3))
        s = (np.abs(P[:, 1]) < 4) & (P[:, 2] > 1.0) & (P[:, 0] > -1) & (P[:, 0] < 40)
        q = P[s]
        h = np.histogram(q[:, 0], np.arange(0, 26, 3))[0] if len(q) else []
        print(d.split("/")[-1], f, "water front z>2.5 / z>5 at y -5, 0, 5:", " | ".join(r), "  clumps per 3 m from x=0:", list(h), flush=True)
