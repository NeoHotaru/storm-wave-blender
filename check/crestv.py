"""Crest place, front of the water above the deck and its speed, in ship axes. python crestv.py simdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.path.insert(0, (PROJ + "src"))
import numpy as np, seacam

for f in map(int, sys.argv[2].split(",")):
    z = np.load(f"{sys.argv[1]}/w_{f:04d}.npz")
    eye, A, S, M = seacam.cam(f)
    d = z["den"].astype(np.float32) / 200
    b = z["band"]
    i, j, k = np.unravel_index(b, d.shape)
    dx = float(z["dx"])
    P = np.stack([i, j, k], 1) * dx + dx / 2 + z["o"]
    q = (P - S) @ M + seacam.G
    v = z["vel"].astype(np.float32)
    Vs = (np.array(seacam.ship(f + 0.5)[0]) - np.array(seacam.ship(f - 0.5)[0])) * 29.92
    H = []
    w = d.ravel()[b] > 0.5
    for y0 in (-6, 0, 6):
        s1 = (np.abs(q[:, 1] - y0) < 1.0) & (q[:, 0] > 0) & (q[:, 0] < 60) & w
        if not s1.any():
            continue
        m = q[s1, 2].argmax()
        t = s1 & (q[:, 2] > 2.5)
        H.append(
            (
                y0,
                "crest x",
                round(float(q[s1][m, 0]), 1),
                "z",
                round(float(q[s1][m, 2]), 1),
                "front",
                round(float(q[t, 0].min()), 1) if t.any() else None,
                "v",
                round(float(np.percentile(v[t, 0], 5)), 1) if t.any() else None,
            )
        )
    print(f, "ship", Vs.round(1), "pitch", round(float(np.degrees(np.arcsin(M[0, 2]))), 1), *H, sep=" ")
