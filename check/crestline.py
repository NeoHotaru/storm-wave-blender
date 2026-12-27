"""Analytic giant wave: crest place / height / steepest front slope across the course, in ship-centred world axes. python crestline.py '{json}' frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json

sys.path.insert(0, (PROJ + "src"))
import numpy as np, waves, seacam

L = waves.Long()
L.G.update(json.loads(sys.argv[1]))
Y = np.arange(-24, 25, 4.0)
print("amp", L.G["amp"], "narrow", L.G["narrow"], "veer", L.G["veer"], "delay", L.G["delay"], "hf", L.G["hf"])
print("y      " + " ".join(f"{y:12.0f}" for y in Y))
for f in map(int, sys.argv[2].split(",")):
    eye, A, S, M = seacam.cam(f)
    x = S[0] + 18.8 + np.arange(5, 60, 0.1)
    r = []
    for y in Y:
        e = L.eta(x, S[1] + y + 0 * x, f)
        i = int(e.argmax())
        s = np.gradient(e, x)
        r.append(f"{x[i]-S[0]-18.8:5.1f}/{e[i]:4.1f}/{s[max(i-150,0):i].max() if i else 0:4.2f}")
    print(f, " ", " ".join(r))
