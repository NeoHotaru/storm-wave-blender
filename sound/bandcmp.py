"""bandcmp.py mix.wav [t0 t1 step] -> level of the clip and of a mix in five bands over time"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt


def L(p):
    x, sr = sf.read(p, always_2d=True)
    return x.mean(1), sr


b, sr = L(sys.argv[1])
o, so = L((PROJ + "ref/orig.wav"))
t0, t1, st = [float(v) for v in (sys.argv[2:5] or (0, 43, 1))]
bands = [(40, 120), (120, 400), (400, 1200), (1200, 4000), (4000, 12000)]
fl = lambda x, s, lo, hi: sosfiltfilt(butter(4, [lo, hi], "band", fs=s, output="sos"), x)
O = [fl(o, so, *q) for q in bands]
B = [fl(b, sr, *q) for q in bands]
lv = lambda x, s, a, c: 10 * np.log10(np.mean(x[int(a * s) : int(c * s)] ** 2) + 1e-12)
print("time  frame | all clip mine | " + " | ".join("%d-%d" % q for q in bands))
D = []
for t in np.arange(t0, t1, st):
    r = [(lv(p, so, t, t + st), lv(q, sr, t, t + st)) for p, q in zip(O, B)]
    a = (lv(o, so, t, t + st), lv(b, sr, t, t + st))
    D.append([y - x for x, y in [a] + r])
    print("%5.1f %4d | %5.0f %5.0f | " % (t, t * 29.921, *a) + " | ".join("%4.0f %4.0f" % q for q in r))
D = np.array(D)
print("mean mine-clip", np.round(D.mean(0), 1), "spread", np.round(D.std(0), 1))
