"""Broad light in the spray that hangs over everything between the two waves (893-983): 4 x 3 fields of the whole picture, clip against mine -> ref/mistlight.npz. mistlight.py tag   (pictures: MIST=0 live.py 893 984 3 tag)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.append((PROJ + "src"))
import yuv

lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
O = yuv.Reader("ref/orig.mp4")
F, G = [], []
for fn in sorted(glob.glob(f"{HEAVY}look/{sys.argv[1]}/*.npy")):
    f = int(os.path.basename(fn)[:4])
    q, v = O(f)[:360, :626], np.load(fn)
    m = lambda a: np.stack(
        [[lin(a[j * 120 : j * 120 + 120, i * 156 : i * 156 + 156, ::-1] / 255.0).mean((0, 1)) for i in range(4)] for j in range(3)]
    )
    F.append(f)
    G.append(m(q) / m(v))
G = np.exp(gaussian_filter1d(np.log(np.stack(G)), 1.3, axis=0, mode="nearest")).clip(0.5, 1.6)
np.savez("ref/mistlight.npz", f=np.array(F), G=G.astype(np.float32))
print("MISTLIGHT", len(F), "keys", G.min().round(2), G.max().round(2))
