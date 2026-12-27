"""Broad light of 730-749, the frames in which the foam on the window gives way to the view: 12 x 7 fields of the clip against mine -> ref/gaplight.npz (read by glass.py). gapfit.py [check]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, sys

os.environ.setdefault("DOWN", "3")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import cv2, numpy as np, torch, comp, final, yuv
from glass import Glass
from scipy.ndimage import gaussian_filter1d as gf

os.chdir(PROJ)
W = 1920 // int(os.environ["DOWN"])
G = Glass(W)
F = np.arange(730, 750)
R = yuv.Reader("ref/orig.mp4")
chk = "check" in sys.argv
n = 1 if chk else 2
lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
fld = lambda v: cv2.resize(
    cv2.GaussianBlur(cv2.resize(lin(v.astype(np.float32) / 255).astype(np.float32), (624, 357), interpolation=cv2.INTER_AREA), (0, 0), 6.0),
    (12, 7),
    interpolation=cv2.INTER_AREA,
)
C = np.stack([fld(R(f)[:360, :626])[..., ::-1] for f in F])
S = [final.scene((HEAVY + "r1920"), int(f)) for f in F]
c = np.zeros((len(F), 7, 12, 3)) if not chk else None
for k in range(n):
    if not chk:
        G.gap = dict(f=F, c=c)
    with torch.no_grad():
        M = np.stack([fld((G.shoot(int(f), s, grain=0.0) * 255).cpu().numpy()) for f, s in zip(F, S)])
    e = np.log(C / np.maximum(M, 1e-4))
    print(
        "round",
        k,
        "off (log light) mean %.3f max %.3f" % (np.abs(e).mean(), np.abs(e).max()),
        [round(float(np.abs(q).mean()), 3) for q in e],
        flush=True,
    )
    if not chk:
        c = np.clip(c + e * 1.05, -0.55, 0.55)
        c = gf(c, 0.8, axis=0) if k == n - 1 else c
if not chk:
    c = c * np.interp(F, [729, 730, 746, 750], [0.6, 1, 1, 0.15])[:, None, None, None]
    np.savez("ref/gaplight.npz", f=F, c=c)
    print("written")
