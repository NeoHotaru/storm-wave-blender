"""Where the far water of the clip goes over into the haze: for 25 columns how many points below the true horizon the picture stops being as grey as the haze (green minus red under 8 steps).
python hazeline.py  -> ref/hazeline.npz: f, x, d (points of the clip below the horizon)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, seacam, seamask
from scipy.ndimage import median_filter, gaussian_filter1d

R = PROJ
X = np.linspace(13, 613, 25)
F = list(range(0, 541, 4)) + list(range(960, 1300, 4))
rd = yuv.Reader(R + "ref/orig.mp4")
O = []
for f in F:
    v = cv2.GaussianBlur(rd(f)[:360, :626].astype(np.float32), (0, 0), 3.0, sigmaY=1.2)
    gr = v[..., 1] - v[..., 2]
    A = seacam.cam(f)[1]
    sh = seamask.mask(f, 5)
    o = []
    for x in X:
        h = 179.5 - 506.6 * ((x - 312.5) / 506.6 * float(A[0][2]) + float(A[2][2])) / float(A[1][2])
        c = np.median(gr[:, int(x) - 9 : int(x) + 10], 1)
        ys = np.arange(max(int(h) - 6, 2), 356)
        ok = c[ys] > 8.0
        k = np.convolve(ok.astype(int), np.ones(6, int), "valid")
        i = np.where(k == 6)[0]
        y = ys[i[0]] if len(i) else np.nan
        h = h if not len(i) or y > 5 else y + 25
        o.append(np.nan if not len(i) or sh[max(int(y) - 2, 0) : int(y) + 3, int(x)].any() else y - h)
    O.append(o)
O = np.array(O)
print("known", np.isfinite(O).mean().round(3))
P = np.zeros_like(O)
F = np.array(F)
for part in (F < 600, F > 600):
    q = O[part]
    med = np.nanmedian(q, 1)
    med = np.where(np.isfinite(med), med, np.nanmedian(q))
    q = np.stack([np.interp(X, X[np.isfinite(r)], r[np.isfinite(r)]) if np.isfinite(r).sum() > 2 else np.full(len(X), m) for r, m in zip(q, med)])
    q = median_filter(q, (5, 5), mode="nearest")
    P[part] = gaussian_filter1d(gaussian_filter1d(q, 1.2, axis=0), 1.0, axis=1)
np.savez(R + "ref/hazeline.npz", f=F, x=X, d=P)
[print(f, P[i].round(0).astype(int)[::3]) for i, f in enumerate(F) if f % 40 == 0]
