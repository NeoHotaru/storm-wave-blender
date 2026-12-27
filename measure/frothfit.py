"""Numbers for the window under water, frames 558-744 (froth.py) -> ref/froth.npz
light     f, 8, 14, 3   mean colour (b g r) of 14 x 8 fields; the black arm and the mirrored lamps are left out
band      f, 3, 4, 3    strength of the texture relative to the light: three size bands (.8-3, 3-8, 8-20 points), 4 x 3 zones
shift     f, 2          movement of the texture between two frames where it can be followed (points), nan elsewhere"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.append((PROJ + "src"))
import yuv

R = PROJ
O = yuv.Reader(R + "ref/orig.mp4")
F = np.arange(558, 745)
B = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
yy, xx = np.mgrid[0:360, 0:626].astype(np.float32)
prev = None
from froth import ARM, arm_edges

light, band, shift = [], [], []


def cells(a, w, nx, ny):  # weighted means of fields; empty ones are filled from their neighbours
    n = cv2.resize(w, (nx, ny), interpolation=cv2.INTER_AREA)
    s = cv2.resize(a * (w[..., None] if a.ndim == 3 else w), (nx, ny), interpolation=cv2.INTER_AREA)
    N = n[..., None] if a.ndim == 3 else n
    bad = n < 0.22
    if bad.any():
        k = np.where(bad, 0, n).astype(np.float32)
        q = (lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 0.9))(np.where(N < 0.22, 0, s))
        z = cv2.GaussianBlur(k, (0, 0), 0.9)
        z = z[..., None] if a.ndim == 3 else z
        return np.where(N < 0.22, q / np.maximum(z, 1e-4), s / np.maximum(N, 1e-4))
    return s / N


for f in F:
    im = O(int(f))[:360, :626].astype(np.float32)
    g = im.mean(2)
    w = np.ones_like(g)
    if f in ARM:
        l, r = arm_edges(int(f))
        w[(xx > l[:, None] - 9) & (xx < r[:, None] + 9)] = 0
    if 588 <= f <= 640:
        m = (g - cv2.medianBlur(g.astype(np.uint8), 61) > 14) & (xx > 488) & (yy > 170) & (yy < 345)
        w[cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0] = 0
    light.append(cells(im, w, 14, 8))
    wd = (B(w, 10) > 0.97).astype(np.float32)
    fill = np.where(w[..., None] > 0, im, cv2.resize(light[-1].astype(np.float32), (626, 360), interpolation=cv2.INTER_CUBIC)).mean(2)
    c = np.maximum(B(fill, 26), 2.0)
    band.append(
        [
            np.sqrt(np.maximum(cells(((B(fill, a) - B(fill, b)) / c) ** 2, np.maximum(wd, 1e-3), 4, 3), 0))
            for a, b in ((0.8, 3.0), (3.0, 8.0), (8.0, 20.0))
        ]
    )
    q = B(fill, 1.0) - B(fill, 9.0)
    s = [np.nan, np.nan]
    if prev is not None:
        W = cv2.createHanningWindow((420, 320), cv2.CV_32F)
        d, e = cv2.phaseCorrelate((prev * 1)[20:340, 100:520], (q * 1)[20:340, 100:520], W)
        if e > 0.12 and max(map(abs, d)) < 60:
            s = list(d)
    shift.append(s)
    prev = q
light, band, shift = map(np.array, (light, band, shift))
np.savez(R + "ref/froth.npz", f=F, light=light.astype(np.float32), band=band.astype(np.float32), shift=shift.astype(np.float32))
print(light.shape, band.shape)
np.set_printoptions(precision=1, suppress=True, linewidth=220)
for f in (574, 580, 583, 585, 587, 588, 589, 591, 592, 598, 606, 616, 628, 636, 646, 652, 660, 672, 688, 700, 709, 713, 718, 724):
    i = f - F[0]
    print(f, "light", light[i].mean((0, 1)), "band% (mean L M R)", *[(100 * band[i][b]).mean(0) for b in range(3)])
print("shift", [(int(f), *np.round(v, 0)) for f, v in zip(F, shift) if np.isfinite(v[0])])
# colour of the mirrored lamps: the lightest points near their places
from froth import LA

O = yuv.Reader(R + "ref/orig.mp4")
K = sorted(LA)
C = np.zeros((len(F), 3, 3), np.float32)
for i, f in enumerate(F):
    im = cv2.GaussianBlur(O(int(f))[:360, :626].astype(np.float32), (0, 0), 0.7)
    if 588 <= f <= 641:
        for j in range(3):
            x, y = [np.interp(f, K, [LA[k][2 * j + d] for k in K]) for d in (0, 1)]
            v = im[max(int(y - 13), 0) : int(y + 14), max(int(x - 12), 0) : min(int(x + 13), 626)].reshape(-1, 3)
            o = np.argsort(v.sum(1))
            C[i, j] = v[o[int(0.86 * len(o)) : int(0.97 * len(o))]].mean(0) if len(v) else 0
z = dict(np.load(R + "ref/froth.npz"))
z["lamp"] = C
np.savez(R + "ref/froth.npz", **z)
print("lamps", [(int(f), C[i].mean(1).round().tolist()) for i, f in enumerate(F) if f in (590, 594, 600, 604, 612, 620, 632)])
