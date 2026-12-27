"""All clear frames laid over each other in the coordinates of key frame 0: a sharp, clean picture of the bow for modelling. -> ref/ship_sr.png (3 x, origin -160 -40)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.insert(0, (PROJ + "src"))
from track import im, R

z = np.load(R + "ref/track.npz")
H, n, e = z["H"], z["n"], z["e"]
S = 3
X0, Y0, W, HH = -160, -60, 1010, 600
T = np.array([[S, 0, -X0 * S + (S - 1) / 2], [0, S, -Y0 * S + (S - 1) / 2], [0, 0, 1.0]])
F = [f for f in range(0, 546) if np.isfinite(H[f, 0, 0]) and (f == 0 or n[f] > 90)]
sharp = {f: cv2.Laplacian(cv2.cvtColor(im(f), cv2.COLOR_BGR2GRAY), cv2.CV_32F).std() for f in F}
print(len(F), "frames")
A = np.zeros((HH * S, W * S, 3), np.float32)
K = np.zeros((HH * S, W * S), np.float32)
ref = None
for ps in range(2):
    A[:] = 0
    K[:] = 0
    for f in F:
        a = cv2.warpPerspective(im(f).astype(np.float32), T @ H[f], (W * S, HH * S), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        m = cv2.warpPerspective(
            cv2.copyMakeBorder(np.ones((352, 618), np.float32), 4, 4, 4, 4, cv2.BORDER_CONSTANT), T @ H[f], (W * S, HH * S), flags=cv2.INTER_LINEAR
        )
        m = m * (m > 0.99)
        w = m * float(sharp[f]) ** 2
        if ref is not None:
            d = np.abs(cv2.GaussianBlur(a, (0, 0), 2) - ref).mean(-1)
            w = w * np.exp(-((d / 9.0) ** 2))
        A += a * w[..., None]
        K += w
    out = A / np.maximum(K, 1e-3)[..., None]
    ref = cv2.GaussianBlur(out, (0, 0), 2)
b = cv2.GaussianBlur(out, (0, 0), 3.2)
s = np.clip(out + 1.6 * (out - b), 0, 255)
s[K < 1e-2] = 0
cv2.imwrite(R + "ref/ship_sr.png", s.astype(np.uint8))
cv2.imwrite(R + "ref/ship_sr_soft.png", out.clip(0, 255).astype(np.uint8))
print(s.shape)
