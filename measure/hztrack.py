"""Upper edge of the visible sea in the clip (dark band under the bright sky), followed steadily in time: row at x = 140 and slope, for frames with drops on the glass. hztrack.py f0 f1 out.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, seacam

O = yuv.Reader("ref/orig.mp4")
f0, f1 = int(sys.argv[1]), int(sys.argv[2])
X0, X1, XC = 12, 268, 140.0
R_ = np.arange(-10, 150, 1.0)
S_ = np.arange(-0.02, 0.30, 0.02)
u = np.arange(X0, X1, 3)
fr = list(range(f0, f1))
C = np.zeros((len(fr), len(R_), len(S_)), np.float32)
for i, f in enumerate(fr):
    o = O(f)[:260, :626].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    o = cv2.GaussianBlur(o, (0, 0), 1.5)
    I = np.vstack([np.repeat(o[:1], 60, 0), o])
    J = np.vstack([np.zeros((1, 626), np.float32), np.cumsum(I, 0)])  # rows above the picture: like its first row
    box = lambda y, a, b: (J[np.clip(y + 60 + b, 0, 320).astype(int), u] - J[np.clip(y + 60 + a, 0, 320).astype(int), u]) / (b - a)
    for k, s in enumerate(S_):
        y = np.round(R_[:, None] + s * (u - XC)[None])
        up, dn, far = box(y, -13, -1), box(y, 3, 17), box(y, -40, -14)
        d = np.clip(up - dn, -10, 30)
        C[i, :, k] = np.mean(d, 1) + 0.6 * np.median(d, 1) - 0.55 * np.abs(np.median(far, 1) - np.median(up, 1)) - 0.25 * np.std(up, 1)
A = (C - C.mean((1, 2), keepdims=True)) / C.std((1, 2), keepdims=True)
n = A.shape[1:]
V = A[0].copy()
B = []
for i in range(1, len(fr)):
    d = np.abs(np.arange(n[1])[:, None] - np.arange(n[1])[None]) * 0.8
    m = V[:, None, :] - d
    j1 = m.argmax(-1)
    v1 = np.take_along_axis(m, j1[..., None], -1)[..., 0]
    w = 6
    P = np.pad(v1, ((w, w), (0, 0)), constant_values=-1e9)
    T = np.stack([P[w + q : w + q + n[0]] - 0.10 * abs(q) - 0.012 * q * q for q in range(-w, w + 1)], -1)
    j0 = T.argmax(-1)
    r0 = np.arange(n[0])[:, None] + j0 - w
    B.append((np.clip(r0, 0, n[0] - 1), j1))
    V = np.take_along_axis(T, j0[..., None], -1)[..., 0] + A[i]
r, s = np.unravel_index(V.argmax(), n)
path = [(r, s)]
for r0, j1 in B[::-1]:
    r2 = r0[r, s]
    s = j1[r2, s]
    r = r2
    path.append((r, s))
path = path[::-1]
row, slo, q = np.array([R_[p[0]] for p in path]), np.array([S_[p[1]] for p in path]), np.array([A[i][p] for i, p in enumerate(path)])
np.savez(sys.argv[3], f=np.array(fr), row=row, slope=slo, q=q)


def line(f, fix):
    A = seacam.cam(f, fix)[1]
    y = lambda u: 179.5 - 506.6 * (((u - 312.5) / 506.6) * A[0, 2] + A[2, 2]) / A[1, 2]
    return y(XC), (y(520) - y(100)) / 420


for i in range(0, len(fr), max(1, len(fr) // 45)):
    y, s = line(fr[i], False)
    y2, s2 = line(fr[i], True)
    print(
        fr[i],
        "edge row %5.1f slope %5.2f sure %4.1f" % (row[i], slo[i], q[i]),
        "| my horizon old %5.1f %5.2f new %5.1f %5.2f" % (y, s, y2, s2),
        "| edge - old %5.1f  edge - new %5.1f" % (row[i] - y, row[i] - y2),
    )
