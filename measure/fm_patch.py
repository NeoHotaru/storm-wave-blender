"""Foam where nothing could be measured in run e1: 784-800 (window under water) takes the white water of 808, closed around the bow; 952-984 (fog) takes the pool of 992. fm_patch.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, shutil, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
import seacam

FN = HEAVY + "tex/fm_b.npz"
BK = HEAVY + "tex/fm_b_e1_solved.npz"
import os

if not os.path.exists(BK):
    shutil.copy(FN, BK)
z = np.load(BK)
C, B, K, J = z["C"].astype(np.float32) / 255, z["B"].astype(np.float32) / 255, z["K"].astype(np.float32) / 255, z["J"]
x0, y0, h = float(z["x0"]), float(z["y0"]), float(z["h"])
j_ = lambda f: int(np.where(J == f)[0][0])
X, Y = np.meshgrid(x0 + h * (np.arange(C.shape[1]) + 0.5), y0 + h * (np.arange(C.shape[2]) + 0.5), indexing="ij")
dr = np.load((HEAVY + "tex/drift.npz"))


def near(
    f,
):  # distance of a label point from the ship's middle line between x = 2 and the stem (metres), label = place - displacement - drift: a few metres are enough here
    S, M = seacam.ship(f)
    a, b = [(S + M @ (np.array([x, 0.0, -6.5]) - seacam.G))[:2] for x in (-4.0, 23.0)]
    u = np.array([np.interp(f, dr["J"], dr["U"][:, k, 45:80, 50:76].mean((1, 2))) for k in (0, 1)])
    P = np.stack([X - u[0], Y - u[1]], -1)
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1)


c8, b8, k8 = C[j_(808)], B[j_(808)], K[j_(808)]
for f, w in ((784, 0.62), (792, 0.45), (800, 0.18)):
    j = j_(f)
    C[j] = np.maximum(c8, w * np.clip((14.0 - near(f)) / 5.0, 0, 1))
    B[j] = np.maximum(b8, 0.5 * w * np.clip((16.0 - near(f)) / 5.0, 0, 1))
    K[j] = np.maximum(k8, np.clip((14.0 - near(f)) / 5.0, 0, 1))
c9, k9 = C[j_(992)], K[j_(992)]
for f, w in ((984, 1.0), (976, 1.0), (968, 0.97), (960, 0.9), (952, 0.8), (944, 0.55), (936, 0.3)):
    j = j_(f)
    m = np.clip((26.0 - near(f)) / 6.0, 0, 1) * w
    C[j] = np.maximum(C[j], c9 * m)
    K[j] = np.maximum(K[j], k9 * m)
q = lambda a: (np.clip(a, 0, 1) * 255).round().astype(np.uint8)
np.savez_compressed(FN, C=q(C), B=q(B), K=q(K), J=J, x0=x0, y0=y0, h=h)
print("patched")
