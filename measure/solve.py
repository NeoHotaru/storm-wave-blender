"""Camera against the ship and ship against the horizon. Homographies (frame -> key 0) are pure turns of the phone: H = K R K^-1. Finds the focal length, one rotation per frame, and turns the horizon line into pitch and roll of the ship. -> ref/pose.npz
python solve.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, numpy as np

sys.path.insert(0, (PROJ + "src"))
from track import R, N
from scipy.optimize import minimize_scalar, least_squares
from scipy.spatial.transform import Rotation as Ro

z = np.load(R + "ref/track.npz")
H = z["H"].copy()
n = z["n"].copy()
e = z["e"].copy()
src = np.where(np.isfinite(H[:, 0, 0]), 1, 0)
for p in glob.glob(R + "ref/track2_*_1.npz"):
    q = np.load(p)
    for f, h, k, r in zip(q["f"], q["H"], q["n"], q["e"]):
        if k > 14 and np.isfinite(h[0, 0]) and (src[f] == 0 or k > n[f]):
            H[f], n[f], e[f], src[f] = h, k, r, 2
ok = np.isfinite(H[:, 0, 0])
print("frames with a match", ok.sum(), "first half", (ok[:560]).sum(), "second", ok[560:].sum())
C = np.array([312.5, 179.5])
K = lambda f: np.array([[f, 0, C[0]], [0, f, C[1]], [0, 0, 1.0]])


def rot(h, f):
    M = np.linalg.inv(K(f)) @ h @ K(f)
    M = M / np.cbrt(np.linalg.det(M))
    u, s, v = np.linalg.svd(M)
    return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v, M


G = np.stack(np.meshgrid(np.linspace(260, 540, 6), np.linspace(190, 340, 5)), -1).reshape(-1, 2)
G1 = np.c_[G, np.ones(len(G))]


def err(f, F):
    o = []
    for i in F:
        r, M = rot(H[i], f)
        a = G1 @ (K(f) @ r @ np.linalg.inv(K(f))).T
        b = G1 @ H[i].T
        o.append(np.linalg.norm(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:], axis=1).mean())
    return np.array(o)


F = [i for i in range(0, 546, 3) if ok[i] and n[i] > 120]
for f in (350, 400, 450, 500, 550, 600, 700, 900):
    x = err(f, F)
    print("focal", f, "mean misfit px", x.mean().round(3), "worst tenth", np.percentile(x, 90).round(3))
s = minimize_scalar(lambda f: np.mean(np.minimum(err(f, F), 3)), bounds=(300, 1400), method="bounded")
print("best focal", round(s.x, 1), "-> horizontal field", round(2 * np.degrees(np.arctan(313 / s.x)), 1), "deg, misfit", round(s.fun, 3))
np.savez(R + "ref/allH.npz", H=H, n=n, e=e, src=src)
