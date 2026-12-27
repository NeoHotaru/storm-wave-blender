"""Fits the colour of the water and of the haze to the original by the spread of brightness at each distance. python gradefit.py exrdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
from comp import *
import seamask
from scipy.optimize import minimize

ex = sys.argv[1]
F = [int(v) for v in sys.argv[2].split(",")]
B = ((12, 20), (20, 28), (28, 38), (38, 52), (52, 72), (72, 100), (100, 140), (140, 200))
U = {b: [] for b in B}
O = {b: [] for b in B}
rng = np.random.default_rng(1)
for f in F:
    C, Z, I = [t.cpu().numpy() for t in load(f"{ex}/{f:04d}.exr")]
    H, W = Z.shape
    k = W / 626
    yy, xx = np.mgrid[0:H, 0:W]
    r = Z * np.sqrt(1 + ((xx / k - 312.5) / 506.6) ** 2 + ((yy / k - 179.5) / 506.6) ** 2)
    im = lin(cv2.imread(R + f"ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float64) / 255)
    m = cv2.resize(seamask.mask(f, 6).astype(np.uint8), (W, H)) > 0
    m[int(H * 0.8) :, : int(W * 0.45)] = True
    q = (np.abs(I - 1) < 0.5) & ~m
    s = cv2.resize(cv2.GaussianBlur(C[..., :3], (0, 0), k * 0.6), (626, 360), interpolation=cv2.INTER_AREA)
    r6 = cv2.resize(r, (626, 360), interpolation=cv2.INTER_NEAREST)
    q6 = cv2.resize(q.astype(np.uint8), (626, 360), interpolation=cv2.INTER_NEAREST) > 0
    for b in B:
        w = q6 & (r6 > b[0]) & (r6 <= b[1])
        U[b].append(np.c_[s[w], r6[w]])
        O[b].append(im[w])
P = (8, 25, 50, 75, 92)
D_ = [(b, np.concatenate(U[b]), np.concatenate(O[b])) for b in B]
D_ = [
    (b, u[rng.choice(len(u), min(len(u), 5000), replace=False)], np.stack([np.percentile(o[:, c], P) for c in range(3)], 1))
    for b, u, o in D_
    if len(u) > 800
]


def model(p, u):
    g, sat, hz, L, d0, off = np.exp(p[:3]), p[3], np.exp(p[4:7]), np.exp(p[7]), p[8], p[9:12]
    c = u[:, :3]
    l = (c * [0.25, 0.6, 0.15]).sum(1, keepdims=True)
    wf = np.clip(l / 0.45, 0, 1)
    q = np.maximum(l + (c - l) * sat, 0) * g + off * 0.01
    c = q * (1 - wf) + c * wf
    T = np.exp(-np.maximum(u[:, 3:] - d0, 0) / L)
    return c * T + hz * (1 - T)


def cost(p, show=False):
    e = 0
    for b, u, o in D_:
        v = model(p, u)
        m = np.stack([np.percentile(v[:, c], P) for c in range(3)], 1)
        e += (np.log(np.maximum(m, 0.004) / o) ** 2 * np.array([1, 1.2, 1.2, 0.7, 0.4])[:, None]).sum()
        if show:
            print(b, "orig", (o[[0, 2, 4]] * 1000).round().astype(int).tolist(), "ours", (m[[0, 2, 4]] * 1000).round().astype(int).tolist())
    return e + 40 * ((p[4:7] - HZ0) ** 2).sum() + 0.02 * (p[:3] ** 2).sum() + 0.05 * (p[3] - 1) ** 2 + 0.02 * (p[9:12] ** 2).sum()


HZ0 = np.log([0.60, 0.675, 0.735])
p = np.r_[0, 0, 0, 1.2, HZ0, np.log(500), 20, 0, 0, 0]
print("start", round(cost(p), 2))
cost(p, True)
for _ in range(3):
    r = minimize(cost, p, method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4))
    p = r.x
print("fit", round(r.fun, 2))
cost(p, True)
print(
    "gain",
    np.exp(p[:3]).round(3),
    "sat",
    p[3].round(3),
    "hz",
    np.exp(p[4:7]).round(3),
    "L",
    np.exp(p[7]).round(),
    "d0",
    p[8].round(1),
    "off",
    (p[9:12] * 0.01).round(4),
)
