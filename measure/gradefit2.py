"""Fits water colour to the original with mirror light and light from inside taken apart. python gradefit2.py exrdir calmframes waveframes"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
from comp import *
import comp, seamask
from scipy.optimize import minimize

ex = sys.argv[1]
FA, FB = [[int(v) for v in a.split(",")] for a in sys.argv[2:4]]
B = ((12, 20), (20, 28), (28, 38), (38, 52), (52, 72), (72, 100), (100, 140), (140, 200))
rng = np.random.default_rng(1)
KF = np.array([0.50, 0.53, 0.555])
DD = []


def passes(fn):
    f = OpenEXR.File(fn)
    g = {}
    [g.update({k: v.pixels.astype(np.float32) for k, v in p.channels.items()}) for p in f.parts]
    return g["ViewLayer.Combined"], g["ViewLayer.Emission"], g["ViewLayer.fo.X"], g["ViewLayer.Depth.Z"], g["ViewLayer.Object Index.X"]


for grp, FF in (("sea", FA), ("wave", FB)):
    U = {b: [] for b in B}
    O = {b: [] for b in B}
    for f in FF:
        C, E, w, Z, I = passes(f"{ex}/{f:04d}.exr")
        H, W = Z.shape
        k = W / 626
        yy, xx = np.mgrid[0:H, 0:W]
        r = Z * np.sqrt(1 + ((xx / k - 312.5) / 506.6) ** 2 + ((yy / k - 179.5) / 506.6) ** 2)
        im = lin(cv2.imread(R + f"ref/f/{f+1:04d}.png")[..., ::-1].astype(np.float64) / 255)
        m = cv2.resize(seamask.mask(f, 6).astype(np.uint8), (W, H)) > 0
        if grp == "sea":
            m[int(H * 0.8) :, : int(W * 0.45)] = True
        else:
            m[: int(H * 0.40)] = True
            m[:, int(W * 0.62) : int(W * 0.76)] |= f == 484
        q = (np.abs(I - 1) < 0.5) & ~m
        G = np.clip(C[..., :3] - E - w[..., None] * KF, 0, 9)
        rs = lambda a: cv2.resize(cv2.GaussianBlur(a, (0, 0), k * 0.6), (626, 360), interpolation=cv2.INTER_AREA)
        s = np.concatenate(
            [rs(C[..., :3]), rs(E), rs(G), rs(w)[..., None], cv2.resize(r, (626, 360), interpolation=cv2.INTER_NEAREST)[..., None]], -1
        )
        q6 = cv2.resize(q.astype(np.uint8), (626, 360), interpolation=cv2.INTER_NEAREST) > 0
        for b in B:
            v = q6 & (s[..., 10] > b[0]) & (s[..., 10] <= b[1])
            U[b].append(s[v])
            O[b].append(im[v])
    for b in B:
        u, o = np.concatenate(U[b]), np.concatenate(O[b])
        if len(u) > 800:
            P = (8, 25, 50, 75, 92)
            DD.append((grp, b, u[rng.choice(len(u), min(len(u), 5000), replace=False)], np.stack([np.percentile(o[:, c], P) for c in range(3)], 1)))


def model(p, u):
    gE, gG, off, hz, L, d0 = np.exp(p[:3]), np.exp(p[3:6]), p[6:9] * 0.01, np.exp(p[9:12]), np.exp(p[12]), p[13]
    c = u[:, :3] + u[:, 3:6] * (gE - 1) + u[:, 6:9] * (gG - 1) + off * (1 - u[:, 9:10])
    T = np.exp(-np.maximum(u[:, 10:] - d0, 0) / L)
    return np.maximum(c, 0.001) * T + hz * (1 - T)


def cost(p, show=False):
    e = 0
    for g, b, u, o in DD:
        v = model(p, u)
        m = np.stack([np.percentile(v[:, c], P) for c in range(3)], 1)
        e += (np.log(np.maximum(m, 0.004) / o) ** 2 * np.array([1, 1.2, 1.2, 0.7, 0.3])[:, None]).sum()
        if show:
            print(
                g,
                b,
                "orig",
                (o * 1000).round().astype(int).tolist(),
                "ours",
                (m * 1000).round().astype(int).tolist(),
                "| E",
                (u[:, 3:6].mean(0) * 1e3).round(1),
                "G",
                (u[:, 6:9].mean(0) * 1e3).round(1),
                "w",
                u[:, 9].mean().round(3),
            )
    return e + 40 * ((p[9:12] - HZ0) ** 2).sum() + 0.02 * (p[:6] ** 2).sum() + 0.05 * (p[6:9] ** 2).sum()


HZ0 = np.log([0.60, 0.675, 0.735])
p = np.r_[0, 0, 0, 0, 0, 0, 0, 0, 0, HZ0, np.log(408), 36]
print("start", round(cost(p), 2))
cost(p, True)
for _ in range(3):
    r = minimize(cost, p, method="Powell", options=dict(maxiter=4000, xtol=1e-3, ftol=1e-4))
    p = r.x
print("fit", round(r.fun, 2))
cost(p, True)
print(
    "gE",
    np.exp(p[:3]).round(3),
    "gG",
    np.exp(p[3:6]).round(3),
    "off",
    (p[6:9] * 0.01).round(4),
    "hz",
    np.exp(p[9:12]).round(3),
    "L",
    np.exp(p[12]).round(),
    "d0",
    p[13].round(1),
)
