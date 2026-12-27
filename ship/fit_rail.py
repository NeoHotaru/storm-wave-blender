"""Trace the bright top rail and the end plates in the stacked picture, then solve the symmetric 3D rail curve (x, y, z along s). -> ref/rail.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator, CubicSpline

R = PROJ
sys.path.insert(0, R + "src")
import shipcam as sc

J = json.load(open(R + "ref/ship_points.json"))
T = np.array(J["frames_top_on_rail_port"])
B = np.array(J["frames_foot_on_deck_port"])
img = cv2.imread(R + "ref/ship_sr_soft.png").astype(np.float32).mean(2)


def samp(uv):
    uv = np.atleast_2d(uv).astype(np.float32)
    return cv2.remap(img, (3 * (uv[:, 0] + 160) + 1)[None], (3 * (uv[:, 1] + 60) + 1)[None], cv2.INTER_CUBIC)[0]


def trace(poly, n, w=5):  # brightest ridge near a polyline (key-0 px)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(poly, axis=0).T))]
    s = np.linspace(d[0] + 2, d[-1] - 2, n)
    P = np.c_[np.interp(s, d, poly[:, 0]), np.interp(s, d, poly[:, 1])]
    for it in range(4):
        t = np.gradient(P, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        nn = np.c_[-t[:, 1], t[:, 0]]
        o = np.linspace(-w, w, 81)
        V = np.array([samp(p + o[:, None] * q) for p, q in zip(P, nn)])
        V = cv2.GaussianBlur(V, (1, 0) if False else (0, 0), 1.2)
        V = V - np.linspace(0, 0, 81)
        k = V.argmax(1)
        k = np.clip(k, 1, 79)
        a, b, c = V[np.arange(n), k - 1], V[np.arange(n), k], V[np.arange(n), k + 1]
        off = o[k] + (a - c) / (2 * (a - 2 * b + c) - 1e-9) * (o[1] - o[0])
        off = cv2.GaussianBlur(off[None].astype(np.float32), (0, 0), 1.5)[0]
        P = P + nn * off[:, None]
        w = max(1.6, w * 0.5)
    return P


m = np.array([1, -1, 1.0])
C = np.array([[24.3, 0, 1.29]])
Lp = sc.project(np.vstack([T, C]))
Ls = sc.project(np.vstack([C, (T * m)[::-1]]))
full = np.vstack([Lp, Ls[1:]])
full[:, 1] -= 0.8
P = trace(full, 150, 4.0)
# unknown: rail as spline of s in [0, 1] from the tip (y = 0) to the aft end
ks = np.array([0, 0.04, 0.09, 0.15, 0.24, 0.36, 0.5, 0.65, 0.82, 1.0])
T2 = np.vstack([C, T[::-1]])
d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T2, axis=0), axis=1))]
d /= d[-1]
x0 = np.c_[[np.interp(ks, d, T2[:, k]) for k in range(3)]].T


def curve(p, s):
    p = p.reshape(-1, 3)
    q = p.copy()
    q[0, 1] = 0
    f = CubicSpline(ks, q, bc_type=(((1, np.array([0.0, np.linalg.norm(q[1] - q[0]) / ks[1], 0.0]))), (2, np.zeros(3))))
    return f(s)


ss = np.linspace(0, 1, 400)


def res(p):
    c = curve(p, ss)
    a = sc.project(c)
    b = sc.project(c * m)
    L = np.vstack([a[::-1], b[1:]])
    r = []
    for q in P:
        k = np.clip(((L - q) ** 2).sum(1).argmin(), 1, len(L) - 2)
        t = L[k + 1] - L[k - 1]
        t /= np.linalg.norm(t)
        e = q - L[k]
        r.append(e[0] * -t[1] + e[1] * t[0])
    return np.r_[np.array(r) * 3, (p.reshape(-1, 3) - x0).ravel() * 0.35, np.diff(p.reshape(-1, 3)[:, 2], 2) * 6]


o = least_squares(res, x0.ravel(), loss="soft_l1")
c = curve(o.x, np.linspace(0, 1, 60))
r = res(o.x)[: len(P)] / 3
print("trace residual px: rms", np.sqrt((r**2).mean()).round(3), "max", np.abs(r).max().round(2))
print(np.round(curve(o.x, ks), 3))
print("start of the traced line", P[0].round(1), "end", P[-1].round(1))
np.savez(R + "ship/ref/rail.npz", k=ks, p=o.x.reshape(-1, 3), trace=P)
vis = cv2.imread(R + "ref/ship_sr.png")
for q in P:
    cv2.circle(vis, (int(3 * (q[0] + 160) + 1), int(3 * (q[1] + 60) + 1)), 1, (0, 255, 255), -1)
for s_ in (1, -1):
    L = sc.project(curve(o.x, ss) * np.array([1, s_, 1]))
    cv2.polylines(vis, [np.round(3 * (L + [160, 60]) + 1).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255), 1, cv2.LINE_AA)
cv2.imwrite(R + "ship/ref/rail.jpg", vis[700:1010, 1310:2170], [1, 95])
