"""Last fine fit of the gun cover (state before the wave): the solver result is 2 - 5 px off in places; a smooth displacement in the picture plane (at most 8 cm, fades out) brings creases and outlines onto the enlarged original.  python cover_warp.py   (after covers.sh)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, sys

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import geom as G
from pick import px, M0, E0

R = G.HERE + "ref/"
C = np.array(
    [  # place in the render (u, v) -> shift (du, dv), key-0 px, read from the outline overlay (ozoom.py)
        (588, 250, 0.8, 0),
        (583, 262, 2.5, 0),
        (580.5, 272, 2.5, 0),
        (581, 282, 2, 0),
        (603, 243.7, 0, 0),
        (615, 244.5, 0, -0.5),
        (627, 247.5, 0, -1.2),
        (640, 253.5, 0.7, -1.8),
        (650, 260, 1.5, -3.5),
        (660, 268, 2.5, -5),
        (667, 272.5, 2.5, -3.5),
        (673, 282, 0.5, -1),
        (674, 292, 0, 0),
        (600, 270, 1.5, 0),
        (620, 268, 0.5, -0.5),
        (642, 276, 0.5, -1),
        (617, 291, 0, 3.5),
        (600, 292, 0.5, 0.5),
        (632, 304, 0, 0),
        (577, 307, 1, 0),
        (566, 312, 1.5, 0),
        (560.5, 320, 1.5, 0),
        (559, 330, 2.8, -0.5),
        (561, 340, 3.5, -2.5),
        (566, 348, 2, -4.5),
        (575, 350, 0, -4.5),
        (590, 352.5, 0, -1.5),
        (603, 357, 0, -1),
        (585, 325, 1, -1),
        (602, 335, 2, 0),
        (598, 345, 4, -0.5),
        (567, 355, 1, 0),
        (577, 364, -0.5, -0.5),
        (590, 368.5, 0, 0),
        (601, 369.5, 0, 0),
        (592, 302, 2, -2),
        (602, 311, 1.5, -1),
        (615, 317, 0, 0.5),
        (640, 320, 0, 0),
        (660, 321, 0, -2),
        (675, 318, -1, -2.5),
        (622, 335, 0, 0),
        (640, 350, 0, 0),
        (640, 367, 0, 0),
        (655, 376, 0, 0),
        (672, 365, 0, 0),
        (676, 335, 0, 0),
        (672, 350, 0, 0),
        (600, 374, 0, 0),
        (640, 374, 0, 0),
        (620, 361, 0, 0),
    ]
)
S = 11.0
k = lambda P: np.exp(-((P[:, None] - C[None, :, :2]) ** 2).sum(2) / (2 * S * S))
W = np.linalg.solve(k(C[:, :2]) + np.eye(len(C)) * 0.12, C[:, 2:])


def warp(V):
    c = (V - E0) @ M0.T
    d = k(px(V)) @ W
    return V + (d[:, :1] * M0[0] + d[:, 1:] * M0[1]) * c[:, 2:3] / 506.612


if __name__ == "__main__":
    e = k(C[:, :2]) @ W - C[:, 2:]
    print("left over at the control points: rms", (e**2).mean().round(3) ** 0.5, "px, biggest shift", np.abs(k(C[:, :2]) @ W).max().round(2), "px")
    for n, it, z0, z1 in (
        ("cover_low_B", 7, 2.74, 9.0),
        ("cover_hood_B", 5, 3.46, 9.0),
    ):  # wet cover: the solver makes the small pleats too regular and too deep, smooth away wavelengths below ~10 cm
        q = dict(np.load(R + n + ".npz"))
        V = q.get("V_sim", q["V"])
        Q = q["Q"]
        e = np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
        e = np.vstack([e, e[:, ::-1]])
        c = np.bincount(e[:, 0], minlength=len(V))
        m = np.clip((V[:, 2] - z0) / 0.10, 0, 1) * np.clip((z1 - V[:, 2]) / 0.10, 0, 1)
        bd = np.unique(np.sort(e, 1), axis=0, return_counts=True)
        rim = np.zeros(len(V))
        rim[bd[0][bd[1] == 2].ravel()] = 1.0
        m = m * (1 - rim)
        X = V.copy()
        for _ in range(it):
            X = X + (m * 0.5)[:, None] * (
                np.stack([np.bincount(e[:, 0], X[e[:, 1], k], len(V)) for k in range(3)], 1) / np.maximum(c, 1)[:, None] - X
            )
        if (
            n == "cover_low_B"
        ):  # film files 1141 .. 1190: the front end of the ribbed platform (x = 6.30) lies free, so the washed out cover hangs from the neck rope and is drawn in at the foot of the mount, dark under its own overhang
            t = np.clip((3.34 - X[:, 2]) / 0.62, 0, 1)
            t = t * t * (3 - 2 * t)
            y = X[:, 1]
            xf = 6.300 + 0.10 * np.clip(np.abs(y + 0.08) - 0.42, 0, 1)
            d = (xf - X[:, 0]) / 0.05
            push = 0.05 * np.where(d > 30, d, np.log1p(np.exp(np.minimum(d, 30))))
            X[:, 0] += t * (
                push + np.clip(d / 4, 0, 1) * (0.020 * np.sin(y * 24.0 + 1.7 * np.sin(y * 7.0) + X[:, 2] * 3.0) + 0.010 * np.sin(y * 47.0 + 2.0))
            )
        q["V_sim"] = V
        q["V"] = X
        np.savez(R + n + ".npz", **q)
        print(
            f"{n:14s} smoothed, moved by at most {np.linalg.norm(X - V, axis=1).max() * 100:.1f} cm, mean {np.linalg.norm(X - V, axis=1).mean() * 100:.2f} cm"
        )
    for n in ("cover_low_A", "cover_hood_A", "cover_core"):
        q = dict(np.load(R + n + ".npz"))
        V = q.get("V_sim", q["V"])
        q["V_sim"] = V
        q["V"] = warp(V)
        np.savez(R + n + ".npz", **q)
        d = np.linalg.norm(q["V"] - V, axis=1)
        F = q.get("Q", q.get("F"))
        a, b = F[:, 0], F[:, 1]
        L = lambda X: np.linalg.norm(X[a] - X[b], axis=1)
        r = L(q["V"]) / np.maximum(L(V), 1e-9)
        print(f"{n:14s} moved by at most {d.max() * 100:.1f} cm, stretch 1 % .. 99 %: {np.percentile(r, 1):.3f} .. {np.percentile(r, 99):.3f}")
