"""Looks at the solved points: which plane is the deck, how flat, draws top and side view coloured by picture height."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = PROJ
n = sys.argv[1]
z = np.load(R + f"ref/{n}.npz")
Q = z["Q"]
P = z["P0"]
print("points", Q.shape, "f", np.exp(z["g"][0]), "k1", z["g"][1])
print(
    "x",
    np.percentile(Q[:, 0], [1, 50, 99]).round(2),
    "y",
    np.percentile(Q[:, 1], [1, 50, 99]).round(2),
    "z",
    np.percentile(Q[:, 2], [1, 50, 99]).round(2),
)
rng = np.random.default_rng(1)
best = (0, None)
for _ in range(6000):
    a = Q[rng.choice(len(Q), 3, False)]
    nn = np.cross(a[1] - a[0], a[2] - a[0])
    l = np.linalg.norm(nn)
    if l < 1e-6:
        continue
    nn /= l
    d = np.abs((Q - a[0]) @ nn)
    c = (d < 0.08).sum()
    if c > best[0]:
        best = (c, d < 0.08)
S = Q[best[1]]
m = S.mean(0)
u, s, vt = np.linalg.svd(S - m)
nn = vt[2] * np.sign(vt[2][1])
print(
    "deck plane: points",
    best[0],
    "rms",
    ((S - m) @ nn).std().round(3),
    "normal",
    nn.round(3),
    "tilt from the camera's down axis deg",
    np.degrees(np.arccos(nn[1])).round(1),
    "eye above it",
    (m @ nn).round(2),
)
h = (m - Q) @ nn
ax = np.cross(nn, [1, 0, 0])
ax /= np.linalg.norm(ax)
ax *= np.sign(ax[2])
rt = np.cross(nn, ax)
rt *= np.sign(rt[0])
a, b = Q @ ax, Q @ rt
fig, g = plt.subplots(1, 3, figsize=(24, 9))
g[0].scatter(b, a, c=h, s=14, cmap="turbo", vmin=-1, vmax=3)
g[0].set_aspect("equal")
g[0].set_title("top, colour = height above the deck")
g[1].scatter(a, h, c=b, s=14, cmap="turbo")
g[1].set_aspect("equal")
g[1].set_title("side")
sc = g[2].scatter(P[:, 0], -P[:, 1], c=h, s=14, cmap="turbo", vmin=-1, vmax=3)
g[2].set_aspect("equal")
plt.colorbar(sc, ax=g[2])
plt.tight_layout()
plt.savefig(R + f"qa/shape_{n}.jpg", dpi=60)
