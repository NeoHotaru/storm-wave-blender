"""Sections through the simulated water in ship axes, with the hull and the eye. python sect.py simdir out.jpg frames [y]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
import seacam
from scipy.ndimage import map_coordinates

sd = np.load((HEAVY + "ship/sdf.npz"))
SD, SO, SH = sd["d"].astype(np.float32), sd["o"].astype(float), float(sd["h"])
d, o = sys.argv[1:3]
Y = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
R = []
k = 16
X, Z = np.meshgrid(np.arange(-4, 48, 1 / k), np.arange(16, -12, -1 / k))
H, W = X.shape
hull = map_coordinates(SD, [(X - SO[0]) / SH, (0 * X + Y - SO[1]) / SH, (Z - SO[2]) / SH], order=1, mode="nearest") < 0
for f in map(int, sys.argv[3].split(",")):
    z = np.load(f"{d}/w_{f:04d}.npz")
    eye, A, S, M = seacam.cam(f)
    P = np.stack([X, 0 * X + Y, Z], -1).reshape(-1, 3)
    Q = (P - seacam.G) @ M.T + S
    g = ((Q - z["o"]) / float(z["dx"]) - 0.5).T
    den = map_coordinates(z["den"].astype(np.float32) / 200, g, order=1, cval=0).reshape(H, W)
    air = map_coordinates(z["air"].astype(np.float32) / 255, g / 2 - 0.25, order=1, cval=0).reshape(H, W)
    im = np.full((H, W, 3), 235, np.uint8)
    w = den > 0.5
    c = np.stack([150 + 100 * air, 90 + 160 * air, 40 + 210 * air], -1)
    im[w] = c[w]
    t = (den > 0.08) & ~w
    im[t] = (255, 170, 200)
    im[hull] = (70, 70, 70)
    e = (eye - S) @ M + seacam.G
    cv2.circle(im, (int((e[0] + 4) * k), int((16 - e[2]) * k)), 5, (0, 0, 255), -1)
    if "dp" in z.files and len(z["dp"]):
        L = z["L"].astype(float)
        p = ((z["dp"] / 65535.0 * L + z["o"] - S) @ M) + seacam.G
        q = p[np.abs(p[:, 1] - Y) < 0.5]
        u, v = ((q[:, 0] + 4) * k).astype(int), ((16 - q[:, 2]) * k).astype(int)
        s = (u >= 0) & (v >= 0) & (u < W) & (v < H)
        im[v[s], u[s]] = (0, 0, 200)
    for m in range(0, 48, 5):
        cv2.line(im, ((m + 4) * k, H - 8), ((m + 4) * k, H), (0, 0, 0), 1)
    cv2.putText(im, f"{f} y={Y}", (8, 26), 0, 0.8, (0, 0, 200), 2)
    R.append(im)
R += [R[-1] * 0 + 255] * (len(R) % 2)
cv2.imwrite(o, np.vstack([np.hstack(R[i : i + 2]) for i in range(0, len(R), 2)]), [1, 88])
