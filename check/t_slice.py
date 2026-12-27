"""Runs the free water without the ship and draws the section under the ship's course: python t_slice.py dx f0 f1 out.png [nudge until frame] [frames shown]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, time

sys.path.insert(0, (PROJ + "src"))
from flip import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

dx, f0, f1, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
nu = float(sys.argv[5]) if len(sys.argv) > 5 else 0
F = Flip(dx, (-6, 64, -22, 22, -14.5, 15), sdf=sys.argv[6] if len(sys.argv) > 6 else None)
F.start(f0)
F.nudge = lambda f: 2.5 * np.clip((nu - f) / 10, 0, 1)
show = np.linspace(f0 + 4, f1, 14).astype(int)
fig, ax = plt.subplots(7, 2, figsize=(26, 26))
t = time.time()
k = 0
for f in range(f0, f1 + 1):
    if f in show:
        a = ax.ravel()[k]
        k += 1
        r = F.rs.numpy() if F.stepno > 2 else None
        if r is not None:
            for y, c in ((0, "Blues"), (7, None)):
                j = int((float(F.S[1]) + y - F.on[1]) / dx)
                x = F.on[0] - float(F.S[0]) - 18.8 + dx * (np.arange(F.nx) + 0.5)
                z = F.on[2] + dx * (np.arange(F.nz) + 0.5)
                if c:
                    a.pcolormesh(x, z, r[:, j].T, cmap=c, vmin=0, vmax=1.6)
                else:
                    a.contour(x, z, r[:, j].T, [0.5], colors="m", linewidths=0.7)
            e = F.eta.numpy()
            j = int((float(F.S[1]) - F.on[1]) / dx)
            a.plot(x, e[:, j, 0], "r", lw=0.8)
            S, M = F.ship(f)
            h = (
                np.array(
                    [(-6, 0, 0), (22.3, 0, 0), (24.4, 0, 1.3), (22.3, 0, 0), (15.5, 0, -10.5), (-6, 0, -10.5), (-6, 0, 0), (0.5, 0, 0), (0.5, 0, 9)]
                )
                - F.mo["G"]
            ) @ M.T + S
            a.plot(h[:, 0] - S[0] - 18.8, h[:, 2], "k")
            a.set_aspect("equal")
            a.set_title(f"{f}  volume {F.vol[0] / F.vol[1]:.3f} bottom {F.wb:.2f} m/s")
            a.set_xlim(-6, 64)
            a.set_ylim(-14, 15)
    F.step(0.5)
    F.step(0.5)
plt.tight_layout()
plt.savefig(out, dpi=45)
print("time", round(time.time() - t, 1), "n", F.n / 1e6, "it", F.it)
