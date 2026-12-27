"""One try of the giant wave: pictures beside the original and sections. python giant.py '{"amp":1,"delay":12,...,"nudge":450,"push":{...}}' out.jpg [dx] [frames]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, time, numpy as np

sys.path.insert(0, (PROJ + "src"))
from view import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = json.loads(sys.argv[1])
out = sys.argv[2]
dx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
show = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [480, 495, 505, 512, 520, 527, 535, 545]
f0 = g.get("f0", 430)
F = Flip(dx, tuple(g.get("box", (-6, 68, -28, 28, -14.5, 18))), sdf=(HEAVY + "ship/sdf.npz"))
F.L.G.update({k: g[k] for k in ("amp", "delay", "narrow", "hf", "veer") if k in g})
F.push = g.get("push", F.push)
F.trim = g.get("trim", F.trim)
F.start(f0)
nu = g.get("nudge", F.nu)
F.nudge = lambda f: 2.5 * np.clip((nu - f) / 10, 0, 1)
V = Viewer(F, g.get('W', 626))
O = []
t = time.time()
sec = {}
hull = np.array([(-20, 0, 0), (0.5, 0, 0), (0.5, 0, 8.5)], float)
sd = np.load((HEAVY + "ship/sdf.npz"))
fig, ax = plt.subplots(4, 2, figsize=(24, 22))
ax = ax.ravel()
yy = (0, 8, -9)
for f in range(f0, max(show) + 1):
    if f in show:
        im = V.shot(f)
        O.append(
            pair(im, f)
            if g.get('W', 626) == 626
            else np.hstack([cv2.resize(cv2.imread(f'{PROJ}ref/f/{f + 1:04d}.png'), (im.shape[1], im.shape[0])), im])
        )
        a = ax[len(O) - 1] if len(O) <= 8 else None
        S, M = F.ship(f)
        rs = F.rs.numpy()
        if a is not None:
            X = F.on[0] + (np.arange(F.nx) + 0.5) * dx
            Z = F.on[2] + (np.arange(F.nz) + 0.5) * dx
            for y, c in zip(yy, ("b", "c", "m")):
                j = int((S[1] + y - F.on[1]) / dx)
                a.contour(X - S[0] - 18.8, Z, rs[:, j].T, [0.5], colors=c, linewidths=2 if y == 0 else 1)
            p = np.array([(x, 0, z) for x in np.linspace(-8, 26, 171) for z in np.linspace(-11, 9, 101)])
            q = np.clip(((p - sd["o"]) / float(sd["h"])).astype(int), 0, np.array(sd["d"].shape) - 1)
            d = sd["d"][q[:, 0], q[:, 1], q[:, 2]] < 0
            w = (p[d] - F.mo["G"]) @ M.T + S
            a.plot(w[:, 0] - S[0] - 18.8, w[:, 2], ".", c="gray", ms=2)
            e = V.cam(f)[0]
            a.plot(e[0] - S[0] - 18.8, e[2], "ro")
            a.set_aspect("equal")
            a.set_xlim(-8, 62)
            a.set_ylim(-10, 13)
            a.grid(True)
            a.set_title(f"{f}  blue y=0, cyan port 8, magenta starboard 9")
    F.step(0.5)
    F.step(0.5)
    F.aerate(1.0)
if len(O) % 2:
    O.append(O[-1] * 0)
cv2.imwrite(out, np.vstack([np.hstack(O[i : i + 2]) for i in range(0, len(O), 2)]), [1, 88])
plt.tight_layout()
plt.savefig(out.replace(".jpg", "_sec.png"), dpi=45)
print("time", round(time.time() - t, 1), "M", round(F.n / 1e6, 1), "volume", (F.vol[0] / F.vol[1]).round(3))
