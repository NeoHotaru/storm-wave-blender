"""Pitch and roll of the ship = horizon line in the picture seen through the solved pose of the phone. -> ref/ship_raw.npz, qa/motion.png"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Ro

R = PROJ
p = np.load(R + "ref/pose.npz")
h = np.load(R + "ref/horizon.npz")
pose, M0, f = p["pose"], p["M0"], float(p["f"])
print({k: h[k].shape for k in h.files})
b, c, good = h["b"], h["c"], h["good"]
hf = h["f"]
import sys, os

OFF = float(os.environ.get('OFF', '-2'))
C = np.array([312.5, 179.5])
N = 1301
pit = np.full(N, np.nan)
rol = pit.copy()
w = np.zeros(N)
cam = np.full((N, 3), np.nan)
for i, k in enumerate(hf):
    if not np.isfinite(pose[k, 0]):
        continue
    M = Ro.from_rotvec(pose[k, :3]).as_matrix() @ M0
    y = c[i] + OFF
    d1 = np.array([(100 - C[0]) / f, (y + b[i] * (100 - 313) - C[1]) / f, 1])
    d2 = np.array([(520 - C[0]) / f, (y + b[i] * (520 - 313) - C[1]) / f, 1])
    n = np.cross(d1, d2)
    n /= np.linalg.norm(n)
    up = n @ M
    up *= np.sign(up[2])
    pit[k] = np.degrees(np.arcsin(up[0]))
    rol[k] = np.degrees(np.arctan2(up[1], up[2]))
    w[k] = good[i]
    cam[k] = pose[k, 3:]
# FIXED 25 Dec 15:00: the sign used to be turned round (bow down counted as bow up)
np.savez(R + "ref/ship_raw.npz", pit=pit, rol=rol, w=w, b=b, c=c, hf=hf)
fig, a = plt.subplots(4, 1, figsize=(24, 20))
t = np.arange(N)
a[0].plot(t, pit, ".", ms=4)
a[0].set_title("pitch deg (+ = bow up)")
a[1].plot(t, rol, ".", ms=4)
a[1].set_title("roll deg (+ = port side up?)")
a[2].plot(hf, c + OFF, ".", ms=3)
a[2].set_title("row of the horizon in the picture")
cc = p["pose"]
[a[3].plot(t, cc[:, 3 + j], ".", ms=3, label="xyz"[j]) for j in range(3)]
a[3].legend()
a[3].set_title("place of the phone, m from its mean")
for x in a:
    x.grid(True)
    x.set_xlim(0, 1300)
    x.set_xticks(range(0, 1301, 50))
plt.tight_layout()
plt.savefig(R + "qa/motion.png", dpi=55)
d = np.diff(pit)
print("noise frame to frame deg", np.nanstd(d[:545]).round(3), "row noise px", np.nanstd(np.diff(c)).round(2))
print(np.c_[t, pit.round(2), rol.round(2)][0:547:20])
