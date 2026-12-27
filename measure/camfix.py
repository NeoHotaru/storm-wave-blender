"""Turn of the phone measured afterwards as a correction for seacam.cam / mesh.cam -> ref/camfix.npz (zero where nothing is to be done)
547-571: poseerr.py, frame by frame (qa/poseerr_543_569.npz)    726-1300: poseerr2.py, every fourth frame (qa/pe2_*.npz)      camfix.py [out]"""

import sys, glob, numpy as np
from scipy.ndimage import gaussian_filter1d as gf

F = np.arange(0, 1302)
D = np.zeros((len(F), 3))
v = np.load("qa/poseerr_543_569.npz")["v"]
f = v[:, 0].astype(int)
r = v[:, 1:4]
b = r[(f >= 543) & (f <= 546)].mean(0)
t = np.arange(540, 573)
d = np.array([np.zeros(3) if a <= 546 else r[f == min(a, 566)][0] - b for a in t])
p = np.concatenate([d[:1], d, d[-1:]])
d = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
d[t <= 545] = 0
D[540:572] = d[:32]
z = np.load("qa/pe3_e.npz")
q = np.load("qa/pe3_ref.npz")["v"]
f, r = z["f"].astype(float), z["v"] - np.median(
    q, 0
)  # the method itself lies about .7 deg off where the ship already fits (1090-1173, looked at closely with ovzoom.py): taken away
if 1:
    from scipy.ndimage import median_filter as mf

    r = np.stack([mf(r[:, j], 5, mode="nearest") for j in range(3)], 1)
    a = np.arange(726, 1301)
    u = np.stack([np.interp(a, f, r[:, j]) for j in range(3)], 1)
    u[a < 764] = u[(a >= 762) & (a <= 770)].mean(0)
    u = gf(u, 1.7, axis=0, mode="nearest")
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 1036
    u = u * np.clip((end - a) / 16.0, 0, 1)[:, None]
    D[726:1301] = u
np.savez(sys.argv[1] if len(sys.argv) > 1 else "ref/camfix.npz", f=F, v=D)
print("largest turn deg", np.degrees(np.abs(D)).max(0).round(2))
[
    print(int(k), np.degrees(D[k]).round(2), "px", round(float(np.hypot(*(D[k][:2] * 506.6))), 1))
    for k in list(range(545, 572, 4)) + list(range(726, 1301, 12))
]
