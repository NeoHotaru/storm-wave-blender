"""Quick coarse runs of the giant wave: front of the water over the deck and crest per frame. python tune2.py name '{json changes}' [dx]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, time, numpy as np

sys.path.insert(0, (PROJ + "src"))
import sim
from sim import *
import seacam, cv2, os

name = sys.argv[1]
ch = json.loads(sys.argv[2])
dx = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
R = PROJ
G = json.load(open(R + "ref/giant.json"))
psh = ch.pop("push", {})
G.update(ch)
G["push"] = (G["push"] | psh) if psh is not None else None
import waves

L0 = waves.Long


class L1(L0):
    def __init__(s):
        L0.__init__(s)
        s.G.update(G)


waves.Long = L1
F = Flip(dx, (-6, 70.8, -28.8, 28.8, -13.0, 20.6), sdf=(HEAVY + "ship/sdf.npz"), cap=int(23e6 * (0.3 / dx) ** 3))
F.start(435)
P = Spray(F, cap=300000)
T = {}
t0 = time.time()
pics = {}
sd = np.load((HEAVY + "ship/sdf.npz"))
from scipy.ndimage import map_coordinates

k = 10
X, Z = np.meshgrid(np.arange(-4, 48, 1 / k), np.arange(16, -10, -1 / k))
hull = (
    map_coordinates(
        sd["d"].astype(np.float32),
        [(X - sd["o"][0]) / float(sd["h"]), (0 * X - sd["o"][1]) / float(sd["h"]), (Z - sd["o"][2]) / float(sd["h"])],
        order=1,
        mode="nearest",
    )
    < 0
)
for f in range(435, 577):
    P.density(k_dens)
    if f in (490, 500, 508, 515, 521, 524, 527, 530, 533, 537, 541, 546, 551, 556, 561, 566, 572):
        den = P.den.numpy()
        eye, A, S, M = seacam.cam(f)
        o = np.array(F.on)
        i, j, kk = np.where(den > 0.5)
        Q = (np.stack([i, j, kk], 1) * dx + dx / 2 + o - S) @ M + seacam.G
        r = []
        for y0 in (-6, 0, 6):
            s = (np.abs(Q[:, 1] - y0) < 1.2) & (Q[:, 0] > 0) & (Q[:, 0] < 56)
            u = s & (Q[:, 2] > 2.5)
            m = np.where(s)[0][Q[s, 2].argmax()]
            r += [round(float(np.sort(Q[u, 0])[min(8, u.sum() - 1)]), 1) if u.any() else 99, round(float(Q[m, 0]), 1), round(float(Q[m, 2]), 1)]
        T[f] = r
        PP = np.stack([X, 0 * X, Z], -1).reshape(-1, 3)
        g = (((PP - seacam.G) @ M.T + S - o) / dx - 0.5).T
        w = map_coordinates(den, g, order=1, cval=0).reshape(X.shape)
        im = np.full((*X.shape, 3), 235, np.uint8)
        im[w > 0.5] = (170, 110, 50)
        im[hull] = (70, 70, 70)
        cv2.putText(im, f"{f}", (6, 22), 0, 0.7, (0, 0, 200), 2)
        pics[f] = im
    F.step(0.5)
    F.step(0.5)
    F.aerate(1.0, v0=0.9, v1=5.0, rate=8.0, tau=5.0)
v = list(pics.values())
v += [v[-1] * 0 + 255] * (-len(v) % 4)
cv2.imwrite(R + f"qa/t2_{name}.jpg", np.vstack([np.hstack(v[i : i + 4]) for i in range(0, len(v), 4)]), [1, 85])
print(name, ch, psh, "time", round(time.time() - t0), "bad", F.mg.bad)
print("frame  y=-6: front crest-x crest-z | y=0 | y=6")
[print(f, r) for f, r in T.items()]
