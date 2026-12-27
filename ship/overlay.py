"""Line overlay of the measured geometry on the stacked picture: python overlay.py out.jpg [u0 v0 u1 v1 scale]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
sys.path.insert(0, (PROJ + "ship"))
import shipcam as sc, geom as G

o = sys.argv[1]
u0, v0, u1, v1, s = map(float, sys.argv[2:7]) if len(sys.argv) > 6 else (225, 170, 715, 435, 3.8)
a = cv2.imread(G.ROOT + "ref/ship_sr.png")
A = np.array([[3 / s, 0, 3 * (u0 + 160) + 1], [0, 3 / s, 3 * (v0 + 60) + 1], [0, 0, 1.0]])
im = cv2.warpPerspective(a, A, (int((u1 - u0) * s), int((v1 - v0) * s)), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def L(P, c=(0, 0, 255), w=1):
    q = (sc.project(np.asarray(P, float)) - [u0, v0]) * s
    cv2.polylines(im, [np.round(q * 8).astype(np.int32).reshape(-1, 1, 2)], False, c, w, cv2.LINE_AA, 3)


Y, Gn, C, Mg = (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 255)
sb = np.linspace(0, G.STAY_S[-1], 160)
se = np.linspace(G.STAY_S[-1], G.S_PLATE, 20)
sa = np.linspace(G.S_PLATE, G.s_of_x(6.5), 60)
for m in (np.ones(3), G.M):
    L(G.rail(sb) * m)
    L(G.rail(se) * m)
    L(G.deck_edge(sb) * m, Gn)
    L(G.deck_edge(sa) * m, Gn)
    L((G.deck_edge(sa) + [0, 0, 0.95]) * m, Gn)
    for t, b, p in zip(G.STAY_T, G.STAY_B, G.STAY_P):
        L(np.array([t, b, p]) * m, C)
    L(np.array([G.RAIL_END, G.PLATE_OUT, G.PLATE_IN, G.RAIL_END + [0, -0.16, 0]]) * m, Y)
    for h, d in G.STRINGER:
        P = G.plating(sb, h * np.ones(len(sb)))
        Q = G.rail(sb) - G.deck_edge(sb)
        n = np.c_[G.normal_in(sb), np.zeros(len(sb))]
        q = Q / np.linalg.norm(Q, axis=1)[:, None]
        n = n - q * (n * q).sum(1)[:, None]
        n /= np.linalg.norm(n, axis=1)[:, None]
        L(P * m, Mg)
        L((P + n * d) * m, Mg)
p = np.c_[np.vstack([G.PLATFORM, G.PLATFORM[:1]]), np.full(len(G.PLATFORM) + 1, G.TOP_Z)]
L(p)
th = np.linspace(np.radians(46), G.ARC_END, 60)
arc = lambda r, t: np.c_[G.GUN_AXIS[0] + r * np.cos(t), G.GUN_AXIS[1] + r * np.sin(t), np.full(len(t), G.FLOOR_Z)]
L(arc(G.ARC_R, th), Y)
L(arc(np.linspace(0.6, G.ARC_R, 9), np.full(9, G.ARC_END)), Y)
box = lambda x0, x1, y0, y1, z: np.array([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z), (x0, y0, z)])
L(box(*G.HATCH), Gn)
L(box(*G.HATCH[:4], G.FLOOR_Z), Gn)
L(box(*G.SLAB), C)
for k, (a_, b_) in G.POSTS.items():
    L([(*a_, G.FLOOR_Z), (*b_, G.FLOOR_Z + G.POST_H)], Mg)
for z in np.arange(2.33, 0.2, -0.35):
    L([(G.LADDER[0] - 0.2, G.LADDER[1], z), (G.LADDER[0] + 0.2, G.LADDER[1], z)], Mg)
c = np.linspace(0, 2 * np.pi, 40)
ring = lambda x, y, z, r: np.c_[x + r * np.cos(c), y + r * np.sin(c), np.full(40, z)]
L(ring(*G.CIRCLE[:2], 0, G.CIRCLE[2]), Gn)
for b in G.BOLLARDS:
    for x, y in b:
        L(ring(x, y, 0.45, 0.14))
        L(ring(x, y, 0.1, 0.11))
        L([(x, y, 0.1), (x, y, 0.45)])
L([G.TRUNNION, G.TRUNNION + G.BARREL_L * np.array([np.cos(np.radians(G.BARREL_A)), 0, np.sin(np.radians(G.BARREL_A))])], Y)
cv2.imwrite(o, im, [1, 94])
