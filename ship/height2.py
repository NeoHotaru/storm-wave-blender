"""Unbiased platform height: for every assumed height z_p the camera of each frame is solved anew (6 unknowns) from tracked points on deck + bulwark + platform; the total misfit tells the true height."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
from multiprocessing import Pool

sys.path.insert(0, (PROJ + "src"))
sys.path.insert(0, (PROJ + "ship"))
import shipcam as sc, geom as G

d = np.load(sc.R + "ref/pts.npz")
P0, X = d["P0"], d["X"].astype(float)
p = np.load(sc.R + "ref/pose.npz")
pf, gun, Q = p["pf"], p["gun"], p["Q"] * 0.78
M0, E0, F, C = sc.M0, sc.E0, sc.F, sc.C
inp = lambda poly: np.array([cv2.pointPolygonTest(np.array(poly, np.float32), (float(a), float(b)), False) >= 0 for a, b in P0])
ray = np.c_[(P0 - C) / F, np.ones(len(P0))] @ M0
onz = lambda z: E0 + ray * ((z - E0[2]) / ray[:, 2])[:, None]
hatch = inp([(488, 336), (560, 338), (600, 372), (600, 440), (515, 440), (488, 380)])
posts = inp([(362, 362), (398, 322), (440, 300), (440, 372), (404, 420), (362, 440)])
plat = inp([(389, 311), (562, 320), (562, 345), (488, 340), (488, 400), (520, 432), (316, 432), (316, 379)]) & ~hatch & ~posts & ~gun
deck = (
    inp(
        [
            (303, 296),
            (330, 262),
            (352, 226),
            (386, 226),
            (425, 250),
            (455, 262),
            (478, 276),
            (505, 296),
            (505, 314),
            (395, 309),
            (318, 377),
            (300, 377),
            (270, 340),
        ]
    )
    & ~plat
    & (Q[:, 2] < 0.25)
)
bul = (Q[:, 2] >= 0.25) & ~pf & ~gun
wl = inp([(380, 250), (475, 250), (475, 308), (380, 308)])
deck &= ~wl
bul &= ~wl


def solve(args):
    k, z = args
    W = np.where(deck[:, None], onz(0.0), np.where(plat[:, None], onz(z), Q))
    ok = (deck | plat | bul) & np.isfinite(X[k, :, 0])
    if (ok & plat).sum() < 8 or (ok & deck).sum() < 8:
        return None
    A, B, pl = W[ok], X[k, ok], plat[ok]

    def f(c):
        M = Ro.from_rotvec(c[:3]).as_matrix() @ M0
        x = (A - E0 - c[3:]) @ M.T
        return ((x[:, :2] / x[:, 2:] * F + C - B) * SW[ok][:, None]).ravel()

    SW = np.where(plat, 1.5, 1.0)
    r = least_squares(f, INIT[k], loss="soft_l1", f_scale=0.5, x_scale=[0.01] * 3 + [0.1] * 3)
    e = np.hypot(*f(r.x).reshape(-1, 2).T)
    return r.cost, np.median(e[pl]), np.median(e[~pl]), *r.x[3:], pl.sum(), len(e)


INIT = p["pose"].copy()
INIT[:, 3:] *= 0.78
if __name__ == "__main__":
    fr = [k for k in range(0, 536, 6)]
    Z = [0, 0.4, 0.7, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4]
    print("points: deck", deck.sum(), "platform", plat.sum(), "bulwark", bul.sum())
    with Pool(8) as po:
        out = po.map(solve, [(k, z) for z in Z for k in fr], chunksize=8)
    out = np.array([o if o else [np.nan] * 8 for o in out], float).reshape(len(Z), len(fr), 8)
    g = np.isfinite(out).all((0, 2))
    print("frames", g.sum())
    for i, z in enumerate(Z):
        o = out[i][g]
        print(
            f"z_p {z:.1f}  cost {o[:, 0].sum():9.1f}   median err platform {np.median(o[:, 1]):.3f}  deck+bulwark {np.median(o[:, 2]):.3f} px   eye std {o[:, 3:6].std(0).round(3)} mean {o[:, 3:6].mean(0).round(3)}"
        )
