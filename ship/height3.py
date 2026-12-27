"""Has the parallax test any power? (1) same misfit for impossible negative heights, (2) camera from deck + bulwark only, then slope of the platform's residual shift against the predicted parallax."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, sys

sys.path.insert(0, (PROJ + "ship"))
import height2 as H
from multiprocessing import Pool
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro


def cam_only(k):
    ok = (H.deck | H.bul) & np.isfinite(H.X[k, :, 0])
    pl = H.plat & np.isfinite(H.X[k, :, 0])
    if pl.sum() < 10 or ok.sum() < 60:
        return None
    A = np.where(H.deck[:, None], H.onz(0.0), H.Q)
    pj = lambda c, W: (lambda x: x[:, :2] / x[:, 2:] * H.F + H.C)((W - H.E0 - c[3:]) @ (Ro.from_rotvec(c[:3]).as_matrix() @ H.M0).T)
    r = least_squares(lambda c: (pj(c, A[ok]) - H.X[k, ok]).ravel(), H.INIT[k], loss="soft_l1", f_scale=0.5, x_scale=[0.01] * 3 + [0.1] * 3)
    o = []
    base = pj(r.x, H.onz(0.0)[pl])
    obs = H.X[k, pl] - base
    r0 = least_squares(lambda c: (pj(np.r_[c, 0, 0, 0], A[ok]) - H.X[k, ok]).ravel(), r.x[:3], loss="soft_l1", f_scale=0.5)
    for z in (0.7, 2.4):
        o.append((pj(r.x, H.onz(z)[pl]) - base).mean(0))
    return np.r_[obs.mean(0), o[0], o[1], r.x[3:], r.cost, r0.cost]


if __name__ == "__main__":
    fr = list(range(0, 536, 6))
    Z = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5]
    with Pool(8) as p:
        a = p.map(H.solve, [(k, z) for z in Z for k in fr], chunksize=8)
        b = p.map(cam_only, fr)
    a = np.array([o if o else [np.nan] * 8 for o in a], float).reshape(len(Z), len(fr), 8)
    g = np.isfinite(a).all((0, 2))
    print("misfit for impossible heights:", " ".join(f"{z}:{a[i][g][:, 0].sum():.0f}" for i, z in enumerate(Z)))
    b = np.array([q for q in b if q is not None])
    print(
        "frames",
        len(b),
        " std of platform shift against the deck camera px",
        b[:, :2].std(0).round(2),
        "| predicted for z .7",
        b[:, 2:4].std(0).round(2),
        "| for z 2.4",
        b[:, 4:6].std(0).round(2),
    )
    for n, i in (("z .7", 2), ("z 2.4", 4)):
        x, y = b[:, i : i + 2] - b[:, i : i + 2].mean(0), b[:, :2] - b[:, :2].mean(0)
        s = (x * y).sum() / (x * x).sum()
        print(
            f"slope observed / predicted {n}: {s:.2f}  corr u {np.corrcoef(x[:, 0], y[:, 0])[0, 1]:.2f} v {np.corrcoef(x[:, 1], y[:, 1])[0, 1]:.2f}"
        )
    print("cost with free eye", b[:, 9].sum().round(0), "with the eye fixed", b[:, 10].sum().round(0), " eye std", b[:, 6:9].std(0).round(3))
