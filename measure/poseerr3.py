"""Every single frame, starting from the steady path of poseerr2.py: small search around it. poseerr3.py f0 f1 out.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize

sys.path.insert(0, (PROJ + "src"))
from poseerr2 import *


def one(q):
    f, v0 = q
    cv2.setNumThreads(1)
    P = prep(f, 3.4)
    c = lambda v: -score(P, v) + 14.0 * float(((v - v0) ** 2).sum())
    s = np.radians([[0, 0, 0], [0.7, 0, 0], [0, 0.7, 0], [0, 0, 1.0]])
    r = minimize(c, v0, method="Nelder-Mead", options=dict(initial_simplex=v0 + s, maxfev=90, xatol=4e-4, fatol=1e-5))
    return f, r.x, -c(r.x), score(P, v0)


if __name__ == "__main__":
    f0, f1 = int(sys.argv[1]), int(sys.argv[2])
    G = [np.load(q) for q in sorted(glob.glob("qa/pe2_e*.npz")) if "_e1" not in q]
    f = np.concatenate([g["f"] for g in G]).astype(float)
    r = np.concatenate([g["v"] for g in G])
    o = np.unique(f, return_index=True)[1]
    f, r = f[o], r[o]
    O_ = lambda k: os.path.exists(f"{HEAVY}r1920/e/{k:04d}.exr")
    J = [(k, np.array([np.interp(k, f, r[:, j]) for j in range(3)])) for k in range(f0, f1) if O_(k)]
    with Pool(int(os.environ.get("NP", "5"))) as p:
        R = p.map(one, J, chunksize=4)
    v = np.array([q[1] for q in R])
    k = np.array([q[0] for q in R])
    d = np.degrees(v - np.array([q[1] for q in J]))
    print(
        "moved from the path deg, median/95 %",
        np.percentile(np.abs(d), (50, 95), axis=0).round(2).tolist(),
        "frame to frame",
        np.degrees(np.abs(np.diff(v, axis=0))).mean(0).round(3),
    )
    [print(int(k[i]), np.degrees(v[i]).round(2), "path", np.degrees(J[i][1]).round(2)) for i in range(0, len(k), 6)]
    np.savez(sys.argv[3], f=k, v=v)
