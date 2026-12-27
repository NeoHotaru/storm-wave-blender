"""How fast the hull closes on the water at the water line: python slam.py simdir frames"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.path.insert(0, (PROJ + "src"))
import numpy as np, seacam
from scipy.ndimage import map_coordinates
import waves

sd = np.load((HEAVY + "ship/sdf.npz"))
SD, SO, SH = sd["d"].astype(np.float32), sd["o"].astype(float), float(sd["h"])
sdf = lambda P: map_coordinates(SD, ((P - SO) / SH).T, order=1, mode="nearest")
L = waves.Long()


def wvel(P, f):
    A, B = L.amp(f)
    ph = P[:, :1] * L.kx + P[:, 1:2] * L.ky - L.om * f / 29.921
    c, s = np.cos(ph), np.sin(ph)
    E = A * c + B * s
    e = E.sum(1)
    d = np.minimum(P[:, 2] - e, 0)[:, None]
    q = L.om * np.exp(L.k * d)
    return np.stack([(q * E * L.kx / L.k).sum(1), (q * E * L.ky / L.k).sum(1), (q * (A * s - B * c)).sum(1)], 1), e


for f in map(int, sys.argv[2].split(",")):
    z = np.load(f"{sys.argv[1]}/w_{f:04d}.npz")
    den = z["den"].astype(np.float32) / 200
    o = z["o"]
    dx = float(z["dx"])
    eye, A, S, M = seacam.cam(f)
    (S1, M1), (S0, M0) = seacam.ship(f + 0.5), seacam.ship(f - 0.5)
    Vs = (S1 - S0) * 29.92
    W = (M1 - M0) @ M.T * 29.92
    Om = np.array([W[2, 1], W[0, 2], W[1, 0]])
    vel = np.zeros((*den.shape, 3), np.float32)
    vel.reshape(-1, 3)[z["band"]] = z["vel"]
    r = []
    for side in (1, -1):
        for xs in (9, 13, 17, 20, 23):
            zz = np.arange(2.2, -9, -0.15)
            best = None
            for zq in zz:  # from the top: first height where water stands next to the hull
                ys = np.arange(0, 9, 0.1) * side
                d = sdf(np.stack([0 * ys + xs, ys, 0 * ys + zq], 1))
                i = np.where(d < 0)[0]
                if len(i) == 0:
                    continue
                y0 = ys[i[-1]]
                p = np.array([[xs, y0 + side * 0.45, zq]])
                w = (p - seacam.G) @ M.T + S
                if map_coordinates(den, ((w - o) / dx - 0.5).T, order=1)[0] > 0.5:
                    best = (p[0], w)
                    break
            if best is None:
                r.append("  --  ")
                continue
            p, w = best
            e = 0.12
            n = np.array([(sdf((p + d * e)[None]) - sdf((p - d * e)[None]))[0] for d in np.eye(3)])
            n = M @ (n / np.linalg.norm(n))
            vh = Vs + np.cross(Om, w[0] - S)
            wv, et = wvel(w, f)
            q = ((w + n * 1.0 - o) / dx - 0.5).T
            vf = np.array([map_coordinates(vel[..., k], q, order=1)[0] for k in range(3)])
            r.append(f"z{p[2]:5.1f} ue{(vh - wv[0]) @ n:5.1f}/{(vh - vf) @ n:5.1f}")
    print(f, "port x=9,13,17,20,23:", " | ".join(r[:5]), " || stbd:", " | ".join(r[5:]), flush=True)
