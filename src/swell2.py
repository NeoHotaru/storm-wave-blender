"""The second big wave (962-1026): in the original its crest stands up to the upper edge of the picture and hides the horizon, my long waves stay 15-60 px lower. Outline read off the original -> height added along the crest beyond the simulated box -> ref/swell2.npz. python swell2.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
FN = PROJ + "ref/swell2.npz"
U = (100, 300, 400, 500, 600)
TOP = {
    970: (10, 19, 28, 49, 68),
    978: (-5, -4, 4, 12, 27),
    984: (-5, 0, 7, 13, 28),
    990: (-5, -2, 5, 14, 29),
    996: (-6, -12, -6, 2, 18),
    1002: (-6, -12, -6, 3, 17),
    1008: (-6, -8, 0, 7, 19),
    1012: (2, 4, 12, 23, 39),
    1016: (5, 6, 15, 27, 41),
    1020: (7, 12, 23, 36, 49),
    1027: None,
}
ss = lambda a: a.clamp(0, 1) ** 2 * (3 - 2 * a.clamp(0, 1))
ds = lambda a: 6 * a.clamp(0, 1) * (1 - a.clamp(0, 1))


class Swell2:  # added height as a function of the way from the phone and the direction: zero inside the box, highest at the crest, falling behind it
    R0, B0, B1 = 74.0, 6.0, 46.0

    def __init__(s):
        from scipy.interpolate import PchipInterpolator as PI

        z = np.load(FN)
        s.F = (z["F"][0], z["F"][-1])
        s.i = {k: PI(z["F"], z[k], axis=0) for k in ("a", "rc", "az")}

    def frame(s, f, eye):
        q = float(np.clip(f, *s.F))
        D = "cuda"
        t = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
        s.e = [float(v) for v in eye[:2]]
        s.k = float(np.interp(f, [930, 962], [0, 1]))
        o = np.argsort(s.i["az"](q))
        s.az, s.a, s.rc = [t(s.i[k](q)[o]) for k in ("az", "a", "rc")]
        return s

    def tab(s, T, az):
        j = torch.searchsorted(s.az, az.contiguous()).clamp(1, len(s.az) - 1)
        w = ((az - s.az[j - 1]) / (s.az[j] - s.az[j - 1])).clamp(0, 1)
        w = w * w * (3 - 2 * w)
        return T[j - 1] * (1 - w) + T[j] * w

    def long(s, R, x, y):
        dx, dy = x - s.e[0], y - s.e[1]
        r = torch.sqrt(dx**2 + dy**2).clamp(min=1.0)
        az = torch.atan2(dy, dx)
        a, rc = s.tab(s.a, az) * s.k, s.tab(s.rc, az)
        u, v = (r - s.R0) / (rc - s.R0), (r - rc - s.B0) / s.B1
        g = ss(u) * (1 - ss(v))
        dg = ds(u) / (rc - s.R0) * (1 - ss(v)) - ss(u) * ds(v) / s.B1
        h = a * g
        q = a * dg / r
        return torch.stack([R[0] + h, R[1] + q * dx, R[2] + q * dy, R[3], R[4]])


if __name__ == "__main__":
    from mesh import *

    S = Sea(626)
    F = sorted(TOP)
    T = {k: [] for k in ("a", "rc", "az")}
    for f in F:
        eye, A, Sh, M = cam(f)
        a_, rc_, az_ = [], [], []
        for i, u in enumerate(U):
            d = np.array([(u - 312.5) / FPX, 0.0, 1.0]) @ A
            d[2] = 0
            d /= np.linalg.norm(d)
            r = torch.arange(105.0, 142.0, 0.5, device=D)
            X, Y = float(eye[0]) + r * float(d[0]), float(eye[1]) + r * float(d[1])
            z = S.long.at(X, Y, f)[0].cpu().numpy()
            r_ = r.cpu().numpy()
            P = np.stack([eye[0] + r_ * d[0], eye[1] + r_ * d[1], z], 1) - eye
            q = P @ A.T
            v = FPX * q[:, 1] / q[:, 2] + 179.5
            j = int(np.argmin(v))
            h = 0.0
            if TOP[f] is not None:
                vt = TOP[f][i]
                hs = np.linspace(-1, 25, 521)
                p = (P[j][None] + np.stack([0 * hs, 0 * hs, hs], 1)) @ A.T
                vv = FPX * p[:, 1] / p[:, 2] + 179.5
                h = max(float(np.interp(-vt, -vv, hs)), 0.0)
            a_.append(h)
            rc_.append(float(r_[j]))
            az_.append(float(np.arctan2(d[1], d[0])))
        T["a"].append([min(q, 15.0) for q in a_])
        T["rc"].append(rc_)
        T["az"].append(az_)
        print(f, "crest at m", np.round(rc_, 0), "raise by m", np.round(a_, 1))
    T = {k: np.array(v) for k, v in T.items()}
    from scipy.ndimage import gaussian_filter1d as g1

    T["rc"] = g1(g1(T["rc"], 1.0, axis=1, mode="nearest"), 1.0, axis=0, mode="nearest")
    k = np.array(F, float)
    np.savez(FN, F=k, **T)
    print("saved")
