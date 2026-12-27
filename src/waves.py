"""Long waves of motion.npz: elevation, slopes and water velocity at any world point (numpy / torch)."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np

sys.path.insert(0, (PROJ + "src"))
from respond import Sea, FPS

R = PROJ
mo = np.load(R + "ref/motion.npz")


class Long:
    def __init__(s):
        import re

        u = open(R + "measure/unify.py").read()
        na, nb = re.findall(r'Sea\(R \+ "ref/(sea_\w+\.npz)"\)', u)[:2]
        A, B = Sea(R + "ref/" + na), Sea(R + "ref/" + nb)
        s.kx = np.r_[A.kx, B.kx]
        s.ky = np.r_[A.ky, B.ky]
        s.om = np.r_[A.om, B.om]
        s.k = np.hypot(s.kx, s.ky)
        n = len(A.kx)
        XB, YB = float(mo["XB"]), float(mo["YB"])
        ph = np.r_[np.zeros(n), -B.kx * XB - B.ky * YB + B.om * 1031 / FPS]
        a = np.r_[A.a, B.a]
        s.a = a[:, 0] * np.cos(ph) + a[:, 1] * np.sin(ph), a[:, 1] * np.cos(ph) - a[:, 0] * np.sin(ph)
        s.part = np.r_[np.zeros(n, int), np.ones(n, int)]  # cos(p+ph)*a0 + sin(p+ph)*a1 = cos p (a0 c + a1 s) + sin p (a1 c - a0 s)
        s.q, s.wa, s.wb = mo["q"], mo["wa"], mo["wb"]
        s.G = dict(amp=1.0, delay=0.0, narrow=0.0, hf=1.0, veer=0.0)  # changes to the giant wave (between frames 330 and 640)
        import os, json

        g = os.environ.get("GIANT") or R + "ref/giant.json"
        if os.path.exists(g):
            s.G.update(json.load(open(g)))

    def win(s, f):
        x = np.clip((f - 330) / 90, 0, 1)
        y = np.clip((760 - f) / 80, 0, 1)
        return (x * x * (3 - 2 * x)) * (y * y * (3 - 2 * y))

    def amp(s, f):  # amplitudes with the phase shift of a delay and a veer already in them
        w = np.r_[np.interp(f, s.q, s.wa), np.interp(f, s.q, s.wb)][s.part]
        g = s.win(f) * (s.part == 0)
        th = np.arctan2(s.ky, -s.kx) + np.radians(s.G["veer"])
        fac = s.G["amp"] * np.exp(-s.G["narrow"] * th**2) * s.G["hf"] ** np.clip((s.om - 0.9) / 0.4, 0, 2)
        w = w * (1 + g * (fac - 1))
        d = s.om * s.G["delay"] * g / FPS
        c, q = np.cos(d), np.sin(d)
        a, b = s.a[0] * w, s.a[1] * w
        return a * c + b * q, b * c - a * q  # cos(p + d) a + sin(p + d) b = cos p (a c + b q) + sin p (b c - a q); later in time: p -> p + d

    def eta(s, x, y, f):
        ph = x[..., None] * s.kx + y[..., None] * s.ky - s.om * f / FPS
        A, B = s.amp(f)
        return np.cos(ph) @ A + np.sin(ph) @ B


def ship_to_world(P, f):
    i = f + 60
    g = lambda n: np.interp(f, mo["q"], mo[n])
    yw, p, r = g("yaw"), g("pitch"), g("roll")
    cy, sy, cp, sp, cr, sr = np.cos(yw), np.sin(yw), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    M = (
        np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
        @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    )
    return (np.asarray(P) - mo["G"]) @ M.T + np.array([g("X"), g("Y"), g("Z")])


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L = Long()
    F = [0, 60, 120, 180, 240, 300, 360, 420, 450, 470, 490, 505, 520, 535, 560, 600, 680, 780, 900, 980, 1031, 1080, 1140, 1200, 1250, 1300]
    fig, ax = plt.subplots(13, 2, figsize=(26, 40))
    hull = np.array(
        [
            (-55, 0, -2),
            (22.3, 0, 0),
            (24.4, 0, 1.3),
            (22.3, 0, 0),
            (15.5, 0, -10.5),
            (-55, 0, -10.5),
            (-55, 0, -2),
            (0.5, 0, 0),
            (0.5, 0, 8.5),
            (-14, 0, 8.5),
            (-14, 0, 0),
        ],
        float,
    )
    for a, f in zip(ax.ravel(), F):
        X0 = np.interp(f, mo["q"], mo["X"])
        Y0 = np.interp(f, mo["q"], mo["Y"])
        x = np.linspace(-70, 130, 800)
        for y, c in ((0, "b"), (12, "c"), (-12, "m")):
            a.plot(x, L.eta(X0 + x, Y0 + 0 * x + y, f), c, lw=1.5 if y == 0 else 0.8)
        h = ship_to_world(hull, f)
        a.plot(h[:, 0] - X0, h[:, 2], "k")
        e = ship_to_world(mo["E0"], f)
        a.plot(e[0] - X0, e[2], "ro")
        a.set_aspect("equal")
        a.set_ylim(-16, 18)
        a.grid(True)
        s = np.gradient(L.eta(X0 + x, Y0 + 0 * x, f), x)
        a.set_title(f"{f}  max slope {np.abs(s).max():.2f}")
    plt.tight_layout()
    plt.savefig(R + "qa/section.png", dpi=42)
