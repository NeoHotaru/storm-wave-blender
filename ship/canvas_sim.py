"""Loose canvas pieces lying on the winch before the wave (same solver as the gun cover).  python canvas_sim.py drum|roll|drape|sheet  -> ref/canvas_<name>.npz ;  canvas_sim.py view out.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, time, numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import cover_sim as cs

cs.O = np.array([12.90, -1.60, -0.10])
cs.N = (111, 164, 82)
cs.AX = [cs.O[i] + cs.H * np.arange(cs.N[i]) for i in range(3)]
XS, ZS = 14.10, 0.66


def world(extra=()):
    """rough winch and deck as a distance grid"""
    X, Y, Z = np.meshgrid(*cs.AX, indexing="ij")
    cyl = lambda y0, y1, r, x=XS, z=ZS: np.maximum(np.hypot(X - x, Z - z) - r, np.abs(Y - (y0 + y1) / 2) - abs(y1 - y0) / 2)
    box = lambda c, s: np.maximum(np.maximum(np.abs(X - c[0]) - s[0] / 2, np.abs(Y - c[1]) - s[1] / 2), np.abs(Z - c[2]) - s[2] / 2)
    ell = lambda c, s: (np.sqrt(((X - c[0]) / s[0]) ** 2 + ((Y - c[1]) / s[1]) ** 2 + ((Z - c[2]) / s[2]) ** 2) - 1) * min(s)
    L = [
        Z,
        cyl(1.01, 0.635, 0.345),
        cyl(1.01, 0.99, 0.40),
        cyl(0.66, 0.635, 0.40),
        cyl(0.62, 0.53, 0.385),
        cyl(0.52, 0.37, 0.30),
        cyl(1.28, 1.08, 0.19),
        cyl(0.36, 0.25, 0.10),
        cyl(-0.24, -0.60, 0.38),
        box((14.21, 0.01, 0.60), (0.80, 0.42, 0.84)),
        box((14.13, -0.08, 0.13), (0.92, 1.8, 0.13)),
        box((14.1, 0.30, 0.30), (0.62, 0.05, 0.50)),
        box((13.53, 0.66, 0.085), (0.26, 0.32, 0.17)),
        box((13.62, -0.68, 0.085), (0.24, 0.38, 0.17)),
        cyl(0.28, -0.475, 0.450, z=0.585),
        box((13.66, -0.385, 0.66), (0.17, 0.27, 0.26)),
        box((13.65, 0.41, 0.52), (0.075, 0.30, 0.68)),
        box((13.62, 0.405, 0.20), (0.10, 0.56, 0.03)),
        cyl(-0.64, -0.86, 0.15),
    ]
    return np.minimum.reduce(L + [ell(*e) for e in extra]).astype(np.float32)


def lattice(o, ex, ey, la, lb, e=0.0165):
    """flat sheet: corner o, unit axes, side lengths -> vertices, quads"""
    ex, ey = (np.asarray(q, float) / np.linalg.norm(q) for q in (ex, ey))
    a, b = int(la / e) + 1, int(lb / e) + 1
    u, v = np.meshgrid(np.linspace(0, la, a), np.linspace(0, lb, b), indexing="ij")
    V = o + u.reshape(-1, 1) * ex + v.reshape(-1, 1) * ey
    i = np.arange(a * b).reshape(a, b)
    Q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    n = np.cross(ex, ey)
    return V, Q if n[2] > 0 else Q[:, ::-1], u.ravel() / la, v.ravel() / lb


def crumple(V, u, v, amp, squeeze, seed):  # start slightly squeezed and wavy, so that surplus cloth turns into folds
    r = np.random.default_rng(seed)
    c = V.mean(0)
    W = c + (V - c) * squeeze
    h = sum(
        r.normal() / k * np.sin(2 * np.pi * (k * r.uniform(0.5, 1.2) * u * r.choice([-1, 1]) + k * r.uniform(0.5, 1.2) * v) + r.uniform(0, 6))
        for k in (1, 2, 3, 3, 4)
    )
    W[:, 2] += h * amp
    return W


def piece(name):
    t = time.time()
    f = {}
    pins = target = None
    kw = dict(g=9.81, bend=0.10, sub=9, d0=0.006, mu=0.6, tgrow=0, log=50, damp=2.0)
    if name == "drum":
        D = world([((14.08, 0.93, 1.06), (0.10, 0.08, 0.07)), ((14.34, 0.84, 1.06), (0.17, 0.14, 0.17))])
        V, Q, u, v = lattice(np.array([14.02, 0.62, 1.33]), (1, 0.03, 0.12), (-0.03, 1, 0), 0.62, 0.47)
        W = crumple(V, u, v, 0.030, [0.82, 0.90, 1], 4)
        T = 150
    if name == "roll":  # stuffed bag: the border is drawn together under it
        D = world(
            [((13.82, 1.02, 0.145), (0.165, 0.290, 0.145)), ((13.87, 1.14, 0.23), (0.10, 0.13, 0.09)), ((13.87, 0.92, 0.21), (0.09, 0.13, 0.09))]
        )
        V, Q, u, v = lattice(np.array([13.48, 0.62, 0.46]), (1, 0.04, 0), (-0.04, 1, 0), 0.70, 0.84)
        W = crumple(V, u, v, 0.012, [0.92, 0.92, 1], 9)
        T = 170
        pins = np.flatnonzero((u < 1e-6) | (u > 1 - 1e-6) | (v < 1e-6) | (v > 1 - 1e-6))
        w = V[pins] - np.array([13.80, 1.02, 0])
        a = np.arctan2(w[:, 1] / 0.30, w[:, 0] / 0.17)
        r = np.random.default_rng(3)
        target = np.c_[
            13.80 + 0.150 * np.cos(a) + r.normal(0, 0.004, len(a)), 1.02 + 0.270 * np.sin(a) + r.normal(0, 0.004, len(a)), np.full(len(a), 0.012)
        ]
    if name == "drape":  # bunched on the bearing, falls aft and runs out on the deck to starboard
        D = world()
        from lib_np import resample

        on = cs.S.pick.on
        Lb = np.array(
            [
                (13.97, 0.43, 0.90),
                on(412.3, 271, x=13.66),
                on(411.3, 277, x=13.60),
                on(410, 283.5, x=13.585),
                on(408.6, 288, x=13.575),
                on(410.3, 293.5, x=13.55),
                on(413.5, 299, z=0.03),
                on(417, 302, z=0.02),
            ]
        )
        Rb = np.array(
            [
                (13.97, 0.23, 0.94),
                on(420.8, 270.5, x=13.66),
                on(422, 276, x=13.61),
                on(423.3, 281, x=13.60),
                on(425.8, 287.5, x=13.585),
                on(430.8, 293.5, x=13.55),
                on(434.3, 299, z=0.03),
                on(434.8, 301.5, z=0.02),
            ]
        )
        la = 1.12
        na = int(la / 0.0165) + 1
        A_, B_ = resample(Lb, n=na), resample(Rb, n=na)
        now = np.linalg.norm(A_ - B_, axis=1)
        W0 = np.convolve(np.pad(np.maximum(now * 1.22, 0.24), 6, mode="edge"), np.ones(13) / 13, "valid")
        nb_ = int(W0.max() / 0.0165) + 1
        lev = np.r_[0, np.cumsum(np.linalg.norm(np.diff((A_ + B_) / 2, axis=0), axis=1))]
        ui, vi = np.meshgrid(np.arange(na), np.linspace(0, 1, nb_), indexing="ij")
        i, v = ui.ravel(), vi.ravel()
        u = i / (na - 1)
        V = np.c_[lev[i] * 1.02, (v - 0.5) * W0[i], 0 * v]
        k = np.arange(na * nb_).reshape(na, nb_)
        Q = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
        W = A_[i] * (1 - v[:, None]) + B_[i] * v[:, None]
        tn = np.gradient(A_ + B_, axis=0)[i]
        n = np.cross(tn, B_[i] - A_[i])
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
        n *= np.sign(-n[:, :1] + 1.2 * n[:, 2:] + 1e-9)
        q = 2.6
        amp = now[i] / (np.pi * q) * np.sqrt(np.clip(W0[i] / now[i] - 1, 0, 3))
        W = W + n * (0.014 + amp * (1 + np.sin(2 * np.pi * q * v + 1.6 * np.sin(4 * u) + 1.0)))[:, None]
        T = 150
        pins = np.flatnonzero((np.abs(i - int(0.06 / 0.0165)) < 1) | (((v < 1e-6) | (v > 1 - 1e-6)) & (i % 6 == 3) & (i > 8)))
        target = None
    if name == "sheet":
        D = world()
        V, Q, u, v = lattice(np.array([13.50, -0.60, 0.28]), (1, 0.25, 0.0), (-0.25, 1, 0), 0.56, 0.44)
        W = crumple(V, u, v, 0.022, [0.86, 0.84, 1], 7)
        T = 150
    c = cs.Cloth(V, Q, 2)
    c.L2 = c.L1.copy()
    c.x = cs.push_out(W, D, 0.012)
    if name == "drape":
        c.run(D, T, pins, c.x[pins].copy(), tpin=0.01, **kw)
    elif name == "roll":
        c.run(D, T, pins, target, tpin=1.0, **kw)
    else:
        c.run(D, T, **kw)
    np.savez(cs.R + f"canvas_{name}.npz", V=c.x, Q=c.Q)
    print(name, len(c.x), "verts", round(time.time() - t, 1), "s")


if __name__ == "__main__":
    if sys.argv[1] == "view":
        import cv2, cover_view as cv, compare as C

        V, T = cv.mesh([f"canvas_{n}.npz" for n in ("drum", "roll", "drape", "sheet")])
        box = (378, 246, 478, 312)
        a = cv2.cvtColor(C.ref(*box, 9, "ship_sr.png"), cv2.COLOR_BGR2GRAY)
        b = cv.key0(V, T, box, 9)
        c = cv.cam(V, T, np.array([11.6, 2.4, 2.0]), (14.0, 0.2, 0.4), 700, 900, 594)
        cv2.imwrite(
            sys.argv[2],
            np.vstack([np.hstack([a, b]), np.hstack([c, cv.cam(V, T, np.array([14.0, 0.3, 4.0]), (14.0, 0.299, 0.4), 900, 900, 594)])]),
            [1, 92],
        )
    else:
        piece(sys.argv[1])
