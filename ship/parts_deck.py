"""Things on the foredeck: bollards, scuttle, vents, tank pipes, hydrant, light mooring rope, deck sockets; the plain bulkhead under the bridge window."""

import numpy as np, geom as G
from lib import *

PAINT, EDGE, DARK, STEEL = 0, 1, 2, 3
UP = A(0, 0, 1)


def bollards():
    g = Geo()
    for k, b in enumerate(G.BOLLARDS):
        d = b[1] - b[0]
        l = np.linalg.norm(d)
        d = d / l
        n = A(-d[1], d[0])
        ex, ey = A(*d, 0), A(*n, 0)
        c = A(*b.mean(0), 0)
        L = l + 0.215
        E = np.array([ex, ey, UP])
        g.box(c + UP * 0.048, (L, 0.200, 0.092), E, mat=4, wear=0.3)
        g.box(c + UP * 0.097, (l - 0.17, 0.186, 0.008), E, wear=0.4)
        g.box(c + UP * 0.004, (L + 0.05, 0.255, 0.008), E, mat=4, wear=0.4)  # low bed box in deck paint, lighter top plate between the posts
        for q in b:
            o = A(*q, 0.098)
            w = 0.55
            g.lathe([(0.112, 0), (0.100, 0.012), (0.0955, 0.02), (0.0955, 0.315), (0.098, 0.322), (0.098, 0.330)], o, UP, 40, mat=7, wear=w * 0.6)
            g.lathe(
                [(0.10, 0.326), (0.123, 0.334), (0.127, 0.340), (0.127, 0.352), (0.119, 0.358), (0.02, 0.362)],
                o,
                UP,
                40,
                mat=8 if k == 3 else 5,
                wear=w,
            )
            for s in (-1, 1):
                g.cyl(
                    o + ey * s * 0.09 + UP * 0.20, o + ey * s * 0.155 + UP * 0.20, 0.014, n=10, wear=0.5, mat=7
                )  # small horns that keep the rope down
    return g


def scuttle():
    """oval escape hatch: low coaming, black rubber band, domed lid with a hand wheel recess and dogs"""
    g = Geo()
    x, y = G.SCUTTLE
    o = lambda a, b, n=9: rrect(b * 2, a * 2, a * 0.98, n)
    C = A(x, y, 0)
    ex, ey = A(0, 1, 0), A(-1, 0, 0)
    g.plate([o(0.215, 0.360)], 0.010, C + UP * 0.005, ex, ey, mat=4, wear=0.6)
    g.plate([o(0.160, 0.305)], 0.070, C + UP * 0.042, ex, ey, mat=DARK)
    g.plate([o(0.168, 0.313)], 0.016, C + UP * 0.016, ex, ey, wear=0.4)
    L = o(0.176, 0.322)
    m = len(L)
    i = np.arange(m)
    j = (i + 1) % m
    R = [(1.0, 0.078), (1.0, 0.094), (0.97, 0.100), (0.80, 0.108), (0.40, 0.112)]
    V = np.vstack([np.c_[C[0] - L[:, 1] * k, C[1] + L[:, 0] * k, np.full(m, z)] for k, z in R])
    q = np.vstack([np.c_[r * m + i, r * m + j, (r + 1) * m + j, (r + 1) * m + i] for r in range(len(R) - 1)])
    g.add(V, [q, list(i[::-1]), list(i + (len(R) - 1) * m)], mat=6, wear=0.2)
    for s_ in (-1, 1):
        g.tube(
            C
            + np.array([(0, s_ * 0.13 - 0.035, 0.104), (0, s_ * 0.13 - 0.035, 0.128), (0, s_ * 0.13 + 0.035, 0.128), (0, s_ * 0.13 + 0.035, 0.104)]),
            0.006,
            8,
            mat=STEEL,
        )
    for a in np.radians((35, 90, 145, 215, 270, 325)):
        p = C + A(0.176 * np.sin(a) * -1, 0.322 * np.cos(a), 0.060)
        d = unit(A(-np.sin(a) * 1.6, np.cos(a), 0))
        g.box(p + d * 0.012, (0.024, 0.030, 0.055), np.array([d, np.cross(UP, d), UP]), mat=STEEL)
    return g


def tank_vent(g, x, y, h, r=0.038, cap=0.078, seed=0):  # air pipe with mushroom head
    o = A(x, y, 0)
    g.lathe(
        [
            (r + 0.05, 0),
            (r + 0.05, 0.012),
            (r + 0.012, 0.016),
            (r, 0.03),
            (r, h - 0.10),
            (r + 0.012, h - 0.098),
            (r + 0.012, h - 0.07),
            (r * 0.8, h - 0.066),
            (r * 0.8, h - 0.05),
            (cap - 0.008, h - 0.052),
            (cap, h - 0.046),
            (cap, h - 0.018),
            (cap * 0.8, h - 0.004),
            (0.02, h),
        ],
        o,
        UP,
        28,
        wear=0.3,
    )
    g.lathe(
        [(cap - 0.006, h - 0.0465), (cap + 0.003, h - 0.040), (cap + 0.003, h - 0.012), (cap * 0.8, h + 0.002), (0.02, h + 0.005)], o, UP, 28, mat=5
    )
    g.lathe([(r + 0.002, h - 0.125), (r + 0.016, h - 0.120), (r + 0.016, h - 0.066), (r + 0.002, h - 0.060)], o, UP, 24, mat=DARK)
    g.bolts([o + A(np.cos(a), np.sin(a), 0) * (r + 0.034) + UP * 0.012 for a in np.linspace(0, 2 * np.pi, 7)[:-1]], UP, 0.009, 0.008, mat=STEEL)


def fittings():
    g = Geo()
    x, y, h = G.VENT_POST
    tank_vent(g, x, y, h, 0.036, 0.066)
    tank_vent(g, x, -y, h, 0.036, 0.066)
    tank_vent(g, 14.98, 3.20, 0.33, 0.028, 0.058)  # measured pair at the bulwark, a short one on port
    # deck filling pipes and flush sockets
    for px, py, r in ((17.9, 0.60, 0.07), (18.7, 0.56, 0.085), (16.1, -2.1, 0.06)):
        g.lathe([(r, 0), (r, 0.010), (r * 0.82, 0.014), (r * 0.80, 0.012), (0.012, 0.012)], A(px, py, 0), UP, 24, mat=STEEL, wear=0.5)
        g.box(A(px, py, 0.016), (r * 0.9, 0.014, 0.008), mat=STEEL)
    for px, py in (
        (12.2, 3.55),
        (12.2, 2.0),
        (12.2, 0.3),
        (12.2, -1.5),
        (12.2, -3.1),
        (15.6, 2.4),
        (15.6, -2.3),
        (17.9, 1.75),
        (17.9, -0.1),
        (20.0, 0.5),
        (20.0, -0.75),
        (9.6, 3.55),
        (9.6, 4.35),
    ):
        g.lathe([(0.052, 0), (0.052, 0.005), (0.044, 0.007), (0.042, 0.002), (0.015, -0.02)], A(px, py, 0), UP, 20, mat=4, wear=0.6)
        g.cyl(A(px - 0.042, py, 0.004), A(px + 0.042, py, 0.004), 0.0065, n=8, mat=4)
    return g


def mooring_rope():
    """heavy white line dropped in a hank beside the starboard front bollards: its line was traced in the enlarged picture (px u, v, height of the rope axis)"""
    from pick import on

    T = [
        (409, 245.6, 0.028),
        (412.5, 246.5, 0.028),
        (416, 247.6, 0.030),
        (418.6, 247.9, 0.034),
        (420.4, 247.1, 0.060),
        (422.2, 246.6, 0.085),
        (424.2, 247.4, 0.080),
        (426.4, 248.5, 0.050),
        (428.8, 248.0, 0.040),
        (431.4, 247.7, 0.034),
        (433.6, 248.9, 0.030),
        (432.9, 250.4, 0.030),
        (430.4, 250.8, 0.034),
        (428.2, 249.8, 0.085),
        (425.8, 249.9, 0.085),
        (423.4, 250.7, 0.032),
        (420.8, 250.3, 0.030),
        (418.0, 249.1, 0.030),
        (414.6, 248.0, 0.080),
        (412.4, 246.9, 0.034),
        (414.2, 246.0, 0.030),
        (417.4, 245.6, 0.030),
        (420.4, 245.9, 0.030),
        (423.0, 246.3, 0.088),
        (426.0, 246.9, 0.030),
        (429.6, 249.2, 0.092),
        (432.2, 251.0, 0.060),
        (434.0, 251.4, 0.028),
    ]
    P = np.array([on(u + (0.6 if u > 420 else 0.0), 247.9 + (v - 248.2) * 0.74, z=z) for u, v, z in T])
    g = Geo()
    g.tube(smooth_path(P, 0.020), 0.031, 12)
    return g


def gooseneck(g, x, y, z, r, seed=0):
    """air pipe bent towards aft, black mouth with a flange"""
    a = np.linspace(0, np.radians(98), 12)
    R = r * 1.35
    P = np.vstack([[(x, y, 0.0)], [(x, y, z - 0.02)], np.c_[x - R + R * np.cos(a), np.full(12, y), z + R * np.sin(a)]])
    P = np.vstack([P, P[-1] + unit(P[-1] - P[-2]) * 0.035])
    g.tube(P, r, 24, wear=0.4)
    d = unit(P[-1] - P[-2])
    g.lathe([(r * 0.86, -0.004), (r * 1.20, -0.004), (r * 1.24, 0.004), (r * 1.20, 0.018), (r * 0.88, 0.018)], P[-1], d, 28, wear=0.5)
    g.lathe([(r * 0.90, 0.0165), (r * 0.90, 0.0195)], P[-1], d, 24, mat=DARK)
    g.lathe([(r + 0.055, 0), (r + 0.055, 0.012), (r + 0.012, 0.016), (r + 0.004, 0.035)], A(x, y, 0), UP, 24, wear=0.2, mat=4)


def port_vent():
    """cowl of a fan trunk beside the railing: light rounded hood, open mouth towards the bridge; two bent air pipes and a valve further aft, a sounding pipe forward"""
    g = Geo()
    yc, w, zb, zt = 4.910, 0.194, 0.060, 0.555
    n = 40
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    sec = np.c_[np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.72, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.80]
    zc, hh = (zb + zt) / 2, (zt - zb) / 2

    def ring(x, k, kz=None, dz=0.0):
        kz = k if kz is None else kz
        return np.c_[np.full(n, x), yc - sec[:, 0] * w * k, zc + dz + sec[:, 1] * hh * kz]

    u = np.linspace(0, np.pi / 2, 9)
    S = (
        [ring(9.60 + 0.13 * np.sin(q), 0.55 + 0.45 * np.cos(q) if q < 1.57 else 0.55, 0.60 + 0.40 * np.cos(q)) for q in u[::-1]]
        + [ring(9.42, 1.0), ring(9.25, 1.0)]
        + [ring(9.215 - 0.045 * np.sin(q), 1 - 0.20 * (1 - np.cos(q)), 1 - 0.14 * (1 - np.cos(q))) for q in np.linspace(0, np.pi * 0.5, 7)]
        + [ring(9.185, 0.790, 0.85), ring(9.24, 0.785, 0.845), ring(9.50, 0.76, 0.81)]
    )
    m = len(S)
    i = np.arange(n)
    j = (i + 1) % n
    V = np.vstack(S)
    F = np.vstack([np.c_[r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i] for r in range(m - 1)])
    v = V[F]
    c = V[: n * 9].mean(0)
    ok = ((v.mean(1) - c) * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])).sum(1)[: n * 9].mean() > 0
    g.add(V, [F if ok else F[:, ::-1], list(i[::-1]) if ok else list(i), list((m - 1) * n + i) if ok else list((m - 1) * n + i[::-1])], wear=0.25)
    g.box(A(9.45, yc, 0.034), (0.44, 0.35, 0.068), wear=0.5)
    g.box(A(9.44, yc - 0.01, 0.006), (0.54, 0.42, 0.012), wear=0.3, mat=4)
    for z in (0.20, 0.32, 0.44):
        g.box(A(9.30, yc, z), (0.012, 0.295, 0.006), mat=4)
    from pick import on

    k = on(270.3, 363.4, x=9.205)
    g.cyl(k + A(0.02, 0.05, -0.01), k, 0.009, n=10, mat=DARK)
    g.lathe(
        [(0.008, -0.040), (0.016, -0.033), (0.020, -0.012), (0.021, 0.010), (0.017, 0.030), (0.007, 0.038)],
        k,
        unit(A(0.25, -0.22, 1.0)),
        16,
        mat=DARK,
    )  # black flap knob
    p, q = on(270.6, 356.4, z=0.52), on(274.6, 346.2, z=0.52)
    g.cyl(p + A(-0.10, 0.03, -0.02), q, 0.012, n=10, wear=0.3)
    g.cyl(q, A(q[0], q[1], 0.0), 0.012, n=10, wear=0.2)
    g.lathe([(0.034, 0), (0.034, 0.006), (0.016, 0.009)], A(q[0], q[1], 0), UP, 14, mat=4)  # stay rod of the flap down to the deck
    gooseneck(g, 8.80, 5.118, 0.215, 0.100)
    gooseneck(g, 8.42, 5.126, 0.222, 0.094)
    for x, h2 in ((7.55, 0.28),):
        o = A(x, 5.14, 0)
        g.lathe(
            [(0.06, 0), (0.06, 0.012), (0.032, 0.018), (0.030, h2 - 0.06), (0.045, h2 - 0.05), (0.045, h2 - 0.01), (0.014, h2), (0.012, h2 + 0.05)],
            o,
            UP,
            16,
            wear=0.5,
        )
        a = np.linspace(0, 2 * np.pi, 17)[:-1]
        g.tube(o + np.c_[0.055 * np.cos(a), 0.055 * np.sin(a), np.full(16, h2 + 0.045)], 0.008, 8, closed=True, mat=DARK)
        [
            g.cyl(
                o + A(-0.055 * np.cos(w), -0.055 * np.sin(w), h2 + 0.045),
                o + A(0.055 * np.cos(w), 0.055 * np.sin(w), h2 + 0.045),
                0.005,
                n=8,
                mat=DARK,
            )
            for w in (0.4, 1.97)
        ]
        g.cyl(o + UP * (h2 * 0.5), o + A(0.02, -0.10, h2 * 0.5), 0.026, n=12, wear=0.5)
    return g


def bulkhead():
    g = Geo()
    g.box(A(0.54, 0, 2.70), (0.02, 12.2, 5.40))
    [g.box(A(0.556, y, 3.9), (0.012, 0.05, 3.0)) for y in np.arange(-5.6, 5.7, 1.4)]
    return g


def bridge_shadow():
    g = Geo()
    g.box(A(-4.6, 0, 7.9), (8.0, 11.4, 5.0))
    g.box(A(-5.4, 0, 11.3), (5.0, 7.0, 1.9))
    g.box(A(-6.2, 0, 15.0), (0.9, 0.9, 6.0))
    return g


def build(put, K, E):
    S = ["PAINT", "EDGE", "DARK", "STEEL", "DECK", "CAP", "CLEAN", "POST"]
    put("BOLLARDS", bollards(), S + ["CAPP"], "FOREDECK", 0.003, edge=True)
    put("SCUTTLE", scuttle(), S, "FOREDECK", 0.003, edge=True)
    put("DECK_FITTINGS", fittings(), ["SHADE", *S[1:]], "FOREDECK", 0.002, edge=True)
    put("MOORING_ROPE", mooring_rope(), ["ROPE"], "FOREDECK", weighted=False)
    put("PORT_VENT", port_vent(), ["VENTP", *S[1:]], "FOREDECK", 0.003, edge=True)
    put("BULKHEAD", bulkhead(), ["PAINT"], "SUPERSTRUCTURE", 0.003)
    o = put(
        "BRIDGE_SHADOW", bridge_shadow(), ["PAINT"], "SUPERSTRUCTURE", weighted=False
    )  # the bridge above and behind the camera: never seen, but it blocks the sky from aft
    if o:
        o.visible_camera = False
