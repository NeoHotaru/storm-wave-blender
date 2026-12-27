"""Deck house under the gun: walls, floor with the hazard line, black coaming, railing with slack wires, ladder, box hatch, ribbed gun platform. True size, floor at z = 2.32."""

import numpy as np, geom as G
from lib import *

PAINT, EDGE, DARK, STEEL, LID, BLK = 0, 1, 2, 3, 4, 5
UP = A(0, 0, 1)
FZ, TZ = G.FLOOR_Z, G.TOP_Z
PF = G.PLATFORM
Z = lambda p, z: A(p[0], p[1], z)
from pick import on as _on0

SCUP = tuple(float(q) for q in _on0(391.5, 317.6, z=G.FLOOR_Z)[:2])  # scupper in the port corner


def house():
    g = Geo()
    p = PF
    n = len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        if a[0] < 0.6 and b[0] < 0.6:
            continue
        k = max(2, int(np.hypot(*(b - a)) / 0.12))
        w = np.linspace(0, 1, k + 1)[:, None]
        q = a + (b - a) * w
        zz = np.linspace(-0.02, TZ - 0.012, 21)
        V = np.vstack([np.c_[q, np.full(k + 1, z)] for z in zz])
        j = np.arange(k)
        F = np.vstack([np.c_[r * (k + 1) + j, r * (k + 1) + j + 1, (r + 1) * (k + 1) + j + 1, (r + 1) * (k + 1) + j] for r in range(20)])
        g.add(
            V,
            F[:, ::-1] if np.cross(np.r_[b - a, 0], UP) @ np.r_[(a + b) / 2 - [4.0, 0.0], 0] < 0 else F,
            wear=np.clip(1 - V[:, 2] / 0.35, 0, 1) * 0.6,
        )
        t = unit(np.r_[b - a, 0])
        o = np.cross(t, UP)
        o = o if o @ np.r_[(a + b) / 2 - [4.0, 0.0], 0] > 0 else -o
        g.box(Z((a + b) / 2, 0.035) + o * 0.006, (np.hypot(*(b - a)), 0.012, 0.07), np.array([t, o, np.cross(t, o)]), wear=0.8)  # foot plate
    x = np.interp(1.9, [-2.855, 2.855], [PF[7][0], PF[0][0]])
    c = A(x, 1.75, 1.02)
    ey = A(0, 1, 0)
    g.plate([rrect(0.80, 1.66, 0.16, 7), rrect(0.66, 1.52, 0.12, 7)], 0.05, c + A(0.022, 0, 0), ey, UP, wear=0.6)
    g.plate([rrect(0.72, 1.58, 0.14, 7)], 0.035, c + A(0.045, 0, 0), ey, UP, wear=0.4)  # watertight door in the front
    for s in (-1, 1):
        for zz in (-0.55, 0.0, 0.55):
            g.box(c + A(0.075, s * 0.33, zz), (0.03, 0.10, 0.035), wear=0.8, mat=STEEL if s > 0 else PAINT)
    g.tube(
        smooth_path([c + A(0.055, 0.16, -0.12), c + A(0.11, 0.16, -0.10), c + A(0.11, 0.16, 0.10), c + A(0.055, 0.16, 0.12)], 0.03),
        0.010,
        8,
        mat=STEEL,
    )
    for y, zz in ((-0.9, 1.55), (-1.7, 1.55)):
        g.plate([rrect(0.42, 0.34, 0.04)], 0.05, A(np.interp(y, [-2.855, 2.855], [PF[7][0], PF[0][0]]) + 0.02, y, zz), ey, UP, wear=0.5)
        [
            g.box(A(np.interp(y, [-2.855, 2.855], [PF[7][0], PF[0][0]]) + 0.052, y, zz + dz), (0.02, 0.34, 0.012), wear=0.4)
            for dz in np.arange(-0.12, 0.13, 0.04)
        ]  # louvres
    P = [A(7.86, 2.45, 0.02), A(7.87, 2.45, 1.2), A(7.87, 2.45, 2.18), A(7.86, 2.30, 2.24), A(7.80, -2.4, 2.24)]
    g.tube(smooth_path(P, 0.10), 0.021, 10, wear=0.3)
    return g


def floor():
    p = PF.copy()
    c = p.mean(0)
    q = c + (p - c) * 0.9985
    q[:, 0] = np.maximum(q[:, 0], 0.56)
    X = []
    for x0, x1, d in ((0.7, 3.4, 0.22), (3.4, 7.9, 0.055)):
        x, y = np.meshgrid(np.arange(x0, x1, d), np.arange(-4.3, 4.35, d))
        x = x + (np.arange(x.shape[0])[:, None] % 2) * d / 2
        X.append(np.c_[x.ravel(), y.ravel()])
    e = resample(np.vstack([q, q[:1]]), 0.055)[:-1]
    v, T = cdt_sheet(e, [circle(0.036, 14, SCUP)], np.vstack(X), 0.018)
    return Geo().add(np.c_[v, np.full(len(v), FZ)], T)


def coaming():
    g = Geo()
    n = len(PF)
    r = np.random.default_rng(3)
    cut = [PF[2] + [0, 0]]
    for i in (7, 0, 1, 2, 4, 5, 6):  # front, 45 degree port, port side, starboard side, 45 degree starboard
        a, b = PF[i], PF[(i + 1) % n]
        t = unit(np.r_[b - a, 0])
        o = np.cross(t, UP)
        o = o if o @ np.r_[(a + b) / 2 - [4.0, 0.0], 0] > 0 else -o
        L = np.hypot(*(b - a))
        m = max(2, int(L / 0.10))
        s = np.linspace(0, 1, m + 1)
        P = Z(a, 0) + np.outer(s * L, t)
        P[:, 2] += r.normal(0, 0.0012, m + 1)
        black = i in (7, 0, 6)
        Y = np.tile(UP, (m + 1, 1))
        X = np.tile(o, (m + 1, 1))
        g.sweep(P, X, Y, [(-0.010, FZ - 0.01), (0.002, FZ - 0.01), (0.002, TZ), (-0.010, TZ)], wear=0.6)  # upright plate
        if black:
            g.sweep(P - o * 0.0125, X, Y, [(-0.002, FZ + 0.016), (0.002, FZ + 0.016), (0.002, TZ - 0.003), (-0.002, TZ - 0.003)], mat=DARK)
            g.sweep(P - o * 0.0125, X, Y, [(-0.004, FZ - 0.002), (0.004, FZ - 0.002), (0.004, FZ + 0.016), (-0.004, FZ + 0.016)], mat=6)
        w = 0.003
        g.sweep(
            P - o * 0.004,
            X,
            Y,
            [(-w - 0.003, TZ - 0.002), (w + 0.003, TZ - 0.002), (w + 0.003, TZ + 0.006), (-w - 0.003, TZ + 0.006)],
            wear=0.5 if black else 0.0,
            mat=7 if black else PAINT,
        )  # bright flat bar on top
    c = A(*SCUP, FZ)
    g.lathe([(0.046, 0.001), (0.046, 0.004), (0.037, 0.004), (0.036, -0.05)], c, UP, 20, mat=6, wear=0.2)
    g.lathe([(0.036, -0.06), (0.036, -0.05)], c, UP, 14, mat=DARK)
    return g


RP = {k: (A(*a, FZ), A(*b, FZ + G.POST_H)) for k, (a, b) in G.POSTS.items()}
RP["P0"] = (A(4.44, 4.03, FZ), A(4.41, 4.05, FZ + 0.80))
RP["P6"] = (A(7.24, -0.42, FZ), A(7.25, -0.42, FZ + 0.98))
RP["P8"] = (A(6.25, -2.72, FZ), A(6.22, -2.74, FZ + 0.97))
RP["P9"] = (A(5.45, -3.32, FZ), A(5.47, -3.34, FZ + 0.98))
RP["P10"] = (A(4.6, -3.93, FZ), A(4.6, -3.96, FZ + 0.98))
HZ = {"P1": (0.76, 0.49), "P2": (0.71, 0.355), "P3": (0.73, 0.375), "P4": (0.65, 0.325), "P5": (0.655, 0.33)}
from pick import on as _on

EYE1 = _on(373.6, 419.5, z=2.362) * A(1, 1, 0) + UP * FZ


def posts():
    g = Geo()
    for k, (a, b) in RP.items():
        d = unit(b - a)
        g.cyl(a, b, 0.0185, n=14, wear=0.35)
        g.lathe([(0.0185, 0), (0.021, 0.003), (0.021, 0.014), (0.010, 0.021)], b, d, 14, wear=0.3)
        g.lathe([(0.034, 0), (0.034, 0.008), (0.025, 0.011), (0.024, 0.022), (0.019, 0.026)], a, UP, 16, mat=6, wear=0.3)
        L = np.linalg.norm(b - a)
        for h in (*HZ.get(k, (0.68, 0.345)), 0.965):
            q = a + d * h * L / 0.98
            e = np.linspace(0, 2 * np.pi, 11)[:-1]
            g.lathe([(0.0225, -0.012), (0.0225, 0.012)], q, d, 14, wear=0.3)
            g.tube(q + np.c_[0.018 * np.cos(e) + 0.036, 0 * e, 0.018 * np.sin(e)], 0.0042, 6, closed=True, mat=STEEL)
    c = EYE1
    e = np.linspace(0, 2 * np.pi, 15)[:-1]
    g.tube(c + np.c_[0 * e, 0.036 * np.cos(e), 0.036 * np.sin(e) + 0.044], 0.0095, 8, closed=True, mat=LID, wear=0.0)
    g.box(c + UP * 0.006, (0.13, 0.10, 0.012), mat=LID)
    for x, y in ((4.2, 1.2), (6.9, -2.2), (3.9, 3.4)):
        c = A(x, y, FZ)
        g.lathe([(0.055, 0), (0.055, 0.006), (0.046, 0.008), (0.044, 0.003), (0.015, -0.02)], c, UP, 18, mat=6, wear=0.4)
        g.cyl(c + A(-0.04, 0, 0.004), c + A(0.04, 0, 0.004), 0.006, n=8, mat=STEEL)
    return g


def wires(broken=False):
    g = Geo()
    r = 0.0095
    top = lambda k: RP[k][0] + (RP[k][1] - RP[k][0]) * 1.022 + UP * 0.004
    at = lambda k, i: RP[k][0] + (RP[k][1] - RP[k][0]) * (HZ.get(k, (0.68, 0.345))[i] / 0.98)
    S = [
        ("P0", "P1", 0.0),
        ("P1", "P2", 0.050),
        ("P2", "P3", 0.038),
        ("P3", "P4", 0.10),
        ("P4", "P5", 0.115),
        ("P5", "P6", 0.07),
        ("P8", "P9", 0.05),
        ("P9", "P10", 0.05),
    ]
    for a, b, d in S:
        if broken and (a, b) == (
            "P4",
            "P5",
        ):  # the wave tore this wire off: it hangs from the post over the edge, path measured in files 1190, 1206, 1228
            p = top("P4")
            w = smooth_path(
                [
                    p,
                    *(
                        p
                        + np.array(
                            [
                                (-0.004, -0.049, -0.009),
                                (-0.008, -0.105, -0.077),
                                (-0.012, -0.158, -0.198),
                                (-0.016, -0.194, -0.334),
                                (-0.022, -0.224, -0.516),
                                (-0.026, -0.256, -0.674),
                                (-0.030, -0.325, -0.876),
                            ]
                        )
                    ),
                ],
                0.025,
            )
            g.tube(w, r, 8)
            e, d_ = w[-1], unit(w[-1] - w[-4])
            g.cyl(e - d_ * 0.055, e, 0.0135, n=12)
            k = np.linspace(0, 2 * np.pi, 15)[:-1]
            s_ = unit(np.cross(d_, A(1, 0, 0)))
            g.tube(e + d_ * 0.022 + np.outer(np.cos(k) * 0.024, d_) + np.outer(np.sin(k) * 0.016, s_), 0.0048, 6, closed=True)
        else:
            g.tube(sag(top(a), top(b), d, 26), r, 7)
        for i, q in ((0, 0.35), (1, 0.25)):
            if (a, b, i) == ("P1", "P2", 1):
                continue
            g.tube(sag(at(a, i), at(b, i), max(d * q, 0.012) + (0.033 if broken and i == 0 and (a, b) == ("P4", "P5") else 0.0), 18), r, 7)
    from pick import on

    p = on(376, 407, z=2.44)
    g.tube(smooth_path([at("P2", 1), at("P2", 1) * 0.5 + p * 0.5 - UP * 0.010, p], 0.05), r, 7)
    e = EYE1 + UP * 0.078
    g.tube(sag(p, e, 0.004, 6), r, 7)
    d = unit(p - e)
    g.cyl(p - d * 0.035, p + d * 0.035, 0.013, n=10)
    g.lathe([(0.006, -0.045), (0.010, -0.040), (0.010, -0.036)], p, d, 10)  # low wire runs down to the pad eye, turnbuckle at its end
    return g


def hatch():
    g = Geo()
    x0, x1, y0, y1, z = G.HATCH0
    zp = lambda q: float(G.EYE[2] - (G.EYE[2] - q) / G.HATCH_K)
    c = A((x0 + x1) / 2, (y0 + y1) / 2, 0)
    w, h = x1 - x0, y1 - y0
    ex, ey = A(1, 0, 0), A(0, 1, 0)
    b = rrect(w - 0.055, h - 0.055, 0.035, 4)
    n = len(b)
    i = np.arange(n)
    j = (i + 1) % n
    zz = [zp(FZ - 0.01), zp(FZ + 0.02), z - 0.16, z - 0.070]
    V = np.vstack([np.c_[b + c[:2], np.full(n, q)] for q in zz])
    g.add(
        V,
        [np.vstack([np.c_[k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i] for k in range(3)]), list(3 * n + i)],
        wear=np.repeat([0.9, 0.7, 0.2, 0.4], n),
    )
    q = g.F[-2]
    fx = np.vstack(g.V)[q].mean(1)[:, 0] < x0 + 0.045
    g.M[-2] = np.where(fx, 7, g.M[-2])
    # the face towards the bridge is painted darker
    g.plate([rrect(w - 0.060, h - 0.060, 0.035)], 0.050, c + UP * (z - 0.060), ex, ey, mat=7)  # box, rim, rubber
    g.plate([rrect(w, h, 0.055, 7)], 0.010, c + UP * (z - 0.005), ex, ey, mat=LID, wear=0.25)
    L = rrect(w, h, 0.055, 7)
    P = np.c_[L + c[:2], np.full(len(L), z - 0.022)]
    g.sweep(
        np.vstack([P, P[:1]]),
        np.tile(UP, (len(P) + 1, 1)),
        unit(np.vstack([np.c_[L - L.mean(0), 0 * L[:, 0]], [[*(L[0] - L.mean(0)), 0]]])),
        [(-0.016, -0.007), (0.018, -0.007), (0.018, 0.0), (-0.016, 0.0)],
        caps=False,
        mat=LID,
        wear=0.25,
    )  # lid with its turned-down edge
    for y in (1.805, 1.365):  # hinge arms reach over the lid
        g.plate(
            [[(-0.150, -0.020), (0.02, -0.026), (0.075, -0.024), (0.075, 0.024), (0.02, 0.026), (-0.150, 0.020)]],
            0.022,
            A(x1 + 0.035, y, z + 0.012),
            ex,
            ey,
            wear=0.2,
            mat=8,
        )
        g.cyl(A(x1 + 0.085, y - 0.055, z - 0.002), A(x1 + 0.085, y + 0.055, z - 0.002), 0.026, n=18, wear=0.5)
        g.bolts([A(x1 + 0.035 + q, y, z + 0.023) for q in (-0.125, -0.075)], UP, 0.013, 0.010, mat=STEEL)
        g.box(A(x1 + 0.085, y, z - 0.12), (0.022, 0.10, 0.22), wear=0.4)
        g.box(A(x1 + 0.03, y, z - 0.20), (0.13, 0.012, 0.10), wear=0.4)
    g.cyl(A(x1 + 0.085, 1.335, z - 0.002), A(x1 + 0.085, 1.835, z - 0.002), 0.014, n=12, mat=BLK)
    g.box(A(x1 + 0.030, 1.585, z - 0.018), (0.060, 0.34, 0.030), mat=BLK)  # torsion bar and dark gap
    q = A(5.51, 1.60, z)
    g.lathe([(0.048, 0), (0.048, 0.010), (0.040, 0.014), (0.024, 0.015), (0.022, 0.006), (0.010, 0.006)], q, UP, 28, mat=LID, wear=0.0)
    g.lathe([(0.011, 0.004), (0.011, 0.022), (0.008, 0.024)], q, UP, 6, mat=STEEL)
    [
        g.lathe([(0.006, 0.012), (0.006, 0.018)], q + A(0.034 * np.cos(a), 0.034 * np.sin(a), 0), UP, 6, mat=DARK)
        for a in np.linspace(0, 2 * np.pi, 5)[:-1]
    ]
    g.box(A(5.275, 1.62, z + 0.0015), (0.030, 0.085, 0.003), mat=LID)
    g.tube(smooth_path([A(5.262, 1.582, z), A(5.262, 1.582, z + 0.022), A(5.262, 1.655, z + 0.022), A(5.262, 1.655, z)], 0.010), 0.0065, 8, mat=LID)
    for x in (5.46,):
        g.box(A(x, y1 - 0.018, z - 0.085), (0.030, 0.030, 0.075), wear=0.8, mat=STEEL)
        g.cyl(A(x, y1 - 0.030, z - 0.13), A(x, y1 + 0.012, z - 0.13), 0.010, n=10, mat=STEEL)  # dogs on the port side
    for x in (5.28, 5.66):
        g.box(A(x, y0 + 0.016, z - 0.085), (0.030, 0.030, 0.075), wear=0.8, mat=STEEL)
    g.V = [G.EYE + (v - G.EYE) * G.HATCH_K for v in g.V]
    return g


def ladder():
    g = Geo()
    x, y = G.LADDER
    f = y - 0.16
    for s in (1, -1):
        k = A(1, s, 1)
        for dx in (-0.19, 0.19):
            P = [
                A(x + dx, y, 0.02),
                A(x + dx, y, 2.41 if dx > 0 else 2.31),
                A(x + dx, y, 2.62),
                A(x + dx, y - 0.10, 2.80),
                A(x + dx, y - 0.32, 2.80),
                A(x + dx, y - 0.38, 2.72),
                A(x + dx, y - 0.38, 2.34),
            ]
            g.tube(smooth_path(np.array(P[:2]), 0.3) * k, 0.021, 10, wear=0.5)
            [g.cyl(A(x + dx, y, z) * k, A(x + dx, f, z) * k, 0.012, n=8, wear=0.4) for z in (0.35, 1.25, 2.12)]
        for z in np.arange(2.33, 0.2, -0.35):
            g.box(A(x, y - 0.005, z) * k, (0.36, 0.078, 0.024), mat=BLK)
            g.box(A(x, y + 0.004, z + 0.010) * k, (0.29, 0.026, 0.010), wear=0.0, mat=LID)
            g.box(A(x, y - 0.005, z - 0.016) * k, (0.36, 0.070, 0.010), wear=0.6)
    return g


def slab():
    """walkway plate from the bridge side to the gun, a little wider at the front, on legs; pedestal ring of the gun in front of it"""
    g = Geo()
    x0, x1, y0, y1, z = G.SLAB
    hw = lambda x: np.interp(x, [x0, x1], [y1, G.SLAB_FRONT])
    pitch = 0.046
    xs = np.arange(x0 + 0.050, x1 - 0.03, pitch)
    q = np.array([(x0, -hw(x0)), (x1, -hw(x1)), (x1, hw(x1)), (x0, hw(x0))])
    X, Y = A(1, 0, 0), A(0, 1, 0)
    g.plate([q], 0.016, A(0, 0, z - 0.008), X, Y, wear=0.4)
    for o in (1, -1):
        a, b = A(x0, o * (hw(x0) - 0.014), z - 0.053), A(x1, o * (hw(x1) - 0.014), z - 0.053)
        t = unit(b - a)
        g.box((a + b) / 2, (np.linalg.norm(b - a), 0.024, 0.072), np.array([t, np.cross(UP, t), UP]), wear=0.2, mat=BLK)
        g.box((a + b) / 2 - A(0, o * 0.045, 0.110), (np.linalg.norm(b - a) - 0.06, 0.008, 0.160), np.array([t, np.cross(UP, t), UP]), mat=BLK)
    g.box(A(x1 - 0.014, 0, z - 0.053), (0.024, 2 * hw(x1) - 0.06, 0.072), wear=0.2, mat=BLK)
    g.cyl(A(x0, -hw(x0) + 0.02, z - 0.018), A(x0, hw(x0) - 0.02, z - 0.018), 0.014, n=14, wear=0.5)
    g.box(A(x0 + 0.03, 0, z - 0.105), (0.012, 2 * hw(x0) - 0.06, 0.170), mat=BLK)
    for x, y in ((5.90, 0.515), (5.02, 0.515)):
        for o in (1, -1):
            g.box(A(x, o * y, (FZ + z - 0.02) / 2), (0.050, 0.050, z - 0.02 - FZ), wear=0.5)
            g.box(A(x, o * y, FZ + 0.006), (0.13, 0.13, 0.012), wear=0.6, mat=6)
        g.box(A(x, 0, z - 0.050), (0.030, 2 * hw(x) - 0.10, 0.060), wear=0.3)
    g.lathe(
        [(0.47, 0), (0.47, 0.025), (0.42, 0.030), (0.40, 0.30), (0.46, 0.305), (0.46, 0.335), (0.40, 0.340)], A(*G.GUN_AXIS, FZ), UP, 56, wear=0.4
    )
    g.bolts(
        [A(G.GUN_AXIS[0] + 0.445 * np.cos(a), G.GUN_AXIS[1] + 0.445 * np.sin(a), FZ + 0.025) for a in np.linspace(0, 2 * np.pi, 25)[:-1]],
        UP,
        0.014,
        0.012,
    )
    return g


def hoses(after=False):
    """black cable of the gun; after the wave its end hangs loose across the walkway"""
    g = Geo()
    z = FZ
    if after:
        g.tube(
            smooth_path(
                [
                    (5.95, 1.10, 2.36),
                    (6.03, 1.13, 2.62),
                    (6.13, 1.10, 2.775),
                    (6.21, 1.03, 2.80),
                    (6.25, 0.90, 2.802),
                    (6.28, 0.78, 2.802),
                    (6.37, 0.66, 2.80),
                    (6.47, 0.54, 2.80),
                    (6.56, 0.43, 2.79),
                ],
                0.025,
            ),
            0.0235,
            12,
        )
        g.cyl(A(6.36, 0.670, 2.800), A(6.46, 0.552, 2.800), 0.036, n=18)
        from pick import ray, E0

        at = lambda u, v, d: E0 + unit(ray(u, v)) * d
        g.tube(
            smooth_path(
                [
                    at(577, 297.5, 8.55),
                    at(571.5, 296.4, 8.60),
                    (at(565.5, 297.4, 8.62)),
                    at(566.4, 298.8, 8.61),
                    at(571, 300.5, 8.58),
                    at(572.4, 306, 8.55),
                    at(574, 316, 8.50),
                ],
                0.02,
            ),
            0.0145,
            9,
        )  # loose black strap at the neck
    else:
        from pick import on

        g.tube(
            smooth_path(
                [
                    (5.50, 0.42, 2.34),
                    (5.57, 0.50, 2.36),
                    (5.62, 0.66, 2.50),
                    (5.60, 0.76, 2.655),
                    *[on(u, v, z=2.688) for u, v in ((585, 384.3), (580, 379), (572, 369.5), (565, 361), (560.5, 356.5))],
                    (6.22, 0.87, 2.60),
                    (6.26, 0.88, 2.42),
                    (6.24, 0.92, 2.34),
                ],
                0.025,
            ),
            0.0135,
            9,
        )
        g.tube(
            smooth_path(
                [
                    (6.70, -1.35, z + 0.013),
                    (7.05, -1.62, z + 0.012),
                    (7.24, -2.02, z + 0.012),
                    (7.12, -2.28, z + 0.012),
                    (6.80, -2.35, z + 0.012),
                    (6.2, -2.46, z + 0.012),
                    (5.5, -2.40, z + 0.012),
                ],
                0.03,
            ),
            0.012,
            8,
        )
    return g


def build(put, K, E):
    S = ["PAINT", "EDGE", "DARK", "STEEL", "CLEAN", "BLACKP", "GDECK", "SHADE"]
    C = "GUNDECK"
    D = dict(deck=True)
    put("GUNDECK_HOUSE", house(), S, C, 0.003, edge=True, **D)
    put("GUNDECK_FLOOR", floor(), ["GDECK"], C, weighted=False, **D)
    put("GUNDECK_COAMING", coaming(), S, C, 0.002, edge=True, **D)
    put("GUNDECK_POSTS", posts(), S, C, 0.002, edge=True, **D)
    put("HATCH", hatch(), ["HBOX", *S[1:7], "HAFT", "TOE"], C, 0.003, edge=True, **D)
    put("LADDERS", ladder(), S, C, 0.002, edge=True, **D)
    put("GUN_SLAB", slab(), ["SLABP"] + S[1:], C, 0.002, edge=True, **D)
    put("GUN_HOSES", hoses(), ["RUBBER"], C, weighted=False, **D)
    o = put("GUN_HOSE_AFTER", hoses(True), ["RUBBER"], C, weighted=False, **D)
    o and switch(o, E["ROOT"], True)
    for n, br in (("GUNDECK_WIRES", False), ("GUNDECK_WIRES_AFTER", True)):
        o = put(n, wires(br), ["WIRE"], C, weighted=False, **D)
        if o:
            switch(o, E["ROOT"], br)


def switch(o, root, after):
    """object only visible before / after the wave: driven by SHIP_ROOT["after_wave"]"""
    for p in ("hide_render", "hide_viewport"):
        d = o.driver_add(p).driver
        v = d.variables.new()
        v.name = "a"
        v.targets[0].id = root
        v.targets[0].data_path = '["after_wave"]'
        d.expression = "a < .5" if after else "a > .5"
