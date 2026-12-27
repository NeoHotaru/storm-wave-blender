"""Mooring winch / windlass: shaft along y at x = 14.10, z = .66. From port to starboard: warping head, hawser drum, brake drum with band, chain gypsy with chain, A-frame bearing,
gear casing with ribbed cover, divided rope drum, motor, starboard warping head. Plus chain stopper, rope coils, canvas pieces (canvas_sim.py; only before the wave).
"""

import os, numpy as np, geom as G
from lib import *

PAINT, EDGE, DARK, STEEL, GREASE = 0, 1, 2, 3, 4
UP = A(0, 0, 1)
XS, ZS = 14.10, 0.66
AX = A(0, -1, 0)
C = lambda y, x=XS, z=ZS: A(x, y, z)


def ring_pts(c, r, n, a0=0.0, ax="y"):
    a = a0 + np.arange(n) * 2 * np.pi / n
    return c + np.c_[r * np.cos(a), 0 * a, r * np.sin(a)]


def flange(g, y, r, t=0.018, bore=0.05, holes=0, rib=0, side=1, wear=0.7):
    """disc across the shaft; holes = lightening holes, ribs on one side"""
    L = [circle(r, 56)]
    L += [circle(0.040, 14, (0.68 * r * np.cos(a), 0.68 * r * np.sin(a))) for a in np.arange(holes) * 2 * np.pi / max(holes, 1) + 0.3]
    g.plate(L, t, C(y), A(1, 0, 0), A(0, 0, 1), wear=wear)
    g.tube(ring_pts(C(y), r - 0.004, 56), t * 0.62, 8, closed=True, wear=0.8)
    for a in np.arange(rib) * 2 * np.pi / max(rib, 1):
        d = A(np.cos(a), 0, np.sin(a))
        g.box(
            C(y) + d * r * 0.52 + A(0, side * 0.022, 0),
            (r * 0.80, 0.010, 0.030),
            (
                np.array([d, np.cross(np.cross(d, A(0, 1, 0)), d), np.cross(d, A(0, 1, 0))])[:, :]
                if False
                else np.array([d, unit(np.cross(d, A(0, 1, 0))), A(0, 1, 0)])
            ),
            wear=0.4,
        )


def warping_head(g, y0, l, r, s=1, dark_end=False):
    """bollard shaped winch head with whelps, narrow side towards the bearing"""
    p = [
        (r * 0.55, 0),
        (r * 0.98, 0.004),
        (r, 0.012),
        (r, 0.030),
        (r * 0.80, 0.048),
        (r * 0.70, l * 0.36),
        (r * 0.68, l * 0.52),
        (r * 0.74, l * 0.70),
        (r * 0.92, l * 0.84),
        (r, l * 0.90),
        (r, l * 0.96),
        (r * 0.92, l),
        (r * 0.40, l + 0.004),
        (r * 0.36, l + 0.022),
        (r * 0.12, l + 0.024),
    ]
    g.lathe(p, C(y0), A(0, -s, 0), 40, wear=0.75)
    for a in np.arange(6) * np.pi / 3 + 0.2:  # welded whelps
        d = A(np.cos(a), 0, np.sin(a))
        t = A(0, -s, 0)
        q = [(r * 0.92, 0.036), (r * 0.795, 0.075), (r * 0.755, l * 0.5), (r * 0.80, l * 0.68), (r * 0.93, l * 0.82)]
        P = np.array([C(y0) + d * u + t * h for u, h in q])
        g.tube(resample(P, n=14), 0.012, 6, wear=0.95, mat=PAINT)
    if dark_end:
        g.lathe([(r * 0.55, 0), (r * 0.55, 0.012), (r * 0.3, 0.020)], C(y0 - s * (l + 0.003)), A(0, -s, 0), 24, mat=DARK)


def rope_on_drum(y0, y1, r, d, layers=1, seed=0, tail=None):
    """rope wound on the shaft from y0 to y1 (r = radius of the rope centre in the first layer)"""
    g = Geo()
    q = np.random.default_rng(seed)
    P = []
    n = max(1, int(abs(y1 - y0) / (d * 1.03)))
    for k in range(layers):
        m = n * 44 + 1
        t = np.linspace(0, n, m)
        a = 2 * np.pi * t + k * np.pi
        ya, yb = (y0, y1) if k % 2 == 0 else (y1, y0)
        s = np.sign(yb - ya)
        f = np.floor(t)
        w = np.clip((t - f - 0.82) / 0.18, 0, 1)
        y = ya + s * d * (0.5 + (f + w * w * (3 - 2 * w)) * 1.03)
        rr = r + k * d * 0.88 + noise1(t * 0.7, seed + k, 2) * 0.0018
        P.append(np.c_[XS + rr * np.cos(a), y, ZS + rr * np.sin(a)])
    g.tube(np.vstack(P), d / 2, 9)
    return g


def link(g, c, d, u, w, r, mat=GREASE):
    """chain link: centre c, long axis d, wide axis u, inner size from w, bar radius r"""
    d, u = unit(d), unit(u - d * (u @ d))
    L, B = w * 1.65, w * 0.72
    a = np.linspace(-np.pi / 2, np.pi / 2, 9)
    P = np.vstack([np.c_[(L - B) + B * np.cos(a), B * np.sin(a)], np.c_[-(L - B) - B * np.cos(a), -B * np.sin(a)]])
    g.tube(c + P[:, :1] * d + P[:, 1:] * u, r, 8, closed=True, mat=mat, wear=0.5)
    g.cyl(c - u * B * 0.9, c + u * B * 0.9, r * 0.75, n=8, mat=mat)


def chain(g, P, p=0.098, w=0.054, r=0.0125):
    P = resample(np.asarray(P, float), n=600)
    L = arclen(P)
    s = np.arange(p / 2, L[-1], p)
    q = np.stack([np.interp(s, L, P[:, i]) for i in range(3)], 1)
    t = unit(np.stack([np.interp(s + 0.02, L, P[:, i]) - np.interp(s - 0.02, L, P[:, i]) for i in range(3)], 1))
    for i, (c, d) in enumerate(zip(q, t)):
        n = A(0, 1, 0)
        link(g, c, d, n if i % 2 else np.cross(d, n), w, r)


def machine():
    g = Geo()
    x0, x1 = 13.70, 14.56
    # bed: two channels along y, cross pieces, foot pads with bolts
    for x in (x0, x1):
        g.box(A(x, -0.10, 0.125), (0.012, 1.72, 0.11), wear=0.5)
        g.box(A(x + (0.035 if x < 14 else -0.035), -0.10, 0.178), (0.082, 1.72, 0.012), wear=0.7)
        g.box(A(x + (0.035 if x < 14 else -0.035), -0.10, 0.072), (0.082, 1.72, 0.012), wear=0.7)
    for y in (0.75, 0.52, 0.02, -0.42, -0.95):
        g.box(A((x0 + x1) / 2, y, 0.125), (x1 - x0, 0.012, 0.11), wear=0.5)
        g.box(A((x0 + x1) / 2, y, 0.184), (x1 - x0, 0.07, 0.010), wear=0.6)
    for y in (0.66, 0.31, -0.24, -0.88):
        for x in (x0 + 0.02, x1 - 0.02):
            g.box(A(x, y, 0.036), (0.17, 0.15, 0.072), wear=0.8)
            g.box(A(x, y, 0.006), (0.24, 0.21, 0.012), wear=0.8)
            g.bolts([A(x + dx, y + dy, 0.072) for dx in (-0.055, 0.055) for dy in (-0.05, 0.05)], UP, 0.012, 0.012, mat=STEEL)
    # shaft, collars, bearing stands
    g.cyl(C(1.315), C(-0.93), 0.044, n=24, mat=STEEL)
    [g.lathe([(0.062, 0), (0.062, 0.035)], C(y), AX, 24, wear=0.6) for y in (0.655, 0.245, -0.215, -0.625)]
    g.box(C(1.300, z=ZS + 0.040), (0.014, 0.06, 0.014), mat=STEEL)

    def stand(y, half=0.36, w=0.055, rb=0.088):
        g.lathe([(rb * 0.75, 0), (rb, 0.008), (rb, 0.082), (rb * 0.75, 0.090)], C(y + 0.045), AX, 28, wear=0.6)
        g.box(C(y, z=ZS + 0.010), (2 * rb + 0.075, 0.070, 0.022), wear=0.7)
        g.bolts([C(y, x=XS + s * (rb + 0.020), z=ZS + 0.021) for s in (-1, 1)], UP, 0.014, 0.020, mat=STEEL)
        g.lathe([(0.010, 0), (0.010, 0.02), (0.005, 0.03)], C(y, z=ZS + rb - 0.004), UP, 8, mat=STEEL)
        web = [(-half, -0.475), (half, -0.475), (half, -0.44), (rb * 0.9, 0.0), (-rb * 0.9, 0.0), (-half, -0.44)]
        hole = [(-half * 0.52, -0.41), (half * 0.52, -0.41), (rb * 0.35, -0.13), (-rb * 0.35, -0.13)]
        g.plate([web, hole], 0.012, C(y), A(1, 0, 0), UP, wear=0.5)
        for s in (-1, 1):
            p, q = C(y, x=XS + s * rb * 0.95, z=ZS - 0.01), C(y, x=XS + s * half, z=0.185)
            d = unit(q - p)
            g.box((p + q) / 2, (np.linalg.norm(q - p), w * 1.5, 0.012), np.array([d, A(0, 1, 0), np.cross(d, A(0, 1, 0))]), wear=0.75)
        g.box(C(y, z=0.190), (2 * half + 0.05, 0.11, 0.014), wear=0.6)

    stand(1.055, 0.20, 0.04, 0.075)
    g.box(A(XS, 1.055, 0.09), (0.46, 0.16, 0.18), wear=0.5)
    g.box(A(XS, 1.055, 0.006), (0.56, 0.26, 0.012), wear=0.8)
    stand(0.310)
    stand(-0.205, 0.22, 0.04, 0.078)
    p, q = A(13.99, 0.285, 0.60), A(13.79, 0.02, 0.19)
    d = unit(q - p)
    s = unit(np.cross(d, UP))
    g.box((p + q) / 2, (np.linalg.norm(q - p), 0.075, 0.012), np.array([d, s, np.cross(d, s)]), wear=0.8)  # oblique brace towards the casing foot
    # warping heads and drums
    warping_head(g, 1.085, 0.175, 0.195, -1)
    flange(g, 1.000, 0.400, holes=5, rib=6, side=1)
    flange(g, 0.645, 0.400, rib=6, side=-1, wear=0.8)
    g.lathe([(0.20, 0), (0.20, 0.34)], C(0.992), AX, 40, mat=DARK)
    # brake drum, band with lugs, spindle and hand wheel
    g.lathe([(0.12, 0), (0.355, 0.002), (0.365, 0.010), (0.365, 0.078), (0.355, 0.086), (0.12, 0.088)], C(0.618), AX, 56, mat=STEEL, wear=0.3)
    a = np.radians(np.linspace(-62, 236, 60))
    b = np.c_[np.cos(a), np.sin(a)]
    for rr, t, w, m in ((0.3685, 0.007, 0.064, DARK), (0.379, 0.009, 0.072, GREASE)):
        P = np.c_[XS + rr * b[:, 0], np.full(60, 0.574), ZS + rr * b[:, 1]]
        X = np.c_[b[:, 0], 0 * a, b[:, 1]]
        Y = np.tile(A(0, 1, 0), (60, 1))
        g.sweep(P, X, Y, [(-t / 2, -w / 2), (t / 2, -w / 2), (t / 2, w / 2), (-t / 2, w / 2)], mat=m, wear=0.6)
    for k in (0, 1, -2, -1, 20, 40):
        e = A(b[k][0], 0, b[k][1])
        g.box(C(0.574) + e * 0.405, (0.055, 0.056, 0.016), np.array([e, A(0, 1, 0), np.cross(e, A(0, 1, 0))]), wear=0.7)
    s0, s1 = A(13.665, 0.574, 0.245), A(13.545, 0.574, 0.62)
    d = unit(s1 - s0)
    g.cyl(s0, s1, 0.015, n=12, mat=STEEL)
    g.cyl(s0 + d * 0.10, s0 + d * 0.20, 0.034, n=6, wear=0.7)
    w = s1 - d * 0.02
    u = unit(np.cross(d, A(0, 1, 0)))
    t = np.arange(24) * 2 * np.pi / 24
    g.tube(w + np.cos(t)[:, None] * u * 0.080 + np.sin(t)[:, None] * A(0, 1, 0) * 0.080, 0.0085, 12, closed=True, mat=DARK)
    [g.cyl(w, w + (np.cos(q) * u + np.sin(q) * A(0, 1, 0)) * 0.080, 0.006, n=8, mat=DARK) for q in np.arange(5) * 2 * np.pi / 5]
    g.lathe([(0.028, 0), (0.028, 0.03), (0.012, 0.045)], w - d * 0.012, d, 16, mat=DARK)
    g.box(s0 + A(-0.03, 0, -0.03), (0.16, 0.10, 0.05), wear=0.7)
    # chain gypsy with whelps and the chain over it, chain pipe aft, deck pipe forward
    g.lathe(
        [
            (0.10, 0),
            (0.285, 0.002),
            (0.300, 0.010),
            (0.300, 0.024),
            (0.245, 0.040),
            (0.212, 0.058),
            (0.212, 0.078),
            (0.245, 0.096),
            (0.300, 0.112),
            (0.300, 0.126),
            (0.285, 0.134),
            (0.10, 0.136),
        ],
        C(0.516),
        AX,
        48,
        mat=GREASE,
        wear=0.6,
    )
    for a in np.arange(6) * np.pi / 3 + 0.1:
        e = A(np.cos(a), 0, np.sin(a))
        f = np.cross(e, A(0, 1, 0))
        [g.box(C(0.516 - y) + e * 0.268, (0.070, 0.040, 0.058), np.array([e, A(0, 1, 0), f]), mat=GREASE, wear=0.9) for y in (0.030, 0.106)]
    ac = np.radians(np.linspace(188, -8, 40))
    r = 0.262
    P = np.vstack(
        [
            [(13.80, 0.448, -0.02), (13.815, 0.448, 0.35)],
            np.c_[XS + r * np.cos(ac), np.full(40, 0.448), ZS + r * np.sin(ac)],
            [(14.42, 0.448, 0.42), (14.66, 0.448, 0.16), (14.80, 0.448, 0.02)],
        ]
    )
    chain(g, P)
    g.lathe(
        [(0.120, 0), (0.120, 0.012), (0.095, 0.016), (0.090, 0.10), (0.098, 0.108), (0.098, 0.118), (0.070, 0.118), (0.068, 0.02)],
        A(13.80, 0.448, 0),
        UP,
        28,
        wear=0.8,
    )
    g.tube(
        (
            ring_pts(A(14.80, 0.448, 0.03), 0.13, 24) @ np.eye(3)
            if False
            else np.c_[14.80 + 0.14 * np.cos(t), 0.448 + 0.115 * np.sin(t), np.full(24, 0.030)]
        ),
        0.030,
        10,
        closed=True,
        wear=0.8,
    )
    g.lathe([(0.12, 0), (0.12, 0.006)], A(14.80, 0.448, 0.004), UP, 24, mat=DARK)
    return g


def casing():
    """gear case: side outline extruded over the width, split flange with bolts, ribbed sloping cover, dark service window, hydraulic motor block below"""
    g = Geo()
    y0, y1 = 0.205, -0.120
    yc = (y0 + y1) / 2
    W = y0 - y1
    O = np.array(
        [
            (13.825, 0.19),
            (14.60, 0.19),
            (14.60, 0.70),
            (14.585, 0.80),
            (14.53, 0.91),
            (14.44, 0.99),
            (14.33, 1.030),
            (14.24, 1.030),
            (14.10, 0.985),
            (13.96, 0.905),
            (13.86, 0.825),
            (13.825, 0.76),
        ]
    )
    mid = [O[2][0], 0.66]
    ex, ez = A(1, 0, 0), UP
    win = rrect(0.17, 0.11, 0.018, 4, (-0.085, 0.625))
    face = [(-W / 2, 0.0), (W / 2, 0.0), (W / 2, 0.57), (-W / 2, 0.57)]
    n = len(O)
    V = np.vstack([np.c_[O[:, 0], np.full(n, y0), O[:, 1]], np.c_[O[:, 0], np.full(n, y1), O[:, 1]]])
    i = np.arange(n)
    j = (i + 1) % n
    g.add(V, [list(i), list(i[::-1] + n), np.c_[j, i, i + n, j + n]], wear=0.35)
    for y in (y0 + 0.012, y1 - 0.012):
        S = O.mean(0) + (O - O.mean(0)) * 1.045
        g.plate([S, O.mean(0) + (O - O.mean(0)) * 0.93], 0.024, A(0, y, 0), ex, ez, wear=0.6)
        q = resample(np.vstack([O, O[:1]]), n=19)[:-1]
        q = O.mean(0) + (q - O.mean(0)) * 0.99
        g.bolts([A(p[0], y + (0.012 if y > 0 else -0.012), p[1]) for p in q], A(0, 1 if y > 0 else -1, 0), 0.013, 0.012, mat=STEEL, wear=0.4)
    g.box(A(14.215, yc, 0.665), (0.86, W + 0.075, 0.030), wear=0.6)
    g.bolts(
        [A(x, y, 0.680) for x in (13.80,) for y in np.linspace(y1 + 0.03, y0 - 0.03, 5)]
        + [A(14.63, y, 0.680) for y in np.linspace(y1 + 0.03, y0 - 0.03, 5)],
        UP,
        0.013,
        0.013,
        mat=STEEL,
    )
    top = O[2:][::-1]
    T = resample(top, n=80)
    L = arclen(T)  # cover strips along the slope, from the aft edge upwards
    for s, w in ((0.082, 0.030), (0.205, 0.020), (0.330, 0.018)):
        k = np.interp(s, L, np.arange(80))
        a, b = T[int(k)], T[min(int(k) + 2, 79)]
        d = unit(b - a)
        nn = A(-d[1], d[0])
        p = np.array([np.interp(s, L, T[:, 0]), np.interp(s, L, T[:, 1])])
        g.box(A(p[0], yc, p[1]), (w, W - 0.02, 0.010), np.array([A(d[0], 0, d[1]), A(0, 1, 0), A(nn[0], 0, nn[1])]), mat=DARK)
    for s, h, w in ((0.036, 0.022, 0.050), (0.144, 0.026, 0.088), (0.268, 0.022, 0.092), (0.420, 0.016, 0.150)):
        k = np.interp(s, L, np.arange(80))
        a, b = T[int(k)], T[min(int(k) + 2, 79)]
        d = unit(b - a)
        nn = A(-d[1], d[0])
        p = np.array([np.interp(s, L, T[:, 0]), np.interp(s, L, T[:, 1])]) + nn * h / 2
        g.box(
            A(p[0], yc, p[1]), (w, W - 0.035, h), np.array([A(d[0], 0, d[1]), A(0, 1, 0), A(nn[0], 0, nn[1])]) * np.array([[1], [1], [1]]), wear=0.75
        )
        g.bolts([A(p[0], y, p[1]) + A(nn[0], 0, nn[1]) * h / 2 for y in (y1 + 0.045, yc, y0 - 0.045)], A(nn[0], 0, nn[1]), 0.010, 0.008, mat=STEEL)
    g.lathe(
        [(0.030, 0), (0.030, 0.02), (0.022, 0.024), (0.022, 0.05), (0.012, 0.058)], A(14.05, -0.13, 0.965), unit(A(-0.35, 0, 1)), 16, mat=DARK
    )  # filler cap = the small dark spot on the cover
    g.lathe([(0.352, 0), (0.352, 0.100)], C(-0.160), AX, 44, mat=DARK)
    return g


def guard():
    """dark sheet guard over the lower aft half of gear and starboard drum (film frame 1141: 0.75 m wide, nearly black), oil gauge, inverted V bracket to port of it"""
    g = Geo()
    y0, y1 = 0.275, -0.470
    c = A(14.10, 0, 0.585)
    a = np.radians(np.r_[158, np.linspace(163, 262, 26)])
    r = 0.440
    P = np.c_[c[0] + r * np.cos(a), 0 * a, c[2] + r * np.sin(a)]
    P[0] = P[1] + A(0.050, 0, 0.012)
    n = len(P)
    N = np.c_[np.cos(a), 0 * a, np.sin(a)]
    prof = [(-0.004, y1), (0.004, y1), (0.004, y0), (-0.004, y0)]
    g.sweep(P, N, np.tile(A(0, 1, 0), (n, 1)), prof, wear=0.35)
    for y in (y0, y1):
        L = np.vstack([[(q[0], q[2]) for q in P[1:]], [(14.06, 0.160), (14.06, 0.640)]])
        g.plate([L], 0.008, A(0, y, 0), A(1, 0, 0), UP, wear=0.3)
        g.sweep(
            P[1:] + N[1:] * 0.006,
            N[1:],
            np.tile(A(0, 1, 0), (n - 1, 1)),
            [(-0.004, y - 0.016), (0.004, y - 0.016), (0.004, y + 0.016), (-0.004, y + 0.016)],
            wear=0.6,
        )
    y = -0.12
    g.sweep(
        P[1:] + N[1:] * 0.006,
        N[1:],
        np.tile(A(0, 1, 0), (n - 1, 1)),
        [(-0.003, y - 0.018), (0.003, y - 0.018), (0.003, y + 0.018), (-0.003, y + 0.018)],
        wear=0.6,
    )
    [
        g.bolts(
            [c + A(np.cos(q), 0, np.sin(q)) * (r + 0.010) + A(0, y, 0) for q in np.radians(np.arange(172, 262, 14))],
            A(-1, 0, 0),
            0.010,
            0.008,
            mat=STEEL,
        )
        for y in (y0, y1, -0.12)
    ]
    e = c + A(np.cos(np.radians(186)), 0, np.sin(np.radians(186))) * r
    g.lathe([(0.034, 0), (0.034, 0.014), (0.026, 0.018), (0.008, 0.019)], e + A(0, -0.075, 0), A(-1, 0, 0.05), 20, mat=5, wear=0.0)
    return g


def bracket():
    g = Geo()
    T, F0, F1 = A(13.655, 0.492, 0.80), A(13.62, 0.625, 0.195), A(13.62, 0.185, 0.195)
    for F in (F0, F1):
        d = unit(F - T)
        s = unit(np.cross(d, A(1, 0, 0)))
        g.box((T + F) / 2, (np.linalg.norm(F - T) + 0.03, 0.058, 0.012), np.array([d, s, np.cross(d, s)]), wear=0.5)
        g.box((T + F) / 2 + A(0.028, 0, 0), (np.linalg.norm(F - T), 0.010, 0.050), np.array([d, s, np.cross(d, s)]), wear=0.4)
    g.plate(
        [[(0.040, -0.06), (0.085, 0.035), (0.02, 0.075), (-0.05, 0.06), (-0.115, -0.05)]],
        0.014,
        T + A(-0.004, -0.01, -0.02),
        A(0, 1, 0),
        UP,
        wear=0.6,
    )
    g.box(A(13.62, 0.405, 0.185), (0.09, 0.56, 0.016), wear=0.6)
    g.box(A(13.64, 0.43, 0.42), (0.012, 0.24, 0.045), wear=0.5)
    return g


def right_side():
    """divided rope drum, motor with fins, starboard details"""
    g = Geo()
    flange(g, -0.268, 0.385, wear=0.85)
    flange(g, -0.442, 0.375, wear=0.85)
    flange(g, -0.560, 0.390, rib=5, side=-1, wear=0.85)
    g.lathe([(0.155, 0), (0.155, 0.30)], C(-0.262), AX, 40, mat=DARK)
    g.lathe([(0.335, 0), (0.335, 0.096)], C(-0.453), AX, 48, mat=DARK)
    o = A(14.385, -0.615, 0.715)
    d = AX
    g.lathe(
        [
            (0.10, 0),
            (0.150, 0.004),
            (0.165, 0.020),
            (0.165, 0.275),
            (0.150, 0.292),
            (0.150, 0.300),
            (0.158, 0.305),
            (0.158, 0.345),
            (0.140, 0.372),
            (0.05, 0.385),
        ],
        o,
        d,
        40,
        wear=0.4,
        mat=1,
    )  # motor
    for a in np.radians(np.arange(0, 360, 15)):
        if 60 < math.degrees(a) % 360 < 120:
            continue
        e = A(np.cos(a), 0, np.sin(a))
        g.box(o + d * 0.148 + e * 0.170, (0.022, 0.225, 0.007), np.array([e, A(0, 1, 0), np.cross(e, A(0, 1, 0))]), wear=0.3, mat=1)
    g.box(o + d * 0.135 + A(0.185, 0, 0.03), (0.075, 0.15, 0.13), wear=0.5)
    g.box(o + d * 0.135 + A(0.225, 0, 0.03), (0.010, 0.165, 0.145), wear=0.6)
    g.tube(
        smooth_path([o + d * 0.22 + A(0.10, 0, -0.14), o + d * 0.26 + A(0.12, 0, -0.35), o + d * 0.26 + A(0.10, 0, -0.80)], 0.04), 0.013, 9, mat=DARK
    )
    g.box(A(14.385, -0.80, 0.595), (0.27, 0.30, 0.022), wear=0.6)
    [g.box(A(x, -0.80, 0.40), (0.018, 0.28, 0.40), wear=0.4) for x in (14.27, 14.50)]
    g.box(A(14.385, -0.68, 0.40), (0.24, 0.012, 0.38), wear=0.4)
    g.box(A(13.665, -0.385, 0.665), (0.13, 0.235, 0.215), wear=0.5, mat=5)
    g.box(A(13.655, -0.385, 0.780), (0.165, 0.265, 0.016), wear=0.7, mat=5)
    g.box(A(13.597, -0.385, 0.690), (0.008, 0.15, 0.06), mat=DARK)
    g.cyl(A(13.62, -0.33, 0.78), A(13.60, -0.33, 0.90), 0.010, n=10, mat=STEEL)
    g.lathe([(0.014, 0), (0.022, 0.02), (0.016, 0.040), (0.004, 0.044)], A(13.60, -0.33, 0.895), UP, 14, mat=DARK)
    g.box(A(13.66, -0.385, 0.545), (0.10, 0.20, 0.030), mat=DARK)  # control box above the guard
    k = Geo()
    warping_head(k, -0.655, 0.215, 0.150, 1, True)
    g.join(k, lambda v: v + A(-0.03, 0, -0.105))
    g.cyl(A(14.07, -0.50, 0.555), A(14.07, -0.66, 0.555), 0.040, n=20, mat=STEEL)
    g.box(A(14.07, -0.585, 0.50), (0.20, 0.05, 0.22), wear=0.5)
    # feet that stick out aft: sand box (port) and gear foot (starboard)
    for x, y, lx, ly, h in ((13.53, 0.66, 0.22, 0.28, 0.165), (13.62, -0.68, 0.21, 0.34, 0.215)):
        g.box(A(x, y, h / 2), (lx, ly, h), wear=0.4)
        [
            g.plate(
                [rrect(lx + 0.030 - q, ly + 0.030 - q, (0.090 if y > 0 else 0.045) - q / 3)],
                t,
                A(x, y, h + z_),
                A(1, 0, 0),
                A(0, 1, 0),
                wear=0.2,
                mat=6,
            )
            for q, t, z_ in ((0.0, 0.016, 0.004), (0.030, 0.010, 0.014), (0.080, 0.008, 0.020))
        ]
        g.box(A(x, y, 0.006), (lx + 0.08, ly + 0.08, 0.012), wear=0.8)
        [
            g.cyl(A(x + lx / 2 - 0.01, y + s * ly * 0.35, h + 0.004), A(x + lx / 2 + 0.03, y + s * ly * 0.35, h + 0.004), 0.012, n=10, mat=STEEL)
            for s in (-1, 1)
        ]
    return g


def pipe_end():
    """short strainer hose left on the port drum, only its black open end shows below the canvas"""
    g = Geo()
    a = A(14.02, 0.925, 1.035)
    d = unit(A(-0.92, 0.33, 0.22))
    g.lathe([(0.030, -0.30), (0.052, -0.29), (0.052, 0), (0.040, 0.002), (0.038, -0.03)], a, d, 24, wear=0.5)
    g.lathe([(0.037, -0.05), (0.037, -0.028)], a, d, 20, mat=DARK)
    return g


def stopper():
    """two small dark guide rollers on a common plate forward of the winch, chain stopper beside them"""
    g = Geo()
    a, b = A(17.10, -0.72, 0), A(17.27, -0.90, 0)
    d = unit(b - a)
    g.box((a + b) / 2 + UP * 0.008, (0.50, 0.22, 0.016), np.array([d, np.cross(UP, d), UP]), wear=0.7)
    for p, h in ((a, 0.16), (b, 0.20)):
        g.lathe(
            [(0.060, 0), (0.060, 0.016), (0.042, 0.022), (0.036, h * 0.5), (0.042, h - 0.035), (0.062, h - 0.025), (0.062, h - 0.008), (0.020, h)],
            p + UP * 0.016,
            UP,
            24,
            mat=GREASE,
            wear=0.5,
        )
    for x in (15.62,):
        c = A(x, 0.448, 0)
        g.box(c + UP * 0.008, (0.42, 0.30, 0.016), wear=0.7)
        for s in (-1, 1):
            g.plate(
                [[(-0.17, 0), (0.17, 0), (0.12, 0.15), (0.02, 0.23), (-0.08, 0.23), (-0.15, 0.10)]],
                0.022,
                c + A(0, s * 0.072, 0.016),
                A(1, 0, 0),
                UP,
                wear=0.7,
            )
            g.lathe([(0.022, 0), (0.022, 0.025), (0.010, 0.030)], c + A(-0.02, s * 0.083, 0.195), A(0, s, 0), 12, mat=STEEL)
        g.box(c + A(0.02, 0, 0.115), (0.09, 0.12, 0.05), np.array([unit(A(1, 0, 0.3)), A(0, 1, 0), unit(A(-0.3, 0, 1))]), mat=GREASE, wear=0.8)
        g.tube(smooth_path([c + A(-0.02, 0.10, 0.20), c + A(-0.10, 0.13, 0.32), c + A(-0.20, 0.13, 0.38)], 0.03), 0.010, 8, mat=STEEL)
        chain(g, [(14.86, 0.448, 0.035), (15.2, 0.448, 0.030), (15.62, 0.448, 0.045), (15.95, 0.448, 0.030), (16.18, 0.448, -0.05)])
        g.lathe([(0.12, 0), (0.12, 0.012), (0.095, 0.03), (0.080, 0.028), (0.078, -0.02)], A(16.18, 0.448, 0), UP, 28, wear=0.8)
    return g


def coils():
    """light mooring rope thrown down to starboard of the winch: long loose loops, both ends free"""
    g = Geo()
    r = np.random.default_rng(12)
    c = A(13.98, -1.30, 0)
    P = []
    ex = unit(A(0.62, -0.78, 0))
    ey = unit(A(0.78, 0.62, 0))
    for k in range(5):
        l, w = 0.40 + r.uniform(-0.06, 0.07), 0.21 + r.uniform(-0.05, 0.05)
        ph, dx, dy = r.uniform(-0.3, 0.3), r.uniform(-0.07, 0.07), r.uniform(-0.06, 0.06)
        for t in np.linspace(0, 2 * np.pi, 15)[:-1]:
            P.append(
                c
                + ex * (l * np.cos(t + ph) + dx + r.normal(0, 0.010))
                + ey * (w * np.sin(t + ph) * (1 + 0.25 * np.cos(t)) + dy + r.normal(0, 0.010))
                + UP * (0.019 + 0.030 * min(k, 3) * (0.35 + 0.65 * np.sin(t * 1.5 + k) ** 2))
            )
    P = (
        [A(14.36, -0.62, 0.02), A(14.42, -0.78, 0.02), A(14.50, -0.95, 0.02)]
        + P
        + [A(13.74, -1.10, 0.05), A(13.52, -1.18, 0.022), A(13.38, -1.34, 0.019), A(13.42, -1.50, 0.019)]
    )
    g.tube(smooth_path(P, 0.022), 0.0165, 10)
    g.lathe([(0.020, 0), (0.022, 0.03), (0.019, 0.06)], P[-1], unit(P[-1] - P[-2]), 12)
    q = np.array(
        [(13.78, -0.12, 0.020), (13.60, -0.20, 0.019), (13.485, -0.36, 0.019), (13.52, -0.58, 0.019), (13.62, -0.80, 0.019), (13.60, -1.02, 0.019)]
    )
    g.tube(smooth_path(q, 0.022), 0.0165, 10)
    g.tube(smooth_path(q * [1, 1, 1] + A(-0.045, 0.02, 0.004) + r.normal(0, 0.006, q.shape) * [1, 1, 0], 0.022), 0.0165, 10)
    g.tube(smooth_path(q + A(-0.020, 0.01, 0.034), 0.022), 0.0165, 10)
    return g


def canvas_piece(name):
    f = G.HERE + f"ref/canvas_{name}.npz"
    if not os.path.exists(f):
        print("no", f)
        return None
    q = np.load(f)
    g = Geo()
    g.add(q["V"], q["Q"])
    return g


def build(put, K, E):
    from parts_gundeck import switch

    S = ["PAINT", "EDGE", "DARK", "STEEL", "GREASE", "CLEAN"]
    Cn = "WINDLASS"
    put("WINDLASS", machine(), ["MACH"] + S[1:], Cn, 0.0025, edge=True)
    put("WINDLASS_CASING", casing(), ["COVER"] + S[1:], Cn, 0.003, edge=True)
    put("WINDLASS_GUARD", guard(), ["GUARD"] + S[1:5] + ["COVER"], Cn, 0.002, edge=True)
    put("WINDLASS_BRACKET", bracket(), ["COVER"] + S[1:], Cn, 0.002, edge=True)
    put("WINDLASS_STBD", right_side(), ["MACH"] + S[1:5] + ["COVER", "RAILP"], Cn, 0.0025, edge=True)
    put("CHAIN_STOPPER", stopper(), S, Cn, 0.0025, edge=True)
    put("WINDLASS_WIRE_PORT", rope_on_drum(0.985, 0.660, 0.300, 0.026, 2, 3), ["ROPEG"], Cn, weighted=False)
    put("WINDLASS_ROPE_STBD", rope_on_drum(-0.280, -0.432, 0.245, 0.038, 3, 5), ["ROPE"], Cn, weighted=False)
    o = put("DRUM_HOSE", pipe_end(), S, Cn, 0.002, edge=True)
    if o:
        switch(o, E["ROOT"], False)
    o = put("ROPE_COILS", coils(), ["ROPE"], Cn, weighted=False)
    if o:
        switch(o, E["ROOT"], False)
    import cloth_mesh as CM

    for n in ("drum", "roll", "drape", "sheet"):
        f = G.HERE + f"ref/canvas_{n}.npz"
        if os.path.exists(f):
            o = CM.cloth_object(
                put, f"CANVAS_{n.upper()}", f, [{"drum": "CANVASL", "sheet": "CANVASM", "roll": "CANVASM", "drape": "DRAPE"}[n]], Cn, thick=0.003
            )
            switch(o, E["ROOT"], False)
