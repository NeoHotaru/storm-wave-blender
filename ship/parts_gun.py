"""The covered gun: two canvas covers (cover_sim.py), ropes laid on the finished cloth, loose flaps at the neck, barrel with canvas sleeve (own object, origin at the trunnion)."""

import bpy, os, numpy as np, geom as G, cloth_mesh as CM
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from lib import *

R = G.HERE + "ref/"
UP = A(0, 0, 1)
TR = np.array(G.TRUNNION)
AXC = A(6.12, 0.06, 0)
_m = np.load(G.ROOT + "ref/motion.npz")
M0, E0 = _m["M0"], _m["E0"]
ray = lambda u, v: unit(M0.T @ A((u - 312.5) / 506.612, (v - 179.5) / 506.612, 1.0))
from ropes import ROPE0, ROPE1, ROPE2, ROPE2B
from parts_gundeck import switch


class Skin:
    """surface of the finished covers in one state: ray casting, loops around the neck"""

    def __init__(s, parts):
        s.V = np.vstack([p[0] for p in parts])
        o = np.cumsum([0] + [len(p[0]) for p in parts])
        s.Q = np.vstack([p[1] + k for p, k in zip(parts, o)])
        s.t = BVHTree.FromPolygons([tuple(v) for v in s.V], [tuple(q) if q[2] != q[3] else tuple(q[:3]) for q in s.Q.tolist()], epsilon=0.0)

    def cast(s, uv, off=0.004, maxd=20.0, near=0.0):
        o = []
        c = (s.V - E0) @ M0.T
        q = np.c_[c[:, 0] / c[:, 2] * 506.612 + 312.5, c[:, 1] / c[:, 2] * 506.612 + 179.5]
        for u, v in np.atleast_2d(uv):
            d = ray(u, v)
            p, n, i, _ = s.t.ray_cast(Vector(E0), Vector(d), maxd)
            k = ((q - [u, v]) ** 2).sum(1)
            j = int(np.argmin(k + 1e-3 * c[:, 2]))
            o.append(np.array(p) - d * off if p is not None else (s.V[j] - d * off + A(0, 0, 0.003) if k[j] < near**2 else np.full(3, np.nan)))
        return np.array(o)

    def loop(s, zf, off, n=120, c=AXC, rmax=1.6, smooth=2, a0=0.0, span=2 * np.pi, dz=0.0):
        """closed line at height zf(x, y) + dz, found by rays from outside towards the axis, bridging the small folds"""
        a = a0 + np.arange(n) * span / n
        r = np.full(n, 0.5)
        for k in range(3):
            z = zf(c[0] + r * np.cos(a), c[1] + r * np.sin(a)) + dz
            rr = []
            for q, h in zip(a, z):
                d = A(np.cos(q), np.sin(q), 0)
                p, _, _, _ = s.t.ray_cast(Vector(A(c[0], c[1], h) + d * rmax), Vector(-d), rmax)
                rr.append(np.nan if p is None else np.hypot(p[0] - c[0], p[1] - c[1]))
            r = np.array(rr)
            ok = ~np.isnan(r)
            r = np.interp(np.arange(n), np.flatnonzero(ok), r[ok], period=n) if span > 6 else np.interp(np.arange(n), np.flatnonzero(ok), r[ok])
        w = np.stack([np.roll(r, j) for j in range(-5, 6)])
        r = np.maximum(r, w.max(0) * 0.85 + r * 0.15) if smooth else r
        for _ in range(smooth):
            r = (np.roll(r, 1) + 2 * r + np.roll(r, -1)) / 4
        r = r + off
        x, y = c[0] + r * np.cos(a), c[1] + r * np.sin(a)
        return np.c_[x, y, zf(x, y) + dz]


def tubes(paths, r, n=8, closed=False):  # the same tube along two or more state paths -> vertex sets + faces
    o = []
    for P in paths:
        g = Geo()
        g.tube(P, r, n, closed=closed)
        o.append(np.vstack(g.V))
    F = []
    for f in g.F:
        F.append(f if f.shape[1] == 4 else np.array([[*f[0][[0, i, i + 1]], f[0][i + 1]] for i in range(1, f.shape[1] - 1)]))
    return o, np.vstack(F), np.vstack(g.U)


class Bundle:
    """collects tubes with two states into one keyed object"""

    def __init__(s):
        s.V, s.F, s.U, s.n = [[], []], [], [], 0

    def add(s, PA, PB, r, n=8, closed=False):
        (a, b), F, U = tubes([PA, PB], r, n, closed)
        s.V[0].append(a)
        s.V[1].append(b)
        s.F.append(F + s.n)
        s.U.append(U)
        s.n += len(a)

    def put(s, put, name, mats, coll, root, **k):
        V = [np.vstack(q) for q in s.V]
        F = np.vstack(s.F)
        ob = CM.keyed(put, name, V, F, {"wear": np.zeros(len(V[0]))}, mats, coll, root, **k)
        if ob:
            u = np.vstack(s.U)
            me = ob.data
            L = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", L)
            me.uv_layers[0].data.foreach_set("uv", u[L].astype(np.float32).ravel())
        return ob


def flap(edge, d0, depth, n=(16, 22), seed=0, curl=0.05):
    """loose canvas corner: picture outline (left border, right border from the tip down) laid at distance d0 from the eye, with a soft curl"""
    r = np.random.default_rng(seed)
    L, Rr = (resample(np.array(q, float), n=n[1]) for q in edge)
    w = np.linspace(0, 1, n[0])
    V = []
    for j in range(n[1]):
        t = j / (n[1] - 1)
        for k in w:
            p = L[j] * (1 - k) + Rr[j] * k
            d = (
                d0
                + depth * t
                - curl * np.sin(np.pi * k) * (0.35 + 0.65 * t)
                + 0.012 * np.sin(7 * k + 4 * t + seed) * t
                + 0.010 * np.sin(3 * k - 9 * t + 2 * seed)
            )
            V.append(E0 + ray(*p) * d)
    V = np.array(V)
    i = np.arange(n[0] - 1)
    Q = np.vstack([np.c_[j * n[0] + i, j * n[0] + i + 1, (j + 1) * n[0] + i + 1, (j + 1) * n[0] + i] for j in range(n[1] - 1)])
    N = CM.vnormals(V, Q)
    return (V, Q if (N * (E0 - V)).sum(1).mean() > 0 else Q[:, ::-1])


def barrel():
    """in trunnion axes, x along the barrel"""
    g = Geo()
    X = A(1, 0, 0)
    o = A(0, 0, 0)
    r = np.random.default_rng(5)
    PAINT, EDGE, DARK, STEEL, CAN, LASH = range(6)
    g.lathe(
        [(0.050, 0.30), (0.050, 0.60), (0.043, 0.70), (0.041, 1.10), (0.0385, 1.55), (0.0385, 1.60), (0.045, 1.605), (0.046, 1.70), (0.040, 1.705)],
        o,
        X,
        28,
        wear=0.35,
    )
    g.lathe([(0.047, 1.690), (0.050, 1.695), (0.050, 1.755), (0.043, 1.766)], o, X, 24, mat=DARK)  # tube, flash hider, black muzzle cap
    c = A(0, 0.004, -0.066)
    g.lathe(
        [(0.036, 0), (0.036, 0.172), (0.034, 0.184), (0.026, 0.194), (0.010, 0.198)], c + A(0.79, 0, 0), X, 24, wear=0.2
    )  # light round end of the recoil piston below the tube
    return g


def muff():
    """canvas sleeve over barrel root and piston, open at the front; A: snug and tied at the hood, B: washed loose, hangs from its front tie like a lampshade.  -> [VA, VB], faces, materials"""
    n, m = 44, 56
    a = np.arange(n) * 2 * np.pi / n
    x = np.linspace(0.40, 0.872, m)
    o = []
    for st in "AB":
        R0 = np.interp(
            x,
            [0.40, 0.47, 0.56, 0.70, 0.82, 0.862, 0.872],
            [0.058, 0.063, 0.070, 0.075, 0.076, 0.075, 0.070] if st == "A" else [0.138, 0.130, 0.119, 0.104, 0.090, 0.084, 0.079],
        )[:, None] * np.ones(n)
        amp = (
            np.interp(x, [0.40, 0.47, 0.60, 0.80, 0.872], [0.7, 0.5, 0.28, 0.25, 0.30])
            if st == "A"
            else np.interp(x, [0.40, 0.60, 0.80, 0.872], [1.9, 1.5, 0.7, 0.3])
        )[:, None]
        fold = (
            0.006 * np.sin(5 * a[None] + 3.1 * np.sin(9 * x)[:, None] + 6 * x[:, None])
            + 0.0045 * np.sin(9 * a[None] - 14 * x[:, None])
            + 0.004 * np.sin(2 * a[None] + 21 * x[:, None])
            if st == "A"
            else 0.006 * np.sin(6 * a[None] + 1.2 * np.sin(5 * x)[:, None]) + 0.004 * np.sin(11 * a[None] + 2.0 * x[:, None] + 1)
        )
        R1 = R0 + fold * amp
        z = -0.010 * np.sin(np.pi * np.clip((x - 0.45) / 0.42, 0, 1)) - 0.010 - (0 if st == "A" else 0.045 * ((0.872 - x) / 0.47) ** 1.5)
        rows = (
            [(0.62, R1[0] * (0.75 if st == "A" else 0.70), z[12]), (0.50, R1[0] * 0.85, z[6]), (0.406, R1[0] - 0.008, z[0])]
            + [(x[k], R1[k], z[k]) for k in range(m)]
            + [(0.866, R1[-1] - 0.010, z[-1]), (0.80, R1[-1] - 0.012, z[-1]), (0.70, R1[-1] * 0.8, z[-1])]
        )
        o.append(np.vstack([np.c_[np.full(n, q[0]), q[1] * np.cos(a), q[1] * np.sin(a) + q[2]] for q in rows]))
    M = m + 6
    i = np.arange(n)
    j = (i + 1) % n
    F = np.vstack([np.c_[q * n + i, q * n + j, (q + 1) * n + j, (q + 1) * n + i] for q in range(M - 1)])
    mt = np.repeat([1 if q < 2 or q > m + 2 else 0 for q in range(M - 1)], n)
    return o, F, mt


def after_wave(put, C, root, D):
    """film files 1141 .. 1190: hem of the drawn-in cover lies on the front end of the ribbed platform, a loose rope runs over it from the corner of the hatch and back"""
    yk, xk = [-0.55, -0.20, 0.04, 0.17, 0.30, 0.42, 0.64, 0.75, 0.80], [6.26, 6.23, 6.20, 6.18, 6.13, 6.10, 6.12, 6.145, 6.19]
    zs = 2.670
    y = np.linspace(-0.55, 0.765, 60)
    t = np.linspace(0, 1, 9)
    n, m = len(y), len(t)
    xb = np.interp(y, yk, xk) - 0.010
    V = np.array(
        [
            [
                (6.318 * (1 - q) + a * q),
                b + 0.010 * np.sin(9 * b + 4 * q),
                zs
                + 0.006
                + 0.040 * (1 - q) ** 3
                + 0.013 * np.sin(np.pi * q) * (1 + np.sin(b * 31.0 + 2.2 * np.sin(b * 9.0) + 1.5 * q)) * 0.8
                + 0.004 * q,
            ]
            for b, a in zip(y, xb)
            for q in t
        ]
    )
    i = np.arange(m - 1)
    Q = np.vstack([np.c_[k * m + i, k * m + i + 1, (k + 1) * m + i + 1, (k + 1) * m + i] for k in range(n - 1)])
    Q = Q if CM.vnormals(V, Q)[:, 2].mean() > 0 else Q[:, ::-1]
    Vs, F, h = CM.sheet([V], Q, 0.0035, 1, smooth=0)
    o = CM.keyed(put, "GUN_HEM_AFTER", Vs, F, {"hem": h, "wear": np.clip(1 - h / 0.03, 0, 1) * 0.5}, ["CANVAS"], C, root, **D)
    o and switch(o, root, True)
    r = 0.0125
    z = zs + r + 0.001
    P = [
        (6.03, 1.110, 2.842),
        (6.055, 1.055, 2.845),
        (6.12, 0.965, 2.775),
        (6.19, 0.850, 2.705),
        (6.185, 0.785, z + 0.004),
        (6.145, 0.745, z),
        (6.12, 0.64, z),
        (6.10, 0.42, z),
        (6.13, 0.30, z),
        (6.18, 0.17, z),
        (6.20, 0.04, z),
        (6.19, -0.12, z),
        (6.11, -0.26, z),
        (5.99, -0.22, z),
        (5.93, -0.02, z),
        (5.935, 0.22, z),
        (5.885, 0.46, z),
        (5.855, 0.64, z),
        (5.845, 0.738, z),
        (5.842, 0.772, z - 0.030),
        (5.840, 0.776, 2.52),
        (5.835, 0.775, 2.40),
    ]
    g = Geo()
    g.tube(smooth_path(np.array(P, float), 0.02), r, 9)
    o = put("GUN_ROPE_AFTER", g, ["LASH"], C, weighted=False, **D)
    o and switch(o, root, True)


def build(put, K, E):
    C, D, root = "GUN", dict(deck=True), E["ROOT"]
    f = lambda k, s: R + f"cover_{k}_{s}.npz"
    S = ["GUNMETAL", "EDGE", "DARK", "STEEL", "CANVASM", "LASH"]
    skin = {}
    for s in "AB":
        lo, ho = np.load(f("low", s)), np.load(f("hood", s))
        skin[s] = (Skin([(lo["V"], lo["Q"]), (ho["V"], ho["Q"])]), lo, ho)
    CM.cloth_object(put, "GUN_COVER_LOW", [f("low", "A"), f("low", "B")], ["CANVAS"], C, root, thick=0.003, **D)
    CM.cloth_object(put, "GUN_COVER_HOOD", [f("hood", "A"), f("hood", "B")], ["CANVASH"], C, root, thick=0.003, **D)
    kA, kB = skin["A"][0], skin["B"][0]
    B = Bundle()
    vis = kA.cast(
        resample(
            np.array(
                [
                    (583.4, 286.5),
                    (585.4, 290),
                    (588.2, 293.2),
                    (591.6, 297.4),
                    (595.2, 301.4),
                    (599, 305.3),
                    (603, 309),
                    (607.5, 313),
                    (612, 316.4),
                    (618, 318.9),
                    (624, 319.4),
                    (630, 319.6),
                    (645, 320.1),
                    (654, 319.6),
                    (662, 318.4),
                    (670, 316.4),
                ],
                float,
            ),
            n=44,
        ),
        0.024,
    )
    vis = vis[~np.isnan(vis[:, 0])]  # neck rope: the visible part lies exactly on its line in the picture, the hidden part follows ropes.py
    va = np.degrees(np.arctan2(vis[:, 1] - AXC[1], vis[:, 0] - AXC[0])) % 360
    o = np.argsort(va)
    va, vis = va[o], vis[o]
    ga = np.arange(120) * 3.0
    wv = np.clip((ga - va[0]) / 9 + 1, 0, 1) * np.clip((va[-1] - ga) / 9 + 1, 0, 1)
    wv = (wv * wv * (3 - 2 * wv))[:, None]
    vp = np.stack([np.interp(ga, va, vis[:, i]) for i in range(3)], 1)
    for dz, rr in ((0.010, 0.0075), (-0.008, 0.0075)):
        PA = kA.loop(ROPE1, 0.003, dz=dz) * (1 - wv) + (vp + UP * dz) * wv
        for _ in range(2):
            PA = (np.roll(PA, 1, 0) + 2 * PA + np.roll(PA, -1, 0)) / 4
        B.add(PA, kB.loop(ROPE1, 0.003, dz=dz), rr, 8, True)  # neck rope, two turns
    B.add(
        kA.loop(ROPE2, -0.22, dz=-0.004, smooth=3), kB.loop(ROPE2B, 0.006, c=A(6.68, -0.08, 0)), 0.0085, 8, True
    )  # second rope: in the fold, after the wave down at the platform edge
    a = np.linspace(0, 1, 26)[:, None]
    pic = lambda q, st, off=0.003: st.cast(resample(np.array(q, float), n=26), off, near=4.0)
    fill = lambda P: np.stack([np.interp(np.arange(len(P)), np.flatnonzero(~np.isnan(P[:, 0])), P[~np.isnan(P[:, 0]), k]) for k in range(3)], 1)
    sm = lambda P: np.vstack([P[:1], (P[:-2] + 2 * P[1:-1] + P[2:]) / 4, P[-1:]])
    end = [(591.8, 296), (591.6, 300), (590.4, 305), (587.5, 310.5), (583.4, 317)]
    B.add(sm(fill(pic(end, kA))), sm(fill(pic([(u - 1.5, v) for u, v in end], kB))), 0.0048, 6)  # loose rope end
    seam = [
        (589.5, 251.2),
        (594, 249.6),
        (600, 250.0),
        (606, 252.6),
        (612, 256.4),
        (618, 260.4),
        (622, 264.0),
        (627, 269.5),
        (631, 274),
        (634.5, 278.5),
    ]
    P = sm(fill(pic(seam, kA, 0.0065)))
    ho = skin["A"][2]
    hA, hB, hQ = ho["V"], skin["B"][2]["V"], ho["Q"]
    near = np.array([((hA - p) ** 2).sum(1).argmin() for p in P])
    PB = hB[near] + (P - hA[near]) * 0.3
    B.add(P, sm(sm(PB)), 0.0046, 6)  # cord over the hood
    ko = lambda st: st.loop(ROPE1, 0.010, n=120)[14]
    kn = [ko(kA), ko(kB)]
    t = np.linspace(0, 1, 30)
    kx = lambda c: c + np.c_[0.016 * np.cos(14 * t), 0.013 * np.sin(14 * t) + 0.004, 0.018 * np.sin(9 * t + 0.5)]
    B.add(kx(kn[0]), kx(kn[1]), 0.0065, 6)  # knot
    lo = [skin[s][1] for s in "AB"]
    tie = lo[0]["ties"]
    for q in tie:  # hem ties down to the platform edge
        c = [l["V"][q] for l in lo]
        if min(abs(c[0][1]), abs(c[1][1])) < 0.30 and 5.1 < c[0][0] < 7.1:
            continue
        ex_ = c[0][0]
        e = (
            A(np.clip(ex_, 4.95, 6.28), np.sign(c[0][1]) * (np.interp(ex_, [G.SLAB[0], G.SLAB[1]], [G.SLAB[3], G.SLAB_FRONT]) + 0.003), 2.625)
            if ex_ < 6.32
            else A(
                G.GUN_AXIS[0] + 0.462 * np.cos(np.arctan2(c[0][1] - G.GUN_AXIS[1], ex_ - G.GUN_AXIS[0])),
                G.GUN_AXIS[1] + 0.462 * np.sin(np.arctan2(c[0][1] - G.GUN_AXIS[1], ex_ - G.GUN_AXIS[0])),
                2.645,
            )
        )
        B.add(
            sag(c[0] + UP * 0.010, e, 0.006, 9),
            sag(
                c[1] + UP * 0.012,
                e + A(0, np.sign(c[0][1]) * 0.006, 0) if np.linalg.norm(c[1] - e) < 0.34 else c[1] + A(-0.13, 0.05 * np.sign(c[1][1]), -0.004),
                0.004,
                9,
            ),
            0.0045,
            6,
        )
    B.put(put, "GUN_LASHINGS", ["LASH"], C, root, **D)
    T = Bundle()  # eyelets along the free hem of the hood
    sk, hv = skin["A"][2]["skirt"], [skin[s][2]["V"] for s in "AB"]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(hv[0][sk], axis=0), axis=1))]
    idx = [int(np.abs(s - q).argmin()) for q in np.arange(0.08, s[-1] - 0.05, 0.17)]
    Nn = [CM.vnormals(v, hQ) for v in hv]
    ed = CM.topo(hQ)[0]
    nb = {}
    for i, j in ed:
        nb.setdefault(i, []).append(j)
        nb.setdefault(j, []).append(i)
    bset = set(sk.tolist())
    for q in idx:
        i = sk[q]
        inn = [j for j in nb[i] if j not in bset]
        if not inn:
            continue
        j = inn[0]
        rings = []
        for v, N in zip(hv, Nn):
            n = N[j]
            c = v[i] * 0.1 + v[j] * 0.9 + n * 0.0045
            x = unit(np.cross(n, A(0.3, 0.2, 0.9)))
            y = np.cross(n, x)
            w = np.arange(12) * 2 * np.pi / 12
            rings.append(c + 0.0125 * (np.cos(w)[:, None] * x + np.sin(w)[:, None] * y))
        T.add(rings[0], rings[1], 0.0036, 6, True)
    T.put(put, "GUN_EYELETS", ["CANVASH"], C, root, **D)
    fl = [
        [
            flap(
                ([(571.0, 291.5), (570.3, 297), (569.2, 303), (567.5, 311)], [(571.4, 291.3), (574.8, 296.5), (579, 303.5), (584, 312)]),
                8.70,
                -0.16,
                seed=1,
            ),
            flap(
                ([(576.2, 292.5), (575.8, 297), (576.4, 303), (577.5, 311)], [(576.6, 292.3), (580, 297), (584, 303.5), (588, 312)]),
                8.66,
                -0.13,
                seed=1,
            ),
        ],
        [
            flap(
                ([(578.6, 285.5), (577.2, 291), (578, 299), (579, 308)], [(583.5, 283.6), (587.5, 287.5), (590.8, 297), (590.2, 309)]),
                8.60,
                -0.10,
                seed=2,
            )
        ]
        * 2,
    ]
    for k, ((V, Q), (VB, _)) in enumerate(fl):
        Vs, F, h = CM.sheet([V, VB], Q, 0.0035, 2, smooth=0)
        CM.keyed(put, f"GUN_FLAP_{k + 1}", Vs, F, {"hem": h, "wear": np.clip(1 - h / 0.03, 0, 1) * 0.5}, ["CANVASH"], C, root, **D)
    q = kA.cast([(586.6, 298.6)], 0.02)[0]
    e = Geo()
    d = ray(586.6, 298.6)
    c = E0 + d * (8.60 - 0.10 * 0.62 - 0.045)
    w = np.arange(14) * 2 * np.pi / 14
    x = unit(np.cross(d, UP))
    y = np.cross(d, x)
    e.tube(c + 0.013 * (np.cos(w)[:, None] * x + np.sin(w)[:, None] * y), 0.0045, 7, closed=True, mat=0)
    e.lathe([(0.011, 0), (0.011, 0.003)], c - d * 0.002, d, 14, mat=1)
    put("GUN_FLAP_EYELET", e, ["STEEL", "DARK"], C, weighted=False, **D)
    if os.path.exists(R + "cover_core.npz"):
        q = np.load(R + "cover_core.npz")
        g = Geo()
        g.add(q["V"], q["F"])
        o = put("GUN_CORE", g, ["CANVAS"], C, weighted=False, **D)
        o and switch(o, root, False)
    after_wave(put, C, root, D)
    b = put("GUN_BARREL", barrel(), S, C, 0.002, edge=True, **D)
    if b:  # origin at the trunnion, elevation = -0.9 deg + 45.4 deg * gun_pose
        V, F, mt = muff()
        mo = CM.keyed(put, "GUN_MUFF", V, F, {"wear": np.zeros(len(V[0]))}, ["MUFF", "DARK"], C, root, **D)
        if mo:
            mo.data.polygons.foreach_set("material_index", mt.astype(np.int32))
            mo.parent = b
            mo.matrix_parent_inverse.identity()
            mo.matrix_basis.identity()
        b.location = TR
        b.rotation_mode = "XYZ"
        CM.drive(b, "rotation_euler", root, "gun_pose", f"-radians({G.BARREL_A} + {G.BARREL_B - G.BARREL_A:.3f} * a)", 1)
