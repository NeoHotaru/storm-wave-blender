"""Hull outside, bulwark with stays, stringers, rail, end plates and fairleads, foredeck, deck edge railing."""

import numpy as np, geom as G
from lib import *

M1 = A(1, -1, 1)
PAINT, EDGE, DARK, STEEL = 0, 1, 2, 3  # slots of PAINT objects: grey paint, worn edge (bevel faces), black, bare steel
RING = 0.645  # height of the ring chock along the plating
OPEN_S = (3.52, 4.52)  # shoulder opening along the deck edge (between stay 4 and 5 from the tip)


def slot_outline(sg):  # opening in the plating behind the shoulder chock (traced: dark patches beside the brace)
    q = np.array([(3.95, 0.03), (4.13, 0.03), (4.25, 0.41), (4.06, 0.46), (3.87, 0.555), (3.77, 0.51), (3.79, 0.30)])
    c = q.mean(0)
    r = resample(np.vstack([q, q[:1]]), n=57)[:-1]
    r = np.array([np.roll(r, i, 0)[:3].mean(0) for i in range(len(r))])
    r = np.array([np.roll(r, i, 0)[:3].mean(0) for i in range(len(r))])
    return (r if sg > 0 else r[::-1]) * [sg, 1]


def slant(s):
    return np.linalg.norm(G.rail(s) - G.deck_edge(s), axis=1)


def on_plate(ab, off=0.0):  # (signed s, metres up the plating) -> 3D, off = inboard offset
    ab = np.atleast_2d(ab)
    s = np.abs(ab[:, 0])
    h = ab[:, 1] / np.maximum(slant(s), 1e-6)
    P = G.plating(s, h) + G.inward(s) * np.reshape(off, (-1, 1))
    P[:, 1] *= np.where(ab[:, 0] < 0, -1, 1)
    return P


def hull():
    s = np.unique(np.r_[np.linspace(0, 1.5, 50), np.linspace(1.5, G.S_PLATE, 130), np.linspace(G.S_PLATE, G.S_END, 90)])
    z = np.r_[np.linspace(0, -6.5, 66), np.linspace(-6.5, G.KEEL, 24)[1:]]
    n3 = np.c_[G.normal_in(s), np.zeros(len(s))]
    n3[0] = (-1, 0, 0)
    P = np.array([G.hull(s, q) - n3 * 0.012 for q in z])
    P[:, 0, 1] = 0
    P[:, :, 1] = np.maximum(P[:, :, 1], 0)
    m, k = P.shape[:2]
    V = np.vstack([P.reshape(-1, 3), (P * M1).reshape(-1, 3)])
    i = np.arange(m * k).reshape(m, k)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    F = np.vstack([np.c_[a, b, c, d], np.c_[a, d, c, b] + m * k])
    F = np.where(np.isin(F, i[:, 0] + m * k), F - m * k, F)
    keel = np.vstack([np.c_[i[-1, :-1], i[-1, 1:], i[-1, 1:] + m * k, i[-1, :-1] + m * k][1:]])
    keel[keel == i[-1, 0] + m * k] = i[-1, 0]
    F = np.vstack([F, keel[:, ::-1]])
    return Geo().add(V, F)


def bulwark():
    g = Geo()
    S1 = G.S_PLATE - 0.03
    a = np.linspace(-S1, S1, 500)
    bot = np.c_[a, np.zeros(500)]
    top = np.c_[a[::-1], slant(np.abs(a[::-1]))]
    outer = np.vstack([bot, top])
    H = []
    H.append(rrect(0.74, 0.44, 0.05, 4, (0, 0.25)))  # recess at the stem
    H.append(circle(0.215, 36, (0, RING), 0.125))  # ring chock
    for sg in (1, -1):
        H.append(slot_outline(sg))
        for s in (6.4, 8.9):
            H.append(rrect(0.13, 0.042, 0.020, 4, (sg * s, 0.045)))  # limber holes
    gx, gy = np.meshgrid(np.arange(-S1 + 0.03, S1, 0.045), np.arange(0.04, 2.2, 0.045))
    gx = gx + (np.arange(gx.shape[0])[:, None] % 2) * 0.0225
    v, T = cdt_sheet(outer, H, np.c_[gx.ravel(), gy.ravel()], 0.024)
    ss = np.r_[-G.STAY_S[::-1], G.STAY_S]
    r = np.random.default_rng(4)
    amp = r.uniform(-0.0045, 0.0045, (len(ss) + 1, 3))  # plates between stays are never quite flat

    def dent(q):
        k = np.searchsorted(ss, q[:, 0])
        lo, hi = np.r_[-S1, ss][k], np.r_[ss, S1][k]
        u = np.clip((q[:, 0] - lo) / (hi - lo), 0, 1)
        h = q[:, 1] / np.maximum(slant(np.abs(q[:, 0])), 0.02)
        e = np.array([0, G.STRINGER[1][0], G.STRINGER[0][0], 1.0])
        j = np.clip(np.searchsorted(e, h) - 1, 0, 2)
        w = np.clip((h - e[j]) / (e[j + 1] - e[j]), 0, 1)
        return amp[k, j] * np.sin(np.pi * u) * np.sin(np.pi * w)

    V, F = shell(v, T, lambda q: on_plate(q, dent(q)), lambda q: on_plate(q, dent(q) - 0.012))
    hh = np.tile(v[:, 1], 2)
    wear = np.clip(1 - hh / 0.18, 0, 1) * 0.6
    g.add(V, [f[:, ::-1] for f in F], wear=wear)
    for L in H[:2]:  # rolled bars around the big openings
        P = on_plate(np.vstack([L]), -0.004)
        g.tube(resample(np.vstack([P, P[:1]]), n=len(L) * 2 + 1)[:-1], 0.016, 8, closed=True, wear=0.5)
    return g


def stringers():
    g = Geo()
    e = G.STAY_S[-1] - 0.02
    for (h, D), spans in (
        (G.STRINGER[0], [(-e - 0.17, e + 0.17)]),
        (G.STRINGER[1], [(-e, -G.STAY_S[5] - 0.03), (-G.STAY_S[4] + 0.03, G.STAY_S[4] - 0.03), (G.STAY_S[5] + 0.03, e)]),
    ):
        for lo, hi in spans:
            a = np.linspace(lo, hi, int((hi - lo) / 0.05) + 2)
            L = slant(np.abs(a))
            P = on_plate(np.c_[a, L * h + 0.078], 0.001)
            Q = on_plate(np.c_[a, L * h + 0.078], 1.0) - P
            X = unit(Q)
            t = unit(np.gradient(P, axis=0))
            Y = np.cross(t, X)
            Y *= np.sign(Y[:, 2:3])
            d = D * np.clip((np.abs(a)[:, None] + 0.55) / 0.9, 0.75, 1.0)[:, 0]
            tl, hl = np.radians(30), 0.070
            pr = [
                (np.full(len(a), -0.002), -0.005),
                (d, -0.005),
                (d - hl * np.sin(tl), -0.005 - hl * np.cos(tl)),
                (d - hl * np.sin(tl) + 0.009, -0.009 - hl * np.cos(tl)),
                (d + 0.009, 0.005),
                (np.full(len(a), -0.002), 0.005),
            ]  # angle bar: shelf with a toe that hangs down and catches no sky
            V = np.stack([P + X * np.reshape(x, (-1, 1)) + Y * y for x, y in pr], 1).reshape(-1, 3)
            m, n = len(pr), len(a)
            i = np.arange(m)
            j = (i + 1) % m
            F = np.vstack([np.c_[q * m + i, q * m + j, (q + 1) * m + j, (q + 1) * m + i] for q in range(n - 1)])
            s = 1 if np.einsum("ij,ij->", np.cross(t, X), Y) > 0 else -1
            c = [list(i[::-1]), list(i + (n - 1) * m)]
            g.add(V, [F, *c] if s > 0 else [F[:, ::-1], *[q[::-1] for q in c]], wear=0.15)
            am = (a[1:] + a[:-1]) / 2
            mt = np.where(am > (2.6 if h > 0.4 else 2.0), 0, np.where(np.abs(am) < 1.4, 4, 6) if h > 0.4 else 5)
            g.M[-3] = np.stack([mt, mt, mt, mt, 0 * mt, 0 * mt], 1).ravel()  # underside and toe: dirty, never washed by rain
    return g


def stays():
    g = Geo()
    for sg in (1, -1):
        for i in range(9):
            T, B, P = (q * A(1, sg, 1) for q in (G.STAY_T[i], G.STAY_B[i], G.STAY_P[i]))
            ex = unit((P - B) * A(1, 1, 0))
            ez = A(0, 0, 1)
            w = np.linalg.norm((P - B)[:2])
            dT, zT = np.linalg.norm((T - B)[:2]), T[2]
            q0, q1 = A(0.012, 0), A(dT - 0.085, zT - 0.035)
            r = 0.045
            sc = [(w - r + r * np.sin(t), r * np.cos(t)) for t in np.linspace(-np.pi / 2, 0, 6)]
            f = lambda z: q0 + (q1 - q0) * z / q1[1]
            nt = i > 5
            nz = 0.235
            ez2 = 0.43
            web = (
                [tuple(q0), (w - r, 0)]
                + [(w - r * np.cos(t), r * np.sin(t)) for t in np.linspace(0, np.pi / 2, 6)][1:]
                + [(w + (dT - w) * r / zT, r), (dT - 0.012, zT - 0.03), tuple(q1)]
            )
            hole = circle(0.036, 14, f(nz) + A(0.075, 0), 0.028)
            g.plate([web], 0.010, B, ex, ez, wear=0.25)
            t = unit(A(*(q1 - q0)))
            side = np.cross(ex, ez)
            for z0, z1 in (
                ((0.0, nz - 0.034), (nz + 0.034, ez2 - 0.030), (ez2 + 0.030, q1[1])) if nt else ((0.0, q1[1]),)
            ):  # flange with a gap where the lashing eye sits
                a, b = f(z0), f(z1)
                c = (a + b) / 2 + A(-t[1], t[0]) * 0.006
                g.box(
                    B + ex * c[0] + ez * c[1],
                    (np.hypot(*(b - a)), 0.078, 0.012),
                    np.array([ex * t[0] + ez * t[1], side, np.cross(ex * t[0] + ez * t[1], side)]),
                    wear=0.35,
                )
            for zz in ((nz, ez2) if nt else ()):
                c = f(zz) + A(0.010, 0)
                a = np.linspace(0, 2 * np.pi, 15)[:-1]
                g.box(B + ex * (c[0] + 0.012) + ez * c[1], (0.030, 0.070, 0.064), np.array([ex, side, np.cross(ex, side)]), mat=DARK)
                g.tube(
                    B + ex * (c[0] - 0.012) + ez * (c[1] - 0.008) + (np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ez) * 0.032,
                    0.007,
                    6,
                    closed=True,
                    mat=DARK,
                )  # lashing eye with a black shackle
            g.box(
                B + ex * (w / 2 - 0.01) + ez * 0.006, (w + 0.06, 0.11, 0.012), np.array([ex, side, np.cross(ex, side)]), wear=0.3, mat=4
            )  # doubler on the deck
    return g


def rail():
    g = Geo()
    e = G.STAY_S[-1]
    a = np.r_[np.linspace(-e, -2.6, 70), np.linspace(-2.6, 2.6, 110)[1:-1], np.linspace(2.6, e, 70)]
    P = G.rail(np.abs(a))
    P[:, 1] *= np.where(a < 0, -1, 1)
    t = unit(np.gradient(P, axis=0))
    up = np.tile(A(0, 0, 1), (len(a), 1))
    X = unit(np.cross(t, up))
    q = on_plate(np.c_[a, slant(np.abs(a))], 1.0) - on_plate(np.c_[a, slant(np.abs(a))], 0.0)
    Y = unit(np.cross(X, t))
    Y = unit(Y + unit(q) * 0.25)
    X = np.cross(t, Y)
    th = np.linspace(0, 2 * np.pi, 17)[:-1]
    prof = np.c_[0.043 * np.cos(th) + 0.006, 0.046 * np.sin(th)]
    g.sweep(P - Y * 0.016, X, Y, prof, wear=0.25, mat=4)  # round pipe, light on top
    k = a < 1.6
    q0 = np.c_[a, slant(np.abs(a)) - 0.066][k]
    Pb = on_plate(q0, 0.008)
    n_ = unit(on_plate(q0, 1.0) - on_plate(q0, 0.0))
    g.sweep(
        Pb, n_, unit(np.cross(n_, t[k])), [(-0.010, -0.027), (0.010, -0.027), (0.010, 0.027), (-0.010, 0.027)], mat=5
    )  # joint under the pipe: always in its shade, dirty
    for sg in (1, -1):  # sloping end plates, wider to the foot
        n = 30
        w = np.linspace(0, 1, n)
        O, I = G.END_OUT(w) * A(1, sg, 1), G.END_IN(w) * A(1, sg, 1)
        o0, o1, i0, i1 = O[0], O[-1], I[0], I[-1]
        N = unit(np.cross(np.gradient(O, axis=0), I - O))
        N[0] = N[1]
        N *= np.sign(N[:, 2:3])
        V = np.vstack([O + N * 0.008, I + N * 0.008, O - N * 0.008, I - N * 0.008])
        k = np.arange(n - 1)
        f = lambda a, b: np.c_[a * n + k, a * n + k + 1, b * n + k + 1, b * n + k]
        F = np.vstack([f(0, 1), f(3, 2), f(1, 3), f(2, 0), [[0, n, 3 * n, 2 * n]], [[n - 1, 3 * n - 1, 4 * n - 1, 2 * n - 1]]])
        v = np.cross(V[F[9][1]] - V[F[9][0]], V[F[9][2]] - V[F[9][0]]) @ N[9]
        g.add(V, F if v > 0 else F[:, ::-1], wear=0.3)
        q = G.END_OUT(np.linspace(0, 0.62, 40)) * A(1, sg, 1)
        g.tube(
            q - (I[0] - O[0]) * 0.10, np.interp(np.linspace(0, 1, 40), [0, 0.5, 1], [0.043, 0.030, 0.012]), 14, wear=0.25, mat=4
        )  # the rail pipe runs on along the outer edge and thins out
        c = (o1 + i1) / 2
        g.box(c + A(-0.01, 0, 0.006), (0.10, 0.42, 0.012), wear=0.5)
        m0, m1 = (O[1] + I[1]) / 2, (O[-2] + I[-2]) / 2
        N = N[n // 2]
        web = [m0 - N * 0.03, m1 - N * 0.03, m1 - N * 0.03 + A(0.12, 0, 0), m0 + A(0.02, 0, -0.14)]  # stiffener behind the plate
        q = np.array(web)
        s = np.cross(q[1] - q[0], q[3] - q[0])
        s = unit(s) * 0.005
        V = np.vstack([q - s, q + s])
        F = np.array([(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        g.add(V, F, wear=0.2)
    return g


def fairlead_centre():
    g = Geo()
    L = circle(0.215, 40, (0, RING), 0.125)
    a = np.linspace(0, 2 * np.pi, 41)[:-1]
    c = A(0, RING)
    th = np.linspace(-0.35 * np.pi, 1.25 * np.pi, 12)
    rings = []  # cast ring: lip profile swept around the oval
    for t in th:
        off = 0.075 * np.sin(t) + 0.055
        gr = 0.045 - 0.062 * np.cos(t)
        rings.append(on_plate(np.c_[c[0] + (0.215 + gr) * np.cos(a), c[1] + (0.125 + gr) * np.sin(a)], off))
    R = np.array(rings)
    m, n = R.shape[:2]
    i = np.arange(n)
    j = (i + 1) % n
    F = np.vstack([np.c_[k * n + i, k * n + j, (k + 1) % m * n + j, (k + 1) % m * n + i] for k in range(m)])
    g.add(R.reshape(-1, 3), F, wear=0.8)
    v = R.reshape(-1, 3)[F]
    vol = np.einsum("ij,ij->", v[:, 0], np.cross(v[:, 1], v[:, 2]) + np.cross(v[:, 2], v[:, 3]))
    if vol < 0:
        g.F[-1] = g.F[-1][:, ::-1]
    d = rrect(0.92, 0.62, 0.10, 5, (0, RING + 0.01))
    P = on_plate(d, 0.004)
    Q = on_plate(d, 0.014)  # doubler plate under the ring (as a frame)
    B0, T0 = G.STAY_B[0], G.STAY_T[0]
    f = lambda y, q: A(B0[0] + (T0[0] - 0.085 - B0[0]) * q, y, (T0[2] - 0.035) * q)
    ex = A(0, 1, 0)
    up = unit(f(0, 1) - f(0, 0))
    nn = np.cross(ex, up)

    def bar(p, q, w=0.044, t=0.014, mt=4):
        d = q - p
        l = np.linalg.norm(d)
        d = d / l
        g.box((p + q) / 2, (l, w, t), np.array([d, unit(np.cross(nn, d)), nn]), wear=0.45, mat=mt)

    yb = abs(B0[1]) - 0.005
    bar(f(-yb, 0.155), f(yb, 0.155), 0.058)
    bar(f(-yb, 0.300), f(yb, 0.300), 0.030, mt=5)
    bar(f(-0.045, 0), f(-0.045, 0.300), 0.050, mt=7)
    [bar(f(y, 0.155), f(y, 0.300), 0.040, mt=1) for y in (0.262, 0.005, -0.250)]
    y = np.linspace(-yb, yb, 13)
    V = np.vstack(
        [np.array([f(q, 0.0) + A(0.006, 0, 0.003) for q in y]), on_plate(np.c_[y, np.full(13, 0.004)], 0.004) * A(1, 1, 0) + A(0, 0, 0.003)]
    )
    i = np.arange(12)
    g.add(
        V, [np.c_[i, i + 13, i + 14, i + 1] if np.cross(V[13] - V[0], V[14] - V[0])[2] > 0 else np.c_[i, i + 1, i + 14, i + 13]], mat=6
    )  # the deck behind the bars never sees the sky: black with wet dirt
    pocket(g, circle(0.205, 28, (0, RING), 0.115), m_=5)
    q0 = on_plate([(0.10, G.STRINGER[0][0] * float(slant(np.array([0.0]))[0]) - 0.055)], 0.06)[0]
    g.box(q0, (0.10, 0.05, 0.10), wear=0.4)
    g.box(q0 + A(-0.04, 0, -0.055), (0.06, 0.07, 0.05), mat=DARK)
    pocket(g, rrect(0.74, 0.44, 0.05, 4, (0, 0.25)))  # black recess behind the bars
    return g


def pocket(g, L, depth=0.075, m_=2):
    """recess behind an opening of the plating (L = outline in plating coordinates): black inside, closed on the outer side by a casing in ship's paint that follows the plating"""
    L = np.asarray(L)
    c = L.mean(0)
    m = len(L)
    i = np.arange(m)
    j = (i + 1) % m
    q = np.c_[i, j, j + m, i + m]
    n = -G.inward(abs(c[0]))[0] * A(1, np.sign(c[0]) or 1, 1)

    def wall(X0, X1, inside, **k):
        mid = X0.mean(0)
        w = np.cross(X0[1] - X0[0], X1[0] - X0[0]) @ (mid - X0[0]) > 0
        g.add(np.vstack([X0, X1]), [q if w == inside else q[:, ::-1]], **k)

    def sheet(o, d, out, **k):
        lo, hi = o.min(0), o.max(0)
        x, y = np.meshgrid(np.arange(lo[0], hi[0], 0.06), np.arange(lo[1], hi[1], 0.06))
        v, T = cdt_sheet(resample(np.vstack([o, o[:1]]), 0.06)[:-1], [], np.c_[x.ravel(), y.ravel()], 0.025)
        V = on_plate(v, d)
        T = np.asarray(T)
        w = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]).sum(0) @ n > 0
        g.add(V, T if w == out else T[:, ::-1], **k)

    out = c + (L - c) * (1 + 0.035 / np.abs(L - c).max(0))
    wall(on_plate(L, -0.0125), on_plate(L, -depth), True, mat=m_)
    sheet(L, -depth, False, mat=m_)
    wall(on_plate(out, -0.010), on_plate(out, -depth - 0.010), False, wear=0.3)
    sheet(out, -depth - 0.010, True, wear=0.3)


ARCH = dict(
    c=A(19.453, 1.858, 0), e=A(-0.920, 0.391, 0), out=A(0.391, 0.920, 0), w=0.259, h=0.286, lean=0.786, k=0.805
)  # fitted to the outline of both chocks in the enlarged picture (rest error .1 px)


def arch(sg, dw=0.0, dh=0.0, back=0.0, n=33, t0=0.0):  # hoop that stands on the deck inside the opening and leans outboard with the bulwark
    t = np.linspace(t0, np.pi - t0, n)
    q = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** ARCH["k"] * (ARCH["w"] + dw)
    z = np.sin(t) ** ARCH["k"] * (ARCH["h"] + dh)
    return (ARCH["c"] + np.outer(q, ARCH["e"]) + np.outer(z, [0, 0, 1]) + np.outer(z * ARCH["lean"] + back, ARCH["out"])) * A(1, sg, 1)


def fairlead_shoulder(sg):
    """shoulder chock: hoop on the deck with a black throat, opening in the plating outboard of it, braces from the hoop to the plating"""
    g = Geo()
    up = A(0, 0, 1)
    R = arch(sg)
    g.tube(np.vstack([R[:1] - up * 0.01, R, R[-1:] - up * 0.01]), 0.033, 14, wear=0.5, mat=4)
    a, b, c, d = arch(sg, 0.020, 0.020, 0.0), arch(sg, 0.020, 0.024, 0.115), arch(sg, 0.004, 0.006, 0.115), arch(sg, 0.0, 0.0, 0.0)
    n = len(a)
    k = np.arange(n - 1)
    V = np.vstack([a, b, c, d])
    f = lambda p, q: np.c_[p * n + k, p * n + k + 1, q * n + k + 1, q * n + k]
    F = np.vstack([f(0, 1), f(1, 2), f(2, 3), f(3, 0)])
    v = V[F[n // 2]]
    m = V[[n // 2 + 0]] - ARCH["c"] * A(1, sg, 1)
    F = F if np.cross(v[1] - v[0], v[2] - v[0]) @ (up + ARCH["out"] * A(1, sg, 1) * -0.3) > 0 else F[:, ::-1]
    g.add(V, F, mat=5)
    g.M[-1] = np.repeat([5, 5, 2, 2], n - 1)  # collar behind the hoop: dark inside
    g.add(np.vstack([c, c.mean(0)[None] * A(1, 1, 0)]), [np.c_[k, k + 1, np.full(n - 1, n)]], mat=DARK)  # black back wall of the throat

    def bar(p, e, wd=0.045, t=0.014, **q):
        d = unit(e - p)
        ni = G.inward(3.9)[0] * A(1, sg, 1)
        sd = unit(np.cross(d, ni))
        g.box((p + e) / 2, (np.linalg.norm(e - p) + 0.02, wd, t), np.array([d, sd, np.cross(d, sd)]), **q)

    on = lambda s, h, o: on_plate([(sg * s, h)], o)[0]
    bar(R[9] + ARCH["out"] * A(1, sg, 1) * 0.02, on(3.97, 0.505, 0.012), 0.052, wear=0.4, mat=4 if sg < 0 else 5)
    bar(on(4.05, 0.07, 0.010), on(4.115, 0.45, 0.010), 0.034, mat=5)
    bar(R[14] + ARCH["out"] * A(1, sg, 1) * 0.02, on(3.58, 0.815, 0.02), 0.050, wear=0.3, mat=4 if sg > 0 else 0)
    q = np.array([(19.165, 2.045, 0.0), (19.200, 2.140, 0.0), (19.287, 2.369, 0.532), (19.249, 2.281, 0.532)]) * A(1, sg, 1)
    s_ = unit(np.cross(q[1] - q[0], q[3] - q[0])) * 0.007
    s_ = s_ * np.sign(-s_[0])
    V = np.vstack([q + s_, q - s_])
    f = np.array([(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
    v = V[f[0]]
    f = f if np.cross(v[1] - v[0], v[2] - v[0]) @ s_ > 0 else f[:, ::-1]
    g.add(V, f, mat=7)
    bar((q[2] + q[3]) / 2, on(4.32, 0.60, 0.0), 0.045, mat=5)  # leaning flat bar aft of the hoop, tied to the plating
    for r_ in (R[0], R[-1]):
        g.lathe([(0.060, -0.004), (0.058, 0.010), (0.042, 0.016), (0.038, 0.055), (0.033, 0.060)], r_ * A(1, 1, 0), up, 18, mat=6)
    g.box(
        ARCH["c"] * A(1, sg, 1) + ARCH["out"] * A(1, sg, 1) * 0.06 + up * 0.004,
        (0.66, 0.34, 0.008),
        np.array([ARCH["e"] * A(1, sg, 1), ARCH["out"] * A(1, sg, 1), up * sg]),
        mat=6,
    )
    L = slot_outline(sg)
    pocket(g, L)
    P = on_plate(L, 0.0)
    g.tube(resample(np.vstack([P, P[:1]]), n=61)[:-1], 0.010, 8, closed=True, mat=5)
    return g


def deck():
    s = np.linspace(0, G.S_END, 420)
    e = G.deck_edge(s)[:, :2]
    e[:, 1] += 0.010
    e = e[e[:, 0] > -6.0]
    e = np.vstack([e, [(-6.0, np.interp(6.0, -e[:, 0], e[:, 1]))]])
    out = np.vstack([e, (e * [1, -1])[:0:-1]])
    X = []
    for x0, x1, d in ((-5.9, 4.6, 0.30), (4.6, 23.0, 0.065)):
        x, y = np.meshgrid(np.arange(x0, x1, d), np.arange(-6.1, 6.1, d))
        x = x + (np.arange(x.shape[0])[:, None] % 2) * d / 2
        X.append(np.c_[x.ravel(), y.ravel()])
    v, T = cdt_sheet(out, [], np.vstack(X), 0.02)
    return Geo().add(np.c_[v, np.zeros(len(v))], T)


def deck_edge_bar():  # gunwale: half round at the corner of hull and deck, low spurnwater bar inside it
    g = Geo()
    s = np.linspace(G.S_PLATE - 0.15, G.s_of_x(-6.0), 160)
    P = G.deck_edge(s)
    n = np.c_[G.normal_in(s), np.zeros(len(s))]
    up = np.tile(A(0, 0, 1), (len(s), 1))
    th = np.linspace(0, 2 * np.pi, 13)[:-1]
    for m in (0, 1):
        k = A(1, -1 if m else 1, 1)
        q = Geo()
        q.sweep(P - n * 0.012 - up * 0.035, n, up, np.c_[0.035 * np.cos(th), 0.045 * np.sin(th)], wear=0.6)
        q.sweep(P + n * 0.055, n, up, [(-0.005, -0.01), (0.005, -0.01), (0.005, 0.075), (-0.005, 0.075)], wear=0.5)
        g.join(q, lambda v: v * k, bool(m))
    return g


def deck_railing():  # stanchions along the deck edge aft of the bulwark, pipe on top, two wires; the first bay up to the end plate is slack (all measured on both sides)
    g = Geo()
    r = np.random.default_rng(8)
    xs = np.arange(12.93, -6, -1.52)
    s = G.s_of_x(xs)
    P = G.deck_edge(s) + np.c_[G.normal_in(s), np.zeros(len(s))] * 0.080
    R_ = G.RAILING[::-1]
    for sg in (1, -1):
        Q = P * A(1, sg, 1)
        lean = np.c_[r.normal(0, 0.008, len(Q)), r.normal(0, 0.010, len(Q)), np.zeros(len(Q))]
        top = Q + A(0, 0, 0.945) + lean
        k = Q[:, 0] > 7.0
        top[k, 0] = Q[k, 0]
        top[k, 1] = sg * np.interp(Q[k, 0], R_[:, 0], R_[:, 1])
        for a, b in zip(Q, top):
            g.cyl(a, b + A(0, 0, 0.012), 0.019, n=12, wear=0.35, mat=4)
            g.lathe([(0.040, 0), (0.040, 0.012), (0.026, 0.02), (0.024, 0.07)], a, A(0, 0, 1), 12, wear=0.6, mat=4)
            [g.lathe([(0.026, -0.02), (0.026, 0.02)], a + (b - a) * z, A(0, 0, 1), 12, wear=0.3, mat=4) for z in (0.355, 0.67)]
        E = G.END_OUT(np.array([0.42, 0.70, 0.90])) * A(1, sg, 1)
        g.tube(sag(E[0], top[0], 0.138, 30), 0.0100, 8, wear=0.1, mat=1)
        x = np.linspace(Q[0, 0], 7.0, 60)
        T = np.c_[x, sg * np.interp(x, R_[:, 0], R_[:, 1]), np.full(60, 0.945)]
        T[0] = top[0]
        g.tube(np.vstack([T, smooth_path(top[~k], 0.25)]), 0.0180, 12, wear=0.3, mat=1)
        if sg > 0:
            q = T[(T[:, 0] < 10.95)]
            w = np.arange(len(q))
            f = np.clip(w / 6.0, 0, 1)
            f = f * f * (3 - 2 * f)
            g.tube(
                smooth_path(q + np.c_[0 * w, f * (-0.028 + 0.004 * np.sin(w * 0.9)) - (1 - f) * 0.012, f * (-0.014 + 0.006 * np.sin(w * 1.7))], 0.05),
                0.0115,
                9,
                mat=1,
            )
            [
                g.lathe([(0.0185, -0.007), (0.0200, -0.005), (0.0200, 0.005), (0.0185, 0.007)], q[i], A(1, -0.2, 0), 12, mat=1) for i in (4, 12, 20)
            ]  # cable lashed inside the top pipe
        for z, e0, dd in ((0.67, E[1], 0.092), (0.355, E[2], 0.080)):
            g.tube(sag(e0, Q[0] + (top[0] - Q[0]) * z, dd, 24), 0.0095, 7, wear=0.1, mat=1)
            for a, b in zip(range(len(Q) - 1), range(1, len(Q))):
                p, q = Q[a] + (top[a] - Q[a]) * z, Q[b] + (top[b] - Q[b]) * z
                g.tube(sag(p, q, r.uniform(0.006, 0.022), 14), 0.0095, 7, wear=0.1, mat=1)
    return g
