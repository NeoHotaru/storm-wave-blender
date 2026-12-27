"""Water of a frame as a mesh with one vertex per picture point: simulated box + long waves + short waves + foam + light from inside. Coordinates relative to the eye, world axes. python wmesh.py frames simdir outdir [width]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, time, json, numpy as np

sys.path.insert(0, (PROJ + "src"))
from mesh import *
import warp as wp

wp.config.quiet = True
wp.config.kernel_cache_dir = HEAVY + "warp_cache"
wp.init()
wp.set_module_options({"enable_backward": False})
DEV = "cuda:0"
f3 = wp.array3d(dtype=wp.float32)
v3g = wp.array3d(dtype=wp.vec3)
v2i = wp.array2d(dtype=wp.vec3)


@wp.func
def tri(u: f3, g: wp.vec3):
    x = wp.clamp(g[0], 0.0, float(u.shape[0]) - 1.001)
    y = wp.clamp(g[1], 0.0, float(u.shape[1]) - 1.001)
    z = wp.clamp(g[2], 0.0, float(u.shape[2]) - 1.001)
    i = int(x)
    j = int(y)
    k = int(z)
    a = x - float(i)
    b = y - float(j)
    c = z - float(k)
    return wp.lerp(
        wp.lerp(wp.lerp(u[i, j, k], u[i + 1, j, k], a), wp.lerp(u[i, j + 1, k], u[i + 1, j + 1, k], a), b),
        wp.lerp(wp.lerp(u[i, j, k + 1], u[i + 1, j, k + 1], a), wp.lerp(u[i, j + 1, k + 1], u[i + 1, j + 1, k + 1], a), b),
        c,
    )


@wp.func
def bw(t: float):
    return wp.vec4(
        (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0,
        (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0,
        (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0,
        t * t * t / 6.0,
    )


@wp.func
def bd(t: float):
    return wp.vec4(-0.5 * (1.0 - t) * (1.0 - t), 1.5 * t * t - 2.0 * t, -1.5 * t * t + t + 0.5, 0.5 * t * t)


@wp.func
def cub(u: f3, g: wp.vec3):  # smooth value (w) and slope (xyz, per cell)
    i = wp.clamp(int(wp.floor(g[0])), 1, u.shape[0] - 3)
    j = wp.clamp(int(wp.floor(g[1])), 1, u.shape[1] - 3)
    k = wp.clamp(int(wp.floor(g[2])), 1, u.shape[2] - 3)
    a = wp.clamp(g[0] - float(i), 0.0, 1.0)
    b = wp.clamp(g[1] - float(j), 0.0, 1.0)
    c = wp.clamp(g[2] - float(k), 0.0, 1.0)
    wa = bw(a)
    wb = bw(b)
    wc = bw(c)
    da = bd(a)
    db = bd(b)
    dc = bd(c)
    r = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for p in range(4):
        for q in range(4):
            s = float(0.0)
            t = float(0.0)
            for m in range(4):
                h = u[i + p - 1, j + q - 1, k + m - 1]
                s += wc[m] * h
                t += dc[m] * h
            r += wp.vec4(da[p] * wb[q] * s, wa[p] * db[q] * s, wa[p] * wb[q] * t, wa[p] * wb[q] * s)
    return r


@wp.func
def slab(e: wp.vec3, d: wp.vec3, a: wp.vec3, b: wp.vec3):
    t0 = float(0.0)
    t1 = float(1.0e6)
    for i in range(3):
        q = wp.where(wp.abs(d[i]) < 1e-7, 1e-7, d[i])
        u = (a[i] - e[i]) / q
        v = (b[i] - e[i]) / q
        t0 = wp.max(t0, wp.min(u, v))
        t1 = wp.min(t1, wp.max(u, v))
    return wp.vec2(t0, t1)


@wp.kernel
def k_hit(
    dirs: wp.array(dtype=wp.vec3),
    E: wp.vec3,
    sf: float,
    phi: f3,
    top: wp.array2d(dtype=float),
    o: wp.vec3,
    dx: float,
    m: float,
    ts: wp.array(dtype=float),
    hit: wp.array(dtype=wp.int32),
    tx: wp.array(dtype=float),
    nr: wp.array(dtype=wp.vec3),
    start: wp.array(dtype=float),
):
    p = wp.tid()
    d = dirs[p]
    n = wp.vec3(float(phi.shape[0]), float(phi.shape[1]), float(phi.shape[2]))
    b = slab(E, d, o + wp.vec3(m, m, m), o + dx * n - wp.vec3(m, m, dx * 2.0))
    tx[p] = -1.0
    hit[p] = 0
    t = wp.max(b[0], start[p])
    if b[1] <= t:
        return
    # a ray can also enter from above: the slab test covers it
    tx[p] = b[1]
    pr = t
    h = wp.vec3(0.5, 0.5, 0.5)
    for i in range(1400):
        x = E + t * d
        g = (x - o) / dx - h
        zt = top[wp.clamp(int(g[0] + 0.5), 0, top.shape[0] - 1), wp.clamp(int(g[1] + 0.5), 0, top.shape[1] - 1)]
        s = tri(phi, g)
        if s < 0.0:
            lo = pr
            hi = t
            for _ in range(12):
                md = 0.5 * (lo + hi)
                if tri(phi, (E + md * d - o) / dx - h) < 0.0:
                    hi = md
                else:
                    lo = md
            c = hi
            w = cub(phi, (E + c * d - o) / dx - h)
            for _ in range(3):
                sl = (w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / dx
                c = c - wp.clamp(w[3] / wp.where(wp.abs(sl) < 0.06, -0.06, sl), -0.4 * dx, 0.4 * dx)
                w = cub(phi, (E + c * d - o) / dx - h)
            ts[p] = c
            hit[p] = 1
            nr[p] = wp.normalize(wp.vec3(w[0], w[1], w[2]))
            return
        pr = t
        t = t + wp.max(wp.max(0.35 * dx, s), 0.55 * (x[2] - zt)) * sf
        if t > b[1]:
            return


@wp.kernel
def k_attr(P: wp.array(dtype=wp.vec3), o: wp.vec3, dx: float, wt: f3, A: v3g, out: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    g = (P[p] - o) / dx - wp.vec3(0.5, 0.5, 0.5)
    i = wp.clamp(int(wp.floor(g[0])), 0, wt.shape[0] - 2)
    j = wp.clamp(int(wp.floor(g[1])), 0, wt.shape[1] - 2)
    k = wp.clamp(int(wp.floor(g[2])), 0, wt.shape[2] - 2)
    r = wp.vec3(0.0, 0.0, 0.0)
    s = float(1e-6)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = (
                    wt[i + a, j + b, k + c]
                    * wp.abs(1.0 - float(a) - wp.clamp(g[0] - float(i), 0.0, 1.0))
                    * wp.abs(1.0 - float(b) - wp.clamp(g[1] - float(j), 0.0, 1.0))
                    * wp.abs(1.0 - float(c) - wp.clamp(g[2] - float(k), 0.0, 1.0))
                )
                r += w * A[i + a, j + b, k + c]
                s += w
    out[p] = r / s


@wp.func
def billow(st: wp.uint32, x: wp.vec3):  # heaped, rounded foam: 0 in the creases, up to 1 on the heaps
    a = 1.0 - wp.abs(wp.noise(st, x)) * 2.0
    b = 1.0 - wp.abs(wp.noise(st, x * 2.3 + wp.vec3(5.0, 1.0, 9.0))) * 2.0
    c = wp.noise(st, x * 5.1)
    return 0.62 * (1.0 - a) + 0.28 * (1.0 - b) + 0.14 * c


@wp.kernel
def k_froth(
    P: wp.array(dtype=wp.vec3),
    pa: wp.array(dtype=wp.vec3),
    pb: wp.array(dtype=wp.vec3),
    wa: float,
    sc: float,
    eps: float,
    out: wp.array(dtype=wp.vec4),
):
    p = wp.tid()
    st = wp.rand_init(9)
    x = (P[p] + pa[p]) / sc
    y = (P[p] + pb[p]) / sc + wp.vec3(31.0, 17.0, 5.0)
    e = eps / sc
    f = wa * billow(st, x) + (1.0 - wa) * billow(st, y)
    g = wp.vec3(0.0, 0.0, 0.0)
    for i in range(3):
        d = wp.vec3(0.0, 0.0, 0.0)
        d[i] = e
        g[i] = (wa * billow(st, x + d) + (1.0 - wa) * billow(st, y + d) - f) / eps
    out[p] = wp.vec4(g[0], g[1], g[2], f)


@wp.kernel
def k_inside(
    P: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), phi: f3, air: f3, o: wp.vec3, dx: float, out: wp.array(dtype=wp.vec3)
):  # along the bent ray inside the water: way to the far side, air met on the way (near / weighted)
    p = wp.tid()
    d = dirs[p]
    h = wp.vec3(0.5, 0.5, 0.5)
    t = float(0.25)
    far = float(9.0)
    a = float(0.0)
    T = float(1.0)
    for i in range(48):
        x = P[p] + t * d
        g = (x - o) / dx - h
        st = 0.12 + 0.045 * t
        if tri(phi, g) > 0.02:
            far = t
            break
        q = tri(air, g * 0.5 - wp.vec3(0.25, 0.25, 0.25))
        a += q * T * st
        T = T * wp.exp(-(0.25 + 1.6 * q) * st)
        t += st
        if t > 9.0:
            break
    out[p] = wp.vec3(far, a, T)


from swell2 import Swell2

V3 = lambda a: wp.vec3(*[float(q) for q in a])
W3 = lambda t: wp.from_torch(t.contiguous(), dtype=wp.vec3)


class FoamMap:  # cover, bubbles and knowledge measured from the original, on the water itself, and the direction in which its lines run
    def __init__(s, fn):
        z = np.load(fn)
        s.J = z["J"].astype(float)
        s.h, s.x0, s.y0 = float(z["h"]), float(z["x0"]), float(z["y0"])
        s.T = torch.tensor(np.stack([z["C"], z["B"], z["K"]], 1), device=D)  # n 3 nx ny uint8
        for i in range(len(s.T)):
            q = s.T[i].float() / 255
            k = q[2]
            w1 = gauss2(k, 8.0)
            f1 = [gauss2(q[j] * k, 8.0) / w1.clamp(min=1e-3) for j in (0, 1)]
            kf = ((w1 - 0.02) / 0.20).clamp(0, 1)
            kn = torch.maximum(k, kf)
            s.T[i] = (
                (
                    torch.stack(
                        [
                            q[0] * k / kn.clamp(min=1e-3) + f1[0] * (1 - k / kn.clamp(min=1e-3)),
                            q[1] * k / kn.clamp(min=1e-3) + f1[1] * (1 - k / kn.clamp(min=1e-3)),
                            kn,
                        ]
                    )
                    * 255
                )
                .clamp(0, 255)
                .to(torch.uint8)
            )

    def at(s, f, x, y):
        a = float(np.clip((f - s.J[0]) / (s.J[1] - s.J[0]), 0, len(s.J) - 1.001))
        i = int(a)
        w = a - i
        T = (s.T[i].float() * (1 - w) + s.T[i + 1].float() * w) / 255
        T[2] = gauss2(T[2], 2.0)
        C = T[0]
        G = gauss2(C, 1.0)
        gx = torch.gradient(G)[0]
        gy = torch.gradient(G)[1]
        a_, b_, c_ = [gauss2(q, 4.0) for q in (gx * gx, gx * gy, gy * gy)]
        tr = a_ + c_ + 2e-5
        u2, v2 = (c_ - a_) / tr, -2 * b_ / tr  # doubled angle of the direction along the lines, length = how clear it is
        sh = (C + 1.1 * (G - gauss2(C, 3.2))).clamp(0, 1)
        Q = torch.stack([C, T[1], T[2], sh, u2, v2, ((G - gauss2(C, 4.0)) / 0.07).clamp(0, 1)])
        g = torch.stack([(y - s.y0) / s.h / T.shape[2] * 2 - 1, (x - s.x0) / s.h / T.shape[1] * 2 - 1], -1)[None, None]
        return TF.grid_sample(Q[None], g, mode="bilinear", align_corners=False, padding_mode="zeros")[0, :, 0]


class Strings:  # foam lines on the water: a torn net of thin ridges with beads in it, a little longer along the way the waves run
    def __init__(s, N=2048, h=0.026, seed=3):
        g = torch.Generator(device=D).manual_seed(seed)
        k = torch.sqrt(torch.fft.fftfreq(N, h, device=D)[:, None] ** 2 + torch.fft.fftfreq(N, h, device=D)[None] ** 2)
        s.L = N * h
        T = []
        for l0, l1 in ((0.68, 0.20), (0.26, 0.095), (0.15, 0.065), (2.4, 0.7)):
            b = ((k > 1 / l0) & (k < 1 / l1)).float()
            t = torch.fft.ifft2(torch.fft.fft2(torch.randn(N, N, generator=g, device=D)) * b).real
            T.append(t / t.std())
        s.T = TF.pad(torch.stack(T)[None], (1, 1, 1, 1), mode="circular")
        s.N = N
        q = torch.rand(400000, 2, generator=g, device=D) * s.L
        s.ft = [0.0, 0.025, 0.05, 0.075, 0.1]
        s.qt = [
            torch.sort(s.raw(q[:, 0], q[:, 1], torch.full_like(q[:, 0], a))[0])[0][::200].contiguous() for a in s.ft
        ]  # spread of the texture at several sizes of a picture point: turns it into a share of the surface

    def one(s, j, x, y):
        q = [((a / s.L - torch.floor(a / s.L)) * s.N + 1 + 0.5) / (s.N + 2) * 2 - 1 for a in (x, y)]
        return TF.grid_sample(s.T[:, j : j + 1], torch.stack([q[1], q[0]], -1)[None, None], mode="bilinear", align_corners=False)[0, 0, 0]

    def raw(s, x, y, foot, K=(0.47, 0.40, 0.52, 0.44, 0.40, 0.30), sx=1.8):
        a1, a2, w1, w2 = (
            s.one(3, x + 7.0, y + 3.0),
            s.one(3, x + 40.0, y + 21.0),
            s.one(0, x * 0.9 + 2.0, y * 0.9 + 8.0),
            s.one(0, x * 0.9 + 22.0, y * 0.9 + 18.0),
        )
        X, Y = x + 0.16 * a1 + 0.05 * w1, y + 0.16 * a2 + 0.05 * w2
        f1, f2 = (1 - foot / 0.10).clamp(0, 1), (1 - foot / 0.05).clamp(0, 1)
        r1 = -s.one(0, X / sx * 0.85, Y * 0.85).abs()
        r2 = -s.one(1, X / sx + 5.0, Y + 9.0).abs()
        r3 = -s.one(0, X / sx * 0.42 + 15.0, Y * 0.42 + 3.0).abs()
        b = s.one(2, x * 1.1 + 3.0, y * 1.1 + 1.0) * f2
        return (
            K[0] * r1 / 0.6 * f1
            + K[1] * r2 / 0.6 * f2
            + K[2] * r3 / 0.6
            + K[3] * b
            + K[4] * s.one(1, x * 0.8 + 13.0, y * 0.8 + 11.0) * f1
            + K[5] * a1,
            b,
        )

    def alpha(s, x, y, c, foot, ln=None):
        v, b = s.raw(x, y, foot)
        fi = (foot / 0.025).clamp(0, 3.999)
        i = fi.long()
        w = fi - i
        r = torch.zeros_like(v)
        for j in range(4):
            m = i == j
            if bool(m.any()):
                r[m] = (
                    torch.searchsorted(s.qt[j], v[m].contiguous()) * (1 - w[m]) + torch.searchsorted(s.qt[j + 1], v[m].contiguous()) * w[m]
                ) / len(s.qt[j])
        nrm = lambda u: 1.4142 * torch.erfinv((2 * u - 1).clamp(-0.9995, 0.9995))
        v = nrm(r)
        c = c.clamp(0, 1)
        cc = (c * (1 + 0.85 * (1 - c) ** 2)).clamp(0, 0.985)
        q = -nrm(cc)
        kk = 3.0 / (1 + foot / 0.06)
        a = torch.sigmoid((v - q) * kk)
        hi = torch.sigmoid((v - q - 0.7) * 2.4 + 0.9 * b)
        far = ((foot - 0.10) / 0.26).clamp(0, 1)
        a = a * (0.52 + 0.48 * hi)
        fu = ((c - 0.50) / 0.32).clamp(0, 1)
        fu = fu * fu * (3 - 2 * fu)
        a = a + (1 - a) * fu
        vf = (
            0.62 * s.one(3, x * 0.42 + 2.0, y * 0.42 + 6.0)
            + 0.55 * s.one(3, x * 0.95 + 9.0, y * 0.95 + 4.0)
            + 0.45 * s.one(0, x * 0.8 + 5.0, y * 0.8 + 2.0) * (1 - foot / 0.9).clamp(0, 1)
        ) / 0.95
        f8 = ((c - 0.74) / 0.2).clamp(0, 1)
        af = torch.sigmoid((vf - q) * 2.3)
        kl = 0.22 if ln is None else 0.22 + 0.70 * ln
        kl = kl + (1 - kl) * ((foot - 0.8) / 1.5).clamp(0, 1)
        af = kl * c + (1 - kl) * af
        # narrow lines stay lines, wide foam is torn
        af = af + (torch.maximum(c, fu) - af) * f8
        return a * (1 - far) + af * far  # thin threads are half transparent, only the thick ones are white


ss = lambda a: a.clamp(0, 1) ** 2 * (3 - 2 * a.clamp(0, 1))


class Crest:  # outline of the great wave as measured in the original (crest_fit.py): raises / lowers my wave along its crest and says how far its white water reaches down
    H = 6.5
    E = 1.3

    def __init__(s):
        from scipy.interpolate import PchipInterpolator as PI

        z = np.load((PROJ + "ref/crest.npz"))
        s.Y0, s.dY = float(z["Y"][0]), float(z["Y"][1] - z["Y"][0])
        s.F = (z["F"][0], z["F"][-1])
        s.t = {k: PI(z["F"], z[k], axis=0) for k in ("dz", "xc", "zc", "top")}
        s.l = {k: PI(z["FL"], z[k], axis=0) for k in ("low", "amt")}
        s.FL = (z["FL"][0], z["FL"][-1])

    def frame(s, f):
        s.f = f
        q = float(np.clip(f, *s.F))
        s.e = float(np.interp(f, [462, 474, 534, 546], [0, 1, 1, 0]))
        s.Sy = float(ship(f)[0][1])
        s.T = torch.stack([T_(s.t[k](q)) for k in ("dz", "xc", "zc")])
        s.dT = torch.gradient(s.T[0], spacing=s.dY)[0]
        ql = float(np.clip(f, *s.FL))
        s.low, s.amt, s.top = T_(s.l["low"](ql)), T_(s.l["amt"](ql)), T_(s.t["top"](q))
        return s

    def tab(s, T, y):
        a = ((y - s.Sy - s.Y0) / s.dY).clamp(0, T.shape[-1] - 1.001)
        i = a.long()
        w = a - i
        return T[..., i] * (1 - w) + T[..., i + 1] * w

    def par(s, x, y):
        d, xc, zc = s.tab(s.T, y)
        a = (x - xc - 12) / 28
        X = 1 - ss(a)
        return d * X * s.e, zc - s.H, d, X

    def D(s, z, d, zl):
        w = ((z - zl) / s.H).clamp(0, 1.25)
        return d * w**s.E, d * s.E * w ** (s.E - 1) / s.H * (w < 1.25)

    def old(s, zn, d, zl):  # height before the change for a height after it
        z = zn - s.D(zn, d, zl)[0] * 0.6
        for _ in range(9):
            D, dD = s.D(z, d, zl)
            z = z - (z + D - zn) / (1 + dD).clamp(min=0.25)
        return z

    def long(s, R, x, y):
        d, zl, d0, X = s.par(x, y)
        D, dD = s.D(R[0], d, zl)
        w = ((R[0] - zl) / s.H).clamp(0, 1.25) ** s.E
        return torch.stack([R[0] + D, R[1] * (1 + dD), R[2] * (1 + dD) + s.tab(s.dT, y) * X * s.e * w, R[3], R[4]])

    def px(s, T, u):
        a = u.clamp(0, 625.99)
        i = a.long()
        w = a - i
        return T[i] * (1 - w) + T[(i + 1).clamp(max=626)] * w


class Drift:  # how the skin of the water slides over my waves in the original (fm_drift.py): label -> place on the skin
    def __init__(s, fn=(HEAVY + "tex/drift.npz")):
        z = np.load(fn)
        s.J, s.U, s.x0, s.y0, s.h = z["J"].astype(float), torch.tensor(z["U"], device=D), float(z["x0"]), float(z["y0"]), float(z["h"])

    def frame(s, f):
        a = float(np.interp(f, s.J, range(len(s.J))))
        i = min(int(a), len(s.J) - 2)
        w = a - i
        s.u = (s.U[i] * (1 - w) + s.U[i + 1] * w)[None]
        return s

    def __call__(s, x, y):
        g = torch.stack([((y - s.y0) / s.h + 0.5) / s.u.shape[3] * 2 - 1, ((x - s.x0) / s.h + 0.5) / s.u.shape[2] * 2 - 1], -1)[None, None]
        q = TF.grid_sample(s.u, g, mode="bilinear", align_corners=False, padding_mode="border")[0, :, 0]
        return x + q[0], y + q[1]


class Water:
    def __init__(s, W=1920):
        s.S = Sea(W)
        s.S.pad = round(W * 0.022)
        s.fine = Foam("foamF")
        s.strings = Strings()
        s.maps = [
            (FoamMap(f"{HEAVY}tex/fm_{n}.npz"), a, b) for n, a, b in (("a", -100, 760), ("b", 760, 1400)) if os.path.exists(f"{HEAVY}tex/fm_{n}.npz")
        ]
        s.sw = Swell2()
        s.warp_on = os.path.exists((PROJ + "ref/crest.npz"))
        s.cr = Crest() if s.warp_on else None
        s.S.drift = Drift() if os.path.exists((HEAVY + "tex/drift.npz")) and os.environ.get("RAW") != "1" else None

    def load(s, fn):
        s.run = os.path.basename(os.path.dirname(fn))
        z = np.load(fn)
        d = z["den"]
        s.o = z["o"].astype(float)
        s.dx = float(z["dx"])
        s.f = float(z["f"])
        s.per = float(z["period"])
        den = torch.tensor(d, device=D).float() / 200
        nx, ny, nz = den.shape
        b = torch.tensor(z["band"], device=D).long()
        up = lambda k: torch.zeros(nx * ny * nz, 3, device=D).index_copy_(0, b, torch.tensor(z[k].astype(np.float32), device=D)).view(nx, ny, nz, 3)
        s.G = {k: up(k) for k in ("lab", "pa", "pb", "vel")}
        s.wt = torch.zeros(nx * ny * nz, device=D).index_fill_(0, b, 1.0).view(nx, ny, nz)
        s.air = torch.tensor(z["air"], device=D).float() / 255
        s.z = z
        return s.surface(den, z)

    def surface(s, den, z):  # signed distance-like field: density where it is torn, smoothed height where it is calm, long waves at the border
        nx, ny, nz = den.shape
        dx, o = s.dx, s.o
        zc = o[2] + (torch.arange(nz, device=D) + 0.5) * dx
        w = den > 0.5
        k = torch.arange(nz, device=D)
        top = torch.where(w, k, 0 * k - 1).amax(2)
        air_ = ~w
        bot = torch.where(air_, k, 0 * k + nz).amin(2) - 1
        ij = torch.meshgrid(torch.arange(nx, device=D), torch.arange(ny, device=D), indexing="ij")

        def ht(q):
            q = q.clamp(1, nz - 2)
            a, b = den[ij[0], ij[1], q], den[ij[0], ij[1], q + 1]
            return o[2] + (q + 0.5 + ((a - 0.5) / (a - b).clamp(min=1e-3)).clamp(0, 1)) * dx

        Ht, Hb = ht(top), ht(bot)
        a0 = s.G["lab"][ij[0], ij[1], top.clamp(0, nz - 1), 2]
        single = (top == bot) & (bot > 2)
        G = lambda a, sg: gauss2(a, sg / dx)
        steep = torch.zeros_like(Ht)
        gx = (Ht[2:, 1:-1] - Ht[:-2, 1:-1]) / (2 * dx)
        gy = (Ht[1:-1, 2:] - Ht[1:-1, :-2]) / (2 * dx)
        steep[1:-1, 1:-1] = torch.sqrt(gx**2 + gy**2)
        calm = (single & (a0 < 0.25) & (steep < 1.6)).float()
        mc = ((G(calm, 0.75) - 0.72) / 0.24).clamp(0, 1)
        mc = mc * mc * (3 - 2 * mc)
        wH = calm + 1e-4
        Hs = G(Ht * wH, 0.42) / G(wH, 0.42)
        s.calm = mc
        gx = torch.gradient(Hs, spacing=dx)[0]
        gy = torch.gradient(Hs, spacing=dx)[1]
        nrm = torch.sqrt(1 + gx**2 + gy**2)
        q = 0.67 * dx
        ag = TF.interpolate(s.air[None, None], size=den.shape, mode="nearest")[0, 0]
        pD = ((0.5 + 0.22 * ((ag - 0.35) / 0.4).clamp(0, 1) - den) * dx / 0.75).clamp(-q, q)
        pH = ((zc[None, None] - Hs[..., None]) / nrm[..., None]).clamp(-q, q)
        m = mc[..., None]
        phi = pD * (1 - m) + pH * m
        X, Y = [
            t.reshape(-1).float()
            for t in torch.meshgrid(o[0] + (torch.arange(nx, device=D) + 0.5) * dx, o[1] + (torch.arange(ny, device=D) + 0.5) * dx, indexing="ij")
        ]
        wp_, s.S.long.warp = getattr(s.S.long, "warp", None), None
        L = s.S.long.at(X, Y, s.f).view(5, nx, ny)
        s.S.long.warp = wp_
        nl = torch.sqrt(1 + L[1] ** 2 + L[2] ** 2)
        pL = ((zc[None, None] - L[0][..., None]) / nl[..., None]).clamp(-q, q)
        i = torch.arange(nx, device=D).float()
        j = torch.arange(ny, device=D).float()
        dd = torch.minimum(torch.minimum(i, nx - 1 - i)[:, None], torch.minimum(j, ny - 1 - j)[None])
        wl = ((dd - 8) / 44).clamp(0, 1)
        s.wl = wl * wl * (3 - 2 * wl) * (1.0 if s.run == "d2" else 0.0)
        wr = ((dd - 8) / 9).clamp(0, 1)
        wr = wr * wr * (3 - 2 * wr)
        kb = float(np.interp(s.f, [342, 352, 396, 403], [0, 0.96, 0.96, 0]))
        if kb > 0:
            Sh_, M_ = ship(s.f)
            q_ = (torch.stack([X, Y, L[0].reshape(-1)], 1) - T_(Sh_)) @ T_(M_) + T_(mo["G"])
            m_ = (
                torch.sigmoid((q_[:, 1] - 1.0) / 1.1)
                * torch.sigmoid((q_[:, 0] + 8.0) / 2.5)
                * torch.sigmoid((36.0 - q_[:, 0]) / 2.5)
                * torch.sigmoid((28.0 - q_[:, 1]) / 2.5)
            )
            wr = wr * (1 - kb * m_.view(nx, ny))  # the hump the bow throws up on the port side in this run is not there in the original
        s.wr = wr
        phi = pL * (1 - wr[..., None]) + phi * wr[..., None]
        s.phi0 = phi
        tp = torch.maximum(Ht, L[0]) + 0.1
        if s.wc is not None:  # the wave raised or lowered to the measured outline
            d, zl, _, _ = s.wc.par(X.reshape(-1), Y.reshape(-1))
            d, zl = d.view(nx, ny, 1), zl.view(nx, ny, 1)
            zz = zc.float()[None, None]
            zo = s.wc.old(zz, d, zl)
            kz = ((zo - o[2]) / dx - 0.5).clamp(0, nz - 1.001)
            k0 = kz.long()
            w_ = kz - k0
            phi = phi.gather(2, k0) * (1 - w_) + phi.gather(2, k0 + 1) * w_
            phi = phi * (1 + s.wc.D(zo, d, zl)[1]).clamp(0.3, 1.0)
            tp = tp + s.wc.D(tp, d[..., 0], zl[..., 0])[0]
        s.phi = phi.contiguous()
        s.top = TF.max_pool2d(tp[None, None], 3, 1, 1)[0, 0]
        s.lin = L
        return phi

    def frame(s, f, fn):
        S = s.S
        s.wc = s.cr.frame(f) if s.warp_on and 462 < f < 546 else None
        S.long.warp = s.wc if s.wc is not None else s.sw.frame(f, cam(f)[0]) if 930 < f < 1027 else None
        s.load(fn)
        S.drift and S.drift.frame(f)
        S.short.frame(f)
        eye, A, d, W, H, k = S.rays(f)
        d = d.reshape(-1, 3)
        ln = d.norm(dim=1)
        vd = d / ln[:, None]
        n = len(d)
        Sh, M = ship(f)
        Rt = M.T
        ex = float(((eye - Sh) @ M + mo["G"])[0])
        dxs = vd @ T_(M[:, 0])
        st = ((0.74 - ex) / dxs.clamp(min=0.05)).clamp(0, 4)
        phi, top = wp.from_torch(s.phi.contiguous()), wp.from_torch(s.top.contiguous())
        ts = torch.zeros(n, device=D)
        hi = torch.zeros(n, dtype=torch.int32, device=D)
        tx = torch.zeros(n, device=D)
        nr = torch.zeros(n, 3, device=D)
        o = V3(s.o)
        wp.launch(
            k_hit,
            n,
            [W3(vd), V3(eye), 1.0, phi, top, o, s.dx, 6.5 * s.dx, wp.from_torch(ts), wp.from_torch(hi), wp.from_torch(tx), W3(nr), wp.from_torch(st)],
            device=DEV,
        )
        wp.synchronize_device(DEV)
        fl = hi > 0
        # outside of the box: the long waves, starting where the ray leaves the box
        dh = vd[:, :2].norm(dim=1).clamp(min=1e-6)
        t0 = torch.where(tx > 0, tx, st) * dh
        q = torch.where(~fl)[0]
        tl, hl, ux, uy, maps = hit_from(S, f, d[q], eye, t0[q].clamp(min=1.0))
        hq = torch.where(hl)[0]
        il = q[hq]
        X, Y = float(eye[0]) + tl[hq] * ux[hq], float(eye[1]) + tl[hq] * uy[hq]
        L = S.long.at(X, Y, f)
        dl = tl[hq] / dh[il]
        E = T_(eye)
        P, nn, foot, left, jac, lx, ly = S.shade(f, X, Y, dl, vd[il], L)
        z3 = lambda m, c=3: torch.zeros(m, c, device=D)
        O = dict(
            P=P,
            n=nn,
            foot=foot,
            left=left,
            jac=jac,
            lx=lx,
            ly=ly,
            eta=L[0],
            sx=L[1],
            dist=dl,
            air=torch.zeros(len(il), device=D),
            fr=torch.zeros(len(il), device=D),
            ins=torch.tensor([[9.0, 0, 0.1]], device=D).repeat(len(il), 1),
            idx=il,
            vel=z3(len(il)),
            qa=torch.stack([lx, ly], 1),
            qb=torch.stack([lx, ly], 1),
        )
        s.wA = 0.5
        i = torch.where(fl)[0]
        s.Dm = torch.full((n,), 1e9, device=D)
        s.Dm[il] = dl
        s.Dm[i] = ts[i]
        if s.wc is not None:
            s.kc = (W, k, float(np.interp(f, [462, 470, 536, 546], [0, 1, 1, 0])), float(np.interp(f, [464, 478], [0.25, 1.0])))
            O.update(zip(("cov", "ce", "ct", "cu"), s.crest_cov(il, lx, ly, L[0], dl)))
        if len(i):
            X0 = E + ts[i, None] * vd[i]
            at = {}
            Xq = X0
            if s.wc is not None:
                d_, zl_, _, _ = s.wc.par(X0[:, 0], X0[:, 1])
                Xq = torch.stack([X0[:, 0], X0[:, 1], s.wc.old(X0[:, 2], d_, zl_)], 1)  # the same water before the wave was raised
            for g in ("lab", "pa", "pb", "vel"):
                r = z3(len(i))
                wp.launch(
                    k_attr,
                    len(i),
                    [W3(Xq), o, s.dx, wp.from_torch(s.wt.contiguous()), wp.from_torch(s.G[g].contiguous(), dtype=wp.vec3), W3(r)],
                    device=DEV,
                )
                at[g] = r
            wp.synchronize_device(DEV)
            n0 = nr[i]
            air = at["lab"][:, 2].clamp(0, 1)
            u, v = (X0[:, 0] - s.o[0]) / s.dx - 0.5, (X0[:, 1] - s.o[1]) / s.dx - 0.5
            g2 = torch.stack([(v + 0.5) / s.wr.shape[1] * 2 - 1, (u + 0.5) / s.wr.shape[0] * 2 - 1], -1)[None, None]
            wr = TF.grid_sample(s.wr[None, None], g2, align_corners=False, padding_mode="border")[0, 0, 0]
            wl = torch.minimum(TF.grid_sample(s.wl[None, None], g2, align_corners=False, padding_mode="border")[0, 0, 0], wr)
            Lb = TF.grid_sample(s.lin[None], g2, align_corners=False, padding_mode="border")[0, :, 0]
            lx = X0[:, 0] + at["lab"][:, 0] * wl - Lb[3] * (1 - wl)
            ly = X0[:, 1] + at["lab"][:, 1] * wl - Lb[4] * (1 - wl)
            air = air * wr
            dr_ = (lambda q: torch.stack(S.drift(q[:, 0].contiguous(), q[:, 1].contiguous()), 1)) if S.drift else (lambda q: q[:, :2])
            lx, ly = dr_(torch.stack([lx, ly], 1)).unbind(1)
            ci = -(n0 * vd[i]).sum(1)
            lat = ts[i] / (FPX * W / (W + 0) * k)
            foot = lat * (1 / ci.clamp(0.08, 1.0)) ** 0.75
            qv, left = S.short.at(lx, ly, foot)
            e, Dx, Dy, hx, hy, Jxx, Jxy, Jyy = qv
            cw = (1 - air).clamp(0, 1) ** 2 * ((n0[:, 2] - 0.1) / 0.5).clamp(0, 1)
            tx_ = torch.stack([n0[:, 2], 0 * ci, -n0[:, 0]], 1)
            tx_ = tx_ / tx_.norm(dim=1, keepdim=True).clamp(min=1e-3)
            ty_ = torch.linalg.cross(n0, tx_)
            a1 = tx_ * (1 + cw * Jxx)[:, None] + ty_ * (cw * Jxy)[:, None] + n0 * (cw * hx)[:, None]
            a2 = tx_ * (cw * Jxy)[:, None] + ty_ * (1 + cw * Jyy)[:, None] + n0 * (cw * hy)[:, None]
            n1 = torch.linalg.cross(a1, a2)
            n1 = n1 / n1.norm(dim=1, keepdim=True)
            P1 = X0 + (tx_ * Dx[:, None] + ty_ * Dy[:, None] + n0 * e[:, None]) * cw[:, None]
            jac = 1 + cw * ((1 + Jxx) * (1 + Jyy) - Jxy**2 - 1)
            ph = (f / s.per) % 1.0
            wa = 1 - abs(2 * ph - 1)
            r1, r2 = [torch.zeros(len(i), 4, device=D) for _ in range(2)]
            wA = 1 - abs(2 * ((f / s.per) % 1.0) - 1)
            s.wA = wA
            for r, sc in ((r1, 1.15), (r2, 0.3)):
                wp.launch(
                    k_froth, len(i), [W3(Xq), W3(at["pa"]), W3(at["pb"]), wA, sc, 0.02, wp.from_torch(r.contiguous(), dtype=wp.vec4)], device=DEV
                )
            wp.synchronize_device(DEV)
            fa_ = ((air - 0.12) / 0.45).clamp(0, 1)
            fa_ = s.crest_amp(i, lx, ly, X0, ts[i], fa_)
            amp = fa_ * (0.16 * s.froth * float(np.interp(f, [488, 502, 530, 545], [1.0, 1.55, 1.45, 1.0])))
            g = r1[:, :3] * amp[:, None] + r2[:, :3] * (amp * 0.22)[:, None]
            g = g - (g * n1).sum(1, keepdim=True) * n1
            P1 = P1 + n0 * ((r1[:, 3] - 0.3) * amp + (r2[:, 3] - 0.3) * amp * 0.22)[:, None]
            n1 = n1 - g
            n1 = n1 / n1.norm(dim=1, keepdim=True)
            fr = 0.7 * r1[:, 3] + 0.3 * r2[:, 3]
            c1 = ci.clamp(0.05, 1)
            eta_ = 1 / 1.333
            rf = vd[i] * eta_ + n0 * (eta_ * c1 - torch.sqrt(1 - eta_**2 * (1 - c1**2)))[:, None]
            rf = rf / rf.norm(dim=1, keepdim=True)
            ins = z3(len(i))
            wp.launch(
                k_inside,
                len(i),
                [W3(Xq), W3(rf), wp.from_torch(s.phi0.contiguous()), wp.from_torch(s.air.contiguous()), o, s.dx, W3(ins)],
                device=DEV,
            )
            wp.synchronize_device(DEV)
            s.rf = rf
            ke = ss((torch.minimum(torch.minimum(u, s.wr.shape[0] - 1 - u), torch.minimum(v, s.wr.shape[1] - 1 - v)) * s.dx - 9.6) / 4.0)
            ins = torch.stack(
                [9.0 + (ins[:, 0] - 9.0) * ke, ins[:, 1] * ke, ins[:, 2]], 1
            )  # at the border of the box the way inside the water is cut off, no thin crest there
            F_ = dict(
                P=P1,
                n=n1,
                foot=foot,
                left=left,
                jac=jac,
                lx=lx,
                ly=ly,
                eta=X0[:, 2],
                sx=-n0[:, 0] / n0[:, 2].clamp(min=0.2),
                dist=ts[i],
                air=air,
                fr=fr,
                ins=ins,
                idx=i,
                vel=at["vel"],
                qa=dr_(Xq + at["pa"]),
                qb=dr_(Xq + at["pb"]),
                **(dict(zip(("cov", "ce", "ct", "cu"), s.cvi)) if s.wc is not None else {}),
            )
            O = {q: torch.cat([O[q], F_[q]]) for q in O}
        c = s.coverage(f, O)
        s.fb = 0.04 + 0.45 * c
        cp = torch.zeros_like(c)
        known = torch.zeros_like(c)
        for mp, a, b in s.maps:
            if a <= f < b:
                cm, bm, km, cs, u2, v2, ln_ = mp.at(f, O["lx"], O["ly"])
                vr = (
                    s.strings.one(3, O["lx"] * 0.16 + 3.0, O["ly"] * 0.21 + 9.0) * 0.6
                    + s.strings.one(3, O["lx"] * 0.42 + 13.0, O["ly"] * 0.53 + 9.0) * 0.4
                )
                s.fb = torch.lerp(s.fb, (0.05 + 1.05 * bm + 0.25 * cm) * (1 + 0.45 * vr).clamp(0.2, 2.0), km)
                known = km
                s.ln = ln_
                th = 0.5 * torch.atan2(v2, u2 + 0.22)
                cp = torch.lerp(cs, cm, ((cm - 0.45) / 0.3).clamp(0, 1))
                cp = ((cp - 0.03) * 1.32).clamp(0, 1)
        al = S.foam.alpha(O["lx"] * s.fs, O["ly"] * s.fs, c, O["foot"] * s.fs)
        if float(known.max()) > 0:
            st = s.strings.alpha(O["lx"], O["ly"], cp, O["foot"], s.ln)
            ds = s.drawn(O, W, H)
        if (
            float(known.max()) > 0 and float(ds.max()) > 0.02
        ):  # where the water has been stirred for long its old coordinates are drawn out into threads: younger ones there
            j_ = torch.where(ds > 0.01)[0]
            qa, qb = O["qa"][j_], O["qb"][j_]
            s2 = s.wA * s.strings.alpha(qa[:, 0], qa[:, 1], cp[j_], O["foot"][j_]) + (1 - s.wA) * s.strings.alpha(
                qb[:, 0] + 9.0, qb[:, 1] + 4.0, cp[j_], O["foot"][j_]
            )
            st[j_] = torch.lerp(st[j_], s2, ds[j_])
        if float(known.max()) > 0:
            wk = 0.45 * ((cp - 0.45) / 0.35).clamp(0, 1)
            st = torch.lerp(st, cp, wk)
            al = torch.lerp(al, st, known)
            c = torch.lerp(c, cp, known)
        un = ((O["n"][:, 2] + 0.55) / 0.65).clamp(0, 1)
        un = 0.12 + 0.88 * un * un * (3 - 2 * un)
        aa = (((O["air"] - 0.10 + 0.30 * (O["fr"] - 0.35)) / 0.34) * un - (1 - un) * 0.25).clamp(0, 1)
        kw = known * float(np.interp(f, [452, 476, 760, 800], [0.985, 0, 0, 0.99]))
        if f < 480:
            qh = (O["P"] - T_(Sh)) @ T_(M) + T_(mo["G"])
            hd = torch.sqrt((qh[:, 0] - qh[:, 0].clamp(-10.0, 23.0)) ** 2 + (qh[:, 1].abs() - 4.5).clamp(min=0) ** 2)
            kw = kw * ((hd + 6.0) / 9.0).clamp(
                0, 1
            )  # right at the hull the simulation adds a little foam of its own, everywhere else the measured map decides
        if 526 < f < 572:  # beside the bow the water stays dark under the arch
            qh = (O["P"] - T_(Sh)) @ T_(M) + T_(mo["G"])
            hw = T_(np.interp(qh[:, 0].cpu().numpy(), [3, 10.6, 14, 16, 18, 20, 22, 23.7, 24.6], [5.35, 4.75, 4.2, 4.1, 3.7, 3.1, 2.4, 1.5, 0.0]))
            dy_ = (qh[:, 1].abs() - hw).clamp(min=0)
            m_ = torch.exp(-((dy_ / 4.2) ** 4)) * torch.sigmoid((qh[:, 0] - 10.5) / 1.2) * torch.sigmoid((27.0 - qh[:, 0]) / 1.5)
            aa = aa * (1 - 0.88 * m_ * float(np.interp(f, [526, 534, 572], [0, 1, 1])))
        lip = 0.0 * al
        veil = 0.0 * al
        if s.wc is not None:
            Pw = O["P"]
            fr = (O["dist"] < 88).float()
            kz = s.kc[2] * s.crest_zone(Pw, (None, O["ce"])) * fr
            cov, ct, cu = O["cov"], O["ct"], O["cu"]
            o = s.strings.one
            st = s.strings.alpha(O["lx"] * 0.9 + 3.0, O["ly"] * 0.9, cov.clamp(0, 0.97), O["foot"])
            full = ss((cov - 0.35) / 0.4)
            wa_ = torch.lerp(st, cov, full)
            g_ = lambda *a: float(np.interp(f, *a))
            tv = g_([511, 519, 526, 536, 546], [0, 0.7, 1, 0.8, 0])
            sk = 0.6 * o(3, O["lx"] * 0.20 + 3.0, O["ly"] * 0.42 + 5.0) + 0.4 * o(3, O["lx"] * 0.26 + 13.0, O["ly"] * 0.83 + 25.0)
            dv = g_([511, 518, 522, 526, 530, 540], [4, 30, 45, 60, 42, 40]) * (0.8 + 0.25 * sk)
            veil = (
                tv * ss((dv - ct) / 26.0) * ss((ct + 2.0) / 9.0) * ss((cu - 165) / 35.0) * (0.40 + 0.10 * sk + 0.05 * o(0, O["lx"] * 0.3, O["ly"]))
            )  # thin water that lets light through under the crest
            wn = (
                tv
                * ss((ct - 5.0) / 5.0)
                * ss((25.0 - ct) / 9.0)
                * ss((cu - 180) / 20.0)
                * ss((430.0 - cu) / 40.0)
                * torch.sigmoid((o(3, O["lx"] * 0.5 + 9.0, O["ly"] * 0.62 + 1.0) + 0.4 * o(0, O["lx"] * 0.5, O["ly"] * 0.5) - 0.35) * 3.5)
                * 0.62
            )
            tb = g_([506, 516, 522, 534, 544], [0, 0.7, 1, 1, 0])
            bl = tb * ss((cu - 82) / 12.0) * ss((184.0 - cu) / 14.0) * ss((ct - 4.0) / 4.0) * ss((20.0 - ct + 3 * sk) / 7.0)
            br = (
                g_([498, 508, 530, 540], [0, 1, 1, 0])
                * ss((cu - 384) / 14.0)
                * ss((545.0 - cu) / 22.0)
                * ss((ct + 1.0) / 3.0)
                * ss((13.0 - ct + 2.5 * sk) / 7.0)
            )
            gap = torch.maximum(torch.maximum(wn, 0.92 * bl), 0.88 * br).clamp(0, 1)
            wa_ = wa_ * (1 - gap)
            aa = torch.lerp(aa, wa_, kz)
            al = al * (1 - 0.8 * kz * gap)
            zl_ = s.wc.par(Pw[:, 0], Pw[:, 1])[1]
            lip = ss((Pw[:, 2] - zl_ - s.wc.H + 3.0) / 1.8) * (1 - cov) * fr * s.kc[2] * g_([484, 497], [0, 1])
            lip = torch.maximum(lip, gap * kz)
            veil = torch.maximum(veil, 0.16 * kz * cov * (1 - ss(O["ce"] / 15.0)))
            s.wcov = kz * cov * (1 - gap)
            lump = o(3, O["lx"] * 0.55 + 5.0, O["ly"] * 0.55 + 1.0) * 0.6 + o(3, O["lx"] * 1.3 + 25.0, O["ly"] * 1.3 + 11.0) * 0.4
            fz = o(0, O["lx"] * 0.5 + 2.0, O["ly"] * 0.8 + 6.0)
            shd = ((0.965 + 0.028 * lump + 0.028 * sk + 0.016 * fz - 0.13 * (1 - ss(O["ce"] / 13.0))) * g_([486, 508], [0.88, 1.0])).clamp(0.5, 1.04)
            vl = veil.clamp(0, 1)[:, None]
            s.lit = (
                (torch.tensor([0.700, 0.800, 0.870], device=D)[None] * (1 - vl) + torch.tensor([0.44, 0.70, 0.73], device=D)[None] * vl)
                * shd[:, None]
                / torch.tensor([0.583, 0.675, 0.662], device=D)[None]
            )  # over the gains that comp.py puts on light from inside
            al = al * (1 - 0.40 * ss((Pw[:, 2] - zl_ - 2.0) / 2.0) * fr * g_([484, 497, 536, 546], [0, 1, 1, 0]) * (1 - cov))
        aa = aa * (1 - kw)
        s.ka = kw
        al = 1 - (1 - al * (1 - 0.75 * lip)) * (1 - aa)
        body = s.body(O, vd[O["idx"]], c)
        body = body + lip[:, None] * torch.tensor([0.020, 0.115, 0.135], device=D)[None]
        rough = torch.sqrt((O["left"] * 2).clamp(min=0.0016)).clamp(max=0.6)
        idx = torch.full((W * H,), -1, dtype=torch.long, device=D)
        idx[O["idx"]] = torch.arange(len(O["idx"]), device=D)
        g = idx.view(H, W)
        qd = torch.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
        qd = qd[(qd >= 0).all(1)]
        dq = O["dist"][qd]
        jump = dq.amax(1) > dq.amin(1) * 1.06 + 0.5
        vw = O["P"] - E
        vw = vw / vw.norm(dim=1, keepdim=True)
        dt_ = -(O["n"] * vw).sum(1)
        nf = O["n"] - vw * (0.07 - dt_).clamp(min=0)[:, None]
        O["n"] = nf / nf.norm(dim=1, keepdim=True)  # never turned away from the phone
        fb_ = 0.62 * al * (1 - 0.35 * (O["n"][:, 2] < 0).float())
        fb_ = (torch.maximum(fb_, 0.84 * s.wcov) if s.wc is not None else fb_)[:, None]
        O["n"] = O["n"] * (1 - fb_) + torch.tensor([-0.25, 0.0, 0.97], device=D)[None] * fb_
        O["n"] = O["n"] / O["n"].norm(dim=1, keepdim=True).clamp(min=1e-3)
        sk = qd[jump]
        VK = ("P", "n", "body", "tint", "foam", "rough") + (("glow", "lit") if s.wc is not None else ())
        zt = (
            float(torch.quantile(O["P"][::37, 2][(O["dist"][::37] < 75) & (O["air"][::37] > 0.05)], 0.985))
            if 490 < f < 540 and bool(((O["dist"][::37] < 75) & (O["air"][::37] > 0.05)).any())
            else 99.0
        )
        tint = ((O["P"][:, 2] - 4.0) / 4.0).clamp(0, 1) * 0.22 * ((O["air"] - 0.1) / 0.3).clamp(0, 1)
        tint = torch.maximum(tint, veil.clamp(0, 1)) if s.wc is not None else tint
        R = dict(
            P=O["P"] - E,
            n=O["n"],
            body=body,
            tint=tint,
            foam=al,
            rough=torch.sqrt(rough),
            **(dict(glow=ss(s.wcov * 1.15), lit=s.lit) if s.wc is not None else {}),
        )
        m = len(O["P"])
        near_ = dq[jump].argmax(1)
        q1 = sk.reshape(-1)
        if len(sk):  # steps in depth: points of their own, coloured like the far side, so that no line shows
            pick = sk.gather(1, near_[:, None]).expand(-1, 4).reshape(-1)
            for k_ in VK:
                R[k_] = torch.cat([R[k_], R[k_][q1 if k_ == "P" else pick]])
        if os.environ.get("LAB"):
            q_ = torch.full((W * H, 3), float("nan"), device=D)
            q_[O["idx"]] = torch.stack([O["lx"], O["ly"], s.wcov if s.wc is not None else 0 * O["lx"]], 1)
            np.save(f"{os.environ['LAB']}/{f:04d}.npy", q_.view(H, W, 3).cpu().numpy())  # label coordinates of every picture point (fm_resid.py)
        return dict(**R, quads=qd[~jump].int(), skirt=(m + torch.arange(len(q1), device=D)).view(-1, 4).int(), eye=eye, A=A)

    froth, gain, cut, gs, fs, big = 1.0, 2.0, 0.30, 0.75, 1.3, False

    def deck(
        s, f, eye, Sh, M, h=0.03
    ):  # white water left on the foredeck after the big wave: cover and depth over time from the original (deck_measure.py), foam and heaps from my own textures; ship axes -> world
        if not (600 < f < 1140 or 1252 < f):
            return None
        if not hasattr(s, "dk"):
            z = np.load((PROJ + "ref/deckfoam.npz"))
            s.dk = (
                z["f"].astype(float),
                z["level"].astype(float),
                torch.tensor(z["C"], device=D).float()[:, None] / 255,
                float(z["x"][0]),
                float(z["y"][0]),
                0.1,
            )
        J, LV, C, x0, y0, st = s.dk
        a = float(np.clip((f - J[0]) / (J[1] - J[0]), 0, len(J) - 1.001))
        i = int(a)
        w = a - i
        lv = float(np.interp(f, J, LV))
        gx = torch.arange(3.0, 24.6, h, device=D)
        gy = torch.arange(-5.4, 5.4, h, device=D)
        X, Y = [t.reshape(-1) for t in torch.meshgrid(gx, gy, indexing="ij")]
        g = torch.stack([(Y - y0) / st / (C.shape[3] - 1) * 2 - 1, (X - x0) / st / (C.shape[2] - 1) * 2 - 1], -1)[None, None]
        c = TF.grid_sample(C[i : i + 1] * (1 - w) + C[i + 1 : i + 2] * w, g, align_corners=True, padding_mode="border")[0, 0, 0]
        wd = T_(
            np.interp(
                X.cpu().numpy(),
                [3, 10.6, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 23.7, 24.3],
                [5.35, 4.75, 4.5, 4.25, 4.0, 3.78, 3.48, 2.86, 2.26, 1.92, 1.49, 0.89, 0.34, 0.0],
            )
        ) + torch.where(X > 14.6, 0.38 * lv, 0.0 * X)
        over = float(np.clip((lv - 1.05) / 0.3, 0, 1))
        out = Y.abs() - wd
        edge = ((0.10 + 0.75 * over - out) / (0.12 + 0.5 * over)).clamp(0, 1)
        t = f / 29.921
        pos = lambda v: torch.stack([X + v[0] * t, Y + v[1] * t, 0 * X + 0.22 * t * v[2]], 1).contiguous()
        r1, r2 = [torch.zeros(len(X), 4, device=D) for _ in range(2)]
        zz = torch.zeros(len(X), 3, device=D)
        for r, sc, v in ((r1, 1.25, (0.55, -0.5, 1.0)), (r2, 0.33, (0.8, -0.75, 1.6))):
            wp.launch(k_froth, len(X), [W3(pos(v)), W3(zz), W3(zz), 1.0, sc, 0.02, wp.from_torch(r, dtype=wp.vec4)], device=DEV)
        wp.synchronize_device(DEV)
        nx, ny = len(gx), len(gy)
        tilt = float(np.clip(-0.5 * M[2, 1] / M[2, 2], -0.06, 0.06))
        am = min(1.0, lv / 0.45)
        deep = (
            lv * (0.35 + 0.65 * c)
            + tilt * Y * min(1.0, lv / 0.3)
            + (r1[:, 3] - 0.3) * 0.19 * am * c
            + (r2[:, 3] - 0.3) * 0.06 * (0.25 + 0.75 * am) * c
            - over * out.clamp(min=0) * 1.3
        )
        z = deep.clamp(min=0.012 + 0.02 * c)
        hz_ = z.view(nx, ny)
        hx = torch.gradient(hz_, spacing=h)[0].reshape(-1)
        hy = torch.gradient(hz_, spacing=h)[1].reshape(-1)
        n = torch.stack([-hx, -hy, torch.ones_like(hx)], 1)
        n = n / n.norm(dim=1, keepdim=True)
        P = torch.stack([X, Y, z], 1)
        q = P - T_(mo["G"])
        Mt = T_(M)
        Pw = q @ Mt.T + T_(np.asarray(Sh) - eye)
        nw = n @ Mt.T
        foot = Pw.norm(dim=1) / (FPX * s.S.W / 626) * 1.6
        u, v = X + 0.55 * t, Y - 0.5 * t
        sol = ((c - 0.55) / 0.35).clamp(0, 1)
        cc = ((c - 0.10) * 1.25).clamp(0, 1)
        a1 = s.S.foam.alpha(u * 1.6, v * 1.6, cc, foot * 1.6)
        a2 = s.fine.alpha(u + 3.0, v + 7.0, cc * 0.8, foot)
        al = 1 - (1 - a1) * (1 - a2)
        al = al + (1 - al) * sol * (0.55 + 0.45 * am)
        al = al * edge * ((X - 3.2) / 3.0).clamp(0, 1)
        keep = al.view(nx, ny) > 0.004
        idx = torch.arange(nx * ny, device=D).view(nx, ny)
        qd = torch.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        k4 = (keep[:-1, :-1] | keep[1:, :-1] | keep[1:, 1:] | keep[:-1, 1:]).reshape(-1)
        vw = Pw / Pw.norm(dim=1, keepdim=True)
        dt_ = -(nw * vw).sum(1)
        nw = nw - vw * (0.07 - dt_).clamp(min=0)[:, None]
        nw = nw / nw.norm(dim=1, keepdim=True)
        thick = (al * (0.45 + 0.55 * ((r1[:, 3] - 0.05) / 0.5).clamp(0, 1)) * (0.55 + 0.45 * c) + 0.25 * (r2[:, 3] - 0.3)).clamp(0, 1)
        return dict(P=Pw, n=nw, body=0 * Pw, foam=al * 0.96, rough=0 * al + 0.5, tint=thick, quads=qd[k4].int())

    def drops(s, fn, eye, A, far=95.0):  # drops of the frame that the phone can see (relative to the eye)
        z = s.z
        if not s.big or "dp" not in z.files or len(z["dp"]) == 0:
            if os.path.exists(fn):
                os.remove(fn)
            return 0
        L = z["L"].astype(float)
        P = z["dp"].astype(np.float64) / 65535 * L + s.o - eye
        q = P @ A.T
        k = (q[:, 2] > 0.3) & (np.abs(q[:, 0]) < q[:, 2] * 0.72 + 1.0) & (np.abs(q[:, 1]) < q[:, 2] * 0.45 + 1.5) & (q[:, 2] < far)
        np.savez(fn, P=P[k].astype(np.float32), r=z["dr"][k].astype(np.float32) * 0.0002, v=z["dv"][k].astype(np.float32) * 0.2)
        return int(k.sum())

    def drawn(s, O, W, H):  # 0..1: how strongly the label coordinates are squeezed together between neighbouring picture points
        n = W * H
        G = torch.zeros(5, n, device=D)
        G[:, O["idx"]] = torch.stack([O["lx"], O["ly"], O["P"][:, 0], O["P"][:, 1], torch.ones_like(O["lx"])])
        G = G.view(5, H, W)
        k = 2
        r = torch.zeros(H, W, device=D)
        ok = torch.zeros(H, W, device=D)
        for a in (1, 2):
            dq = torch.roll(G, -k, a) - G
            q = torch.sqrt(dq[0] ** 2 + dq[1] ** 2) / torch.sqrt(dq[2] ** 2 + dq[3] ** 2).clamp(min=1e-3)
            m = (torch.roll(G[4], -k, a - 1) > 0) & (G[4] > 0) & (dq[2].abs() + dq[3].abs() < 3.0)
            r = torch.maximum(r, torch.where(m, q, 0 * q))
        r = TF.max_pool2d(torch.log2(r.clamp(0.25, 8.0))[None, None], 5, 1, 2)[0, 0]
        w = round(W / 100)
        r = TF.avg_pool2d(TF.avg_pool2d(r[None, None], 2 * w + 1, 1, w, count_include_pad=False), 2 * w + 1, 1, w, count_include_pad=False)[0, 0]
        q = ((r.view(-1)[O["idx"]] - 0.55) / 0.7).clamp(0, 1)
        return q * q * (3 - 2 * q)

    def crest_cov(
        s, idx, lx, ly, z, dist
    ):  # how closed the white water of the great wave is in these picture points; distance to its lower edge and to the crest in px of the original
        W, k, _, gr = s.kc
        pad = s.S.pad
        u, v = (idx % W - pad).float() / k, (torch.div(idx, W, rounding_mode="floor") - pad).float() / k
        c = s.wc
        low, am, top = c.px(c.low, u), c.px(c.amt, u), c.px(c.top, u)
        fr = (dist < 88).float()
        o = s.strings.one
        n = 2.6 * o(3, lx * 0.75, ly * 0.75) + 0.9 * o(0, lx * 0.55 + 4.0, ly * 0.55 + 8.0) + 0.5 * o(1, lx * 0.7, ly * 0.7 + 5.0)
        e = low - v + n
        return (
            ss((e + 3.0) / 9.0) * am * gr * fr,
            torch.where(fr > 0, e, -99.0 * torch.ones_like(e)),
            torch.where(fr > 0, v - top, 999.0 * torch.ones_like(e)),
            u,
        )

    def crest_zone(s, P, cv):
        zl = s.wc.par(P[:, 0], P[:, 1])[1]
        return torch.maximum(ss((P[:, 2] - zl - 0.4) / 1.6), (cv[1] > 0).float())  # the upper part of the great wave

    def crest_amp(s, i, lx, ly, X0, dist, fa):
        if s.wc is None:
            return fa
        s.cvi = s.crest_cov(i, lx, ly, X0[:, 2], dist)
        return torch.lerp(fa, 0.9 * s.cvi[0], s.kc[2] * s.crest_zone(X0, s.cvi) * (dist < 88).float())

    def coverage(s, f, O):
        return s.S.coverage(f, O["lx"], O["ly"], O["jac"], O["eta"], O["sx"])

    def hue(s):  # comp.py multiplies all water by one colour per frame; the light of the bubbles keeps its own hue
        if not hasattr(s, 'ht'):
            import json

            v = json.load(open((PROJ + 'ref/seacol.json')))['mid']
            s.ht = (np.array([q[0] for q in v], float), np.array([q[1] for q in v], float))
        m = [float(np.interp(s.f, s.ht[0], s.ht[1][:, i])) for i in range(3)]
        return [min(max(m[1] / q, 0.7), 1.4) for q in m]

    def body(
        s, O, vd, c
    ):  # light coming back out of the water: brighter where the bent ray stays near the surface (steep faces, crests), turquoise where bubbles stand in it, light through thin crests
        n = O["n"]
        up = (n[:, 2] * 0.5 + 0.5).clamp(0, 1)
        ci = -(n * vd).sum(1).clamp(max=-0.03)
        e = 1 / 1.333
        rz = vd[:, 2] * e + n[:, 2] * (e * ci - torch.sqrt(1 - e * e * (1 - ci**2)))
        mu = (-rz).clamp(-0.5, 1.0)[:, None]
        v3 = lambda *a: torch.tensor(a, device=D)[None]
        b = v3(0.0066, 0.0056, 0.0080) / (v3(0.50, 0.115, 0.085) + v3(0.40, 0.080, 0.055) * mu) * (0.6 + 0.4 * up)[:, None]
        tc_ = s.hue()
        teal = v3(0.060 * tc_[0], 0.225, 0.255 * tc_[2])
        far, a = O["ins"][:, 0], O["ins"][:, 1]
        fb = (s.fb + 1.1 * a * (1 - s.ka)).clamp(0, 1)
        b = b + (teal - b) * (fb * (0.5 + 0.5 * up))[:, None]
        sg = v3(0.42, 0.085, 0.055)
        thin = torch.exp(-far[:, None] * sg) * (far < 8.8).float()[:, None] * 0.42
        hh = ((O["eta"] + 1.0) / 8.0).clamp(0, 1)
        ff = ci * (0.35 + 0.65 * ((n[:, 2] + 0.3) / 0.6).clamp(0, 1))
        return (
            b
            + thin * (1 - fb[:, None] * 0.5)
            + v3(0.030, 0.100, 0.145) * (hh * (0.25 + 0.75 * ff) * (1 - 0.8 * s.ka))[:, None] * (1 - fb[:, None] * 0.6)
        )  # + light that comes through a high wave from behind


def gauss2(a, sg):
    r = int(3 * sg + 1)
    x = torch.arange(-r, r + 1, device=D).float()
    k = torch.exp(-0.5 * (x / sg) ** 2)
    k = k / k.sum()
    a = TF.pad(a[None, None], (r, r, r, r), mode="replicate")
    return TF.conv2d(TF.conv2d(a, k.view(1, 1, -1, 1)), k.view(1, 1, 1, -1))[0, 0]


def hit_from(S, f, d, eye, t0, far=1500.0):  # Sea.hit with a start distance (along the flat direction) for every ray
    o0 = (eye[0] - 40, eye[1] - 220)
    m0 = S.long.map(*o0, 1060, 1100, 0.4, f)
    o1 = (eye[0] - 40, eye[1] - 1200)
    m1 = S.long.map(*o1, 1000, 1500, 1.6, f)
    dh = d[:, :2].norm(dim=1).clamp(min=1e-6)
    dx, dy, dz = d[:, 0] / dh, d[:, 1] / dh, d[:, 2] / dh
    t = t0.clone()
    lo = t.clone()
    act = torch.arange(len(d), device=D)
    hit = torch.zeros(len(d), dtype=torch.bool, device=D)
    E = [float(e) for e in eye]

    def ht(t, i):
        x, y = E[0] + t * dx[i], E[1] + t * dy[i]
        n = t < 170
        e = torch.empty_like(t)
        e[n] = lookup(m0[:1], o0, 0.4, x[n], y[n])[0]
        e[~n] = lookup(m1[:1], o1, 1.6, x[~n], y[~n])[0]
        return E[2] + t * dz[i] - e

    for it in range(2400):  # rays that graze a crest need many small steps
        h = ht(t[act], act)
        w = h < 0
        hit[act[w]] = True
        act = act[~w]
        h = h[~w]
        if len(act) == 0:
            break
        lo[act] = t[act]
        st = (0.3 * h.clamp(min=0.04) / (0.35 - dz[act]).clamp(min=0.05)).clamp(0.05, 14.0)
        st = torch.where(t[act] > 170, st.clamp(min=0.8), st)
        t[act] = t[act] + st
        act = act[t[act] < far]
    i = torch.where(hit)[0]
    a, b = lo[i], t[i]
    for _ in range(14):
        m = (a + b) / 2
        w = ht(m, i) < 0
        b = torch.where(w, m, b)
        a = torch.where(w, a, m)
    t[i] = b
    return t, hit, dx, dy, (m0, o0, m1, o1)


if __name__ == "__main__":
    fr = [int(x) for x in sys.argv[1].split(",")] if ":" not in sys.argv[1] else list(range(*map(int, sys.argv[1].split(":"))))
    sd, out = sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    w = Water(int(sys.argv[4]) if len(sys.argv) > 4 else 1920)
    for f in fr:
        t = time.time()
        m = w.frame(f, f"{sd}/w_{f:04d}.npz")
        torch.cuda.synchronize()
        t1 = time.time()
        np.savez(
            f"{out}/sea_{f:04d}.npz",
            **{
                k: (
                    v.cpu().numpy().astype(np.float32)
                    if torch.is_tensor(v) and v.is_floating_point()
                    else v.cpu().numpy() if torch.is_tensor(v) else v
                )
                for k, v in m.items()
            },
        )
        nd = w.drops(f"{out}/drops_{f:04d}.npz", m["eye"], m["A"])
        dk = w.deck(f, m["eye"], *ship(f))
        fd = f"{out}/deck_{f:04d}.npz"
        (np.savez(fd, **{k: v.cpu().numpy() for k, v in dk.items()}) if dk else os.remove(fd) if os.path.exists(fd) else None)
        print(
            f,
            "drops k",
            nd // 1000,
            "verts M",
            round(len(m["P"]) / 1e6, 2),
            "foam",
            round(float(m["foam"].mean()), 3),
            "GPU GB",
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            round(t1 - t, 1),
            "+",
            round(time.time() - t1, 1),
            "s",
            flush=True,
        )
