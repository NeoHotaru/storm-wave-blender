"""Free surface water on the GPU (NVIDIA Warp): particles + staggered grid, affine FLIP, pressure by multigrid CG, moving ship as solid with area fractions, ring of prescribed long waves around the box that travels with the ship."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, math, numpy as np, warp as wp

sys.path.insert(0, (PROJ + "src"))
wp.config.quiet = True
wp.config.kernel_cache_dir = HEAVY + "warp_cache"
wp.init()
wp.set_module_options({"enable_backward": False})
DEV = "cuda:0"
FPS = 29.921
GR = 9.81
f3, i3 = wp.array3d(dtype=wp.float32), wp.array3d(dtype=wp.int32)
v3a, h9a = wp.array(dtype=wp.vec3), wp.array(dtype=wp.mat33h)
fa = wp.array(dtype=wp.float32)
vec8h = wp.types.vector(length=8, dtype=wp.float16)
e8a = wp.array(dtype=vec8h)  # e8: label minus place (2), place where the pattern started minus place (3 + 3)


# ---------------------------------------------------------------- long waves
@wp.func
def w_eta(x: float, y: float, kx: fa, ky: fa, ph: fa, A: fa, B: fa, n: int):
    e = wp.vec3(0.0, 0.0, 0.0)
    for i in range(n):
        p = kx[i] * x + ky[i] * y - ph[i]
        c = wp.cos(p)
        s = wp.sin(p)
        g = B[i] * c - A[i] * s
        e += wp.vec3(A[i] * c + B[i] * s, g * kx[i], g * ky[i])
    return e


@wp.kernel
def k_eta(eta: wp.array2d(dtype=wp.vec3), o: wp.vec3, dx: float, kx: fa, ky: fa, ph: fa, A: fa, B: fa, n: int):
    i, j = wp.tid()
    eta[i, j] = w_eta(o[0] + (float(i) + 0.5) * dx, o[1] + (float(j) + 0.5) * dx, kx, ky, ph, A, B, n)


@wp.func
def w_vel(x: float, y: float, z: float, e3: wp.vec3, kx: fa, ky: fa, kk: fa, om: fa, ph: fa, A: fa, B: fa, n: int):
    u = wp.vec3(0.0, 0.0, 0.0)
    d = wp.min(z - e3[0], 0.0)
    for i in range(n):
        p = kx[i] * x + ky[i] * y - ph[i]
        c = wp.cos(p)
        s = wp.sin(p)
        E = A[i] * c + B[i] * s
        q = om[i] * wp.exp(kk[i] * d)
        u += wp.vec3(q * E * kx[i] / kk[i], q * E * ky[i] / kk[i], q * (A[i] * s - B[i] * c))
    u[2] = u[2] + u[0] * e3[1] + u[1] * e3[2]
    return u


@wp.func
def ring_w(i: int, j: int, k: int, nx: int, ny: int, nb: int, nz: int, ns: int):  # 1 in the ring, falls to 0 over the sponge
    d = wp.min(wp.min(i, nx - 1 - i), wp.min(j, ny - 1 - j))
    d = wp.min(d, k + nb - nz)
    if d < nb:
        return 1.0
    if d >= nb + ns:
        return 0.0
    s = 1.0 - (float(d - nb) + 0.5) / float(ns)
    return s * s


@wp.kernel
def k_ringvel(
    ax: int,
    u: f3,
    o: wp.vec3,
    dx: float,
    eta: wp.array2d(dtype=wp.vec3),
    nx: int,
    ny: int,
    nz: int,
    nb: int,
    nbz: int,
    ns: int,
    rate: float,
    phis: f3,
    kx: fa,
    ky: fa,
    kk: fa,
    om: fa,
    ph: fa,
    A: fa,
    B: fa,
    n: int,
):
    i, j, k = wp.tid()
    a = wp.vec3(0.5, 0.5, 0.5)
    a[ax] = 0.0
    i0 = i
    j0 = j
    k0 = k
    w = ring_w(i, j, k, nx, ny, nb, nbz, ns)
    im = i
    jm = j
    km = k
    if ax == 0:
        im = i - 1
    if ax == 1:
        jm = j - 1
    if ax == 2:
        km = k - 1
    w = wp.max(w, ring_w(im, jm, km, nx, ny, nb, nbz, ns))
    if w <= 0.0:
        return
    x = o + dx * wp.vec3(float(i) + a[0], float(j) + a[1], float(k) + a[2])
    e = eta[wp.min(i, nx - 1), wp.min(j, ny - 1)]
    if x[2] > e[0] + 4.0:
        return
    v = w_vel(x[0], x[1], x[2], e, kx, ky, kk, om, ph, A, B, n)
    t = 1.0
    if w < 1.0:
        t = wp.min(1.0, w * rate)
    u[i, j, k] = wp.lerp(u[i, j, k], v[ax], t)


# ---------------------------------------------------------------- ship
@wp.func
def to_ship(p: wp.vec3, S: wp.vec3, Rt: wp.mat33, G: wp.vec3):
    return Rt * (p - S) + G


@wp.func
def s_sdf(q: wp.vec3, sd: f3, so: wp.vec3, sh: float):  # ship axes -> signed distance, + outside
    a = (q - so) / sh
    n0 = sd.shape[0]
    n1 = sd.shape[1]
    n2 = sd.shape[2]
    if a[0] < 0.0 or a[1] < 0.0 or a[2] < 0.0 or a[0] > float(n0 - 2) or a[1] > float(n1 - 2) or a[2] > float(n2 - 2):
        return 3.0
    i = int(a[0])
    j = int(a[1])
    k = int(a[2])
    fx = a[0] - float(i)
    fy = a[1] - float(j)
    fz = a[2] - float(k)
    c00 = wp.lerp(sd[i, j, k], sd[i + 1, j, k], fx)
    c10 = wp.lerp(sd[i, j + 1, k], sd[i + 1, j + 1, k], fx)
    c01 = wp.lerp(sd[i, j, k + 1], sd[i + 1, j, k + 1], fx)
    c11 = wp.lerp(sd[i, j + 1, k + 1], sd[i + 1, j + 1, k + 1], fx)
    return wp.lerp(wp.lerp(c00, c10, fy), wp.lerp(c01, c11, fy), fz)


@wp.kernel
def k_nodes(phis: f3, o: wp.vec3, dx: float, S: wp.vec3, Rt: wp.mat33, G: wp.vec3, sd: f3, so: wp.vec3, sh: float):
    i, j, k = wp.tid()
    phis[i, j, k] = s_sdf(to_ship(o + dx * wp.vec3(float(i), float(j), float(k)), S, Rt, G), sd, so, sh)


@wp.func
def fr2(a: float, b: float):  # share of an edge that lies outside the solid
    if a >= 0.0 and b >= 0.0:
        return 1.0
    if a < 0.0 and b < 0.0:
        return 0.0
    return wp.max(a, b) / (wp.max(a, b) - wp.min(a, b))


@wp.func
def fr4(a: float, b: float, c: float, d: float):
    return 0.5 * (fr2(a, b) + fr2(d, c)) * 0.5 + 0.5 * (fr2(a, d) + fr2(b, c)) * 0.5  # a b / d c around the face


@wp.kernel
def k_frac(ax: int, w: f3, p: f3):
    i, j, k = wp.tid()
    f = 1.0
    if ax == 0:
        f = fr4(p[i, j, k], p[i, j + 1, k], p[i, j + 1, k + 1], p[i, j, k + 1])
    if ax == 1:
        f = fr4(p[i, j, k], p[i + 1, j, k], p[i + 1, j, k + 1], p[i, j, k + 1])
    if ax == 2:
        f = fr4(p[i, j, k], p[i + 1, j, k], p[i + 1, j + 1, k], p[i, j + 1, k])
    if f < 0.05:
        f = 0.0
    w[i, j, k] = f


# ---------------------------------------------------------------- particles <-> grid
@wp.kernel
def k_p2g(
    x: v3a, v: v3a, C: h9a, o: wp.vec3, idx: float, dx: float, nx: int, ny: int, nz: int, u0: f3, u1: f3, u2: f3, m0: f3, m1: f3, m2: f3, cnt: i3
):
    p = wp.tid()
    g = (x[p] - o) * idx
    ci = int(g[0])
    cj = int(g[1])
    ck = int(g[2])
    if g[0] < 0.0 or g[1] < 0.0 or g[2] < 0.0 or ci >= nx or cj >= ny or ck >= nz:
        return
    wp.atomic_add(cnt, ci, cj, ck, 1)
    vel = v[p]
    c = C[p]
    for ax in range(3):
        h = g - wp.vec3(0.5, 0.5, 0.5)
        h[ax] = h[ax] + 0.5
        i0 = int(wp.floor(h[0]))
        j0 = int(wp.floor(h[1]))
        k0 = int(wp.floor(h[2]))
        f = h - wp.vec3(float(i0), float(j0), float(k0))
        ca = wp.vec3(float(c[ax, 0]), float(c[ax, 1]), float(c[ax, 2])) * dx
        va = vel[ax]
        for a in range(2):
            for b in range(2):
                for d in range(2):
                    i = i0 + a
                    j = j0 + b
                    k = k0 + d
                    if i < 0 or j < 0 or k < 0:
                        continue
                    if (
                        (ax == 0 and (i > nx or j >= ny or k >= nz))
                        or (ax == 1 and (i >= nx or j > ny or k >= nz))
                        or (ax == 2 and (i >= nx or j >= ny or k > nz))
                    ):
                        continue
                    wt = wp.abs(1.0 - float(a) - f[0]) * wp.abs(1.0 - float(b) - f[1]) * wp.abs(1.0 - float(d) - f[2])
                    q = wt * (va + ca[0] * (float(a) - f[0]) + ca[1] * (float(b) - f[1]) + ca[2] * (float(d) - f[2]))
                    if ax == 0:
                        wp.atomic_add(u0, i, j, k, q)
                        wp.atomic_add(m0, i, j, k, wt)
                    elif ax == 1:
                        wp.atomic_add(u1, i, j, k, q)
                        wp.atomic_add(m1, i, j, k, wt)
                    else:
                        wp.atomic_add(u2, i, j, k, q)
                        wp.atomic_add(m2, i, j, k, wt)


@wp.kernel
def k_norm(u: f3, m: f3, g: float, u_old: f3):
    i, j, k = wp.tid()
    w = m[i, j, k]
    if w > 1e-5:
        u[i, j, k] = u[i, j, k] / w
    else:
        u[i, j, k] = 0.0
    u_old[i, j, k] = u[i, j, k]


@wp.kernel
def k_grav(u: f3, m: f3, g: float):
    i, j, k = wp.tid()
    if m[i, j, k] > 1e-5:
        u[i, j, k] = u[i, j, k] + g


@wp.func
def tri(u: f3, h: wp.vec3):
    i = wp.clamp(int(wp.floor(h[0])), 0, u.shape[0] - 2)
    j = wp.clamp(int(wp.floor(h[1])), 0, u.shape[1] - 2)
    k = wp.clamp(int(wp.floor(h[2])), 0, u.shape[2] - 2)
    fx = wp.clamp(h[0] - float(i), 0.0, 1.0)
    fy = wp.clamp(h[1] - float(j), 0.0, 1.0)
    fz = wp.clamp(h[2] - float(k), 0.0, 1.0)
    return wp.lerp(
        wp.lerp(wp.lerp(u[i, j, k], u[i + 1, j, k], fx), wp.lerp(u[i, j + 1, k], u[i + 1, j + 1, k], fx), fy),
        wp.lerp(wp.lerp(u[i, j, k + 1], u[i + 1, j, k + 1], fx), wp.lerp(u[i, j + 1, k + 1], u[i + 1, j + 1, k + 1], fx), fy),
        fz,
    )


@wp.func
def vat(u0: f3, u1: f3, u2: f3, g: wp.vec3):
    return wp.vec3(tri(u0, g - wp.vec3(0.0, 0.5, 0.5)), tri(u1, g - wp.vec3(0.5, 0.0, 0.5)), tri(u2, g - wp.vec3(0.5, 0.5, 0.0)))


@wp.kernel
def k_g2p(
    x: v3a,
    v: v3a,
    C: h9a,
    o: wp.vec3,
    idx: float,
    dx: float,
    dt: float,
    al: float,
    nx: int,
    ny: int,
    nz: int,
    u0: f3,
    u1: f3,
    u2: f3,
    b0: f3,
    b1: f3,
    b2: f3,
    S1: wp.vec3,
    R1t: wp.mat33,
    G: wp.vec3,
    Vs: wp.vec3,
    Om: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    grav: float,
):
    p = wp.tid()
    g = (x[p] - o) * idx
    if g[0] < 0.0 or g[1] < 0.0 or g[2] < 0.0 or g[0] >= float(nx) or g[1] >= float(ny) or g[2] >= float(nz) - 1.0:
        v[p] = v[p] + wp.vec3(0.0, 0.0, -grav * dt)
        x[p] = x[p] + v[p] * dt
        return
    new = wp.vec3(0.0, 0.0, 0.0)
    old = wp.vec3(0.0, 0.0, 0.0)
    cm = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for ax in range(3):
        h = g - wp.vec3(0.5, 0.5, 0.5)
        h[ax] = h[ax] + 0.5
        nxa = nx
        nya = ny
        nza = nz
        if ax == 0:
            nxa = nx + 1
        if ax == 1:
            nya = ny + 1
        if ax == 2:
            nza = nz + 1
        i0 = wp.clamp(int(wp.floor(h[0])), 0, nxa - 2)
        j0 = wp.clamp(int(wp.floor(h[1])), 0, nya - 2)
        k0 = wp.clamp(int(wp.floor(h[2])), 0, nza - 2)
        f = wp.vec3(wp.clamp(h[0] - float(i0), 0.0, 1.0), wp.clamp(h[1] - float(j0), 0.0, 1.0), wp.clamp(h[2] - float(k0), 0.0, 1.0))
        s = float(0.0)
        so_ = float(0.0)
        gr = wp.vec3(0.0, 0.0, 0.0)
        for a in range(2):
            for b in range(2):
                for d in range(2):
                    i = i0 + a
                    j = j0 + b
                    k = k0 + d
                    q = 0.0
                    r = 0.0
                    if ax == 0:
                        q = u0[i, j, k]
                        r = b0[i, j, k]
                    elif ax == 1:
                        q = u1[i, j, k]
                        r = b1[i, j, k]
                    else:
                        q = u2[i, j, k]
                        r = b2[i, j, k]
                    wa = wp.abs(1.0 - float(a) - f[0])
                    wb = wp.abs(1.0 - float(b) - f[1])
                    wd = wp.abs(1.0 - float(d) - f[2])
                    s += wa * wb * wd * q
                    so_ += wa * wb * wd * r
                    sa = 2.0 * float(a) - 1.0
                    sb = 2.0 * float(b) - 1.0
                    sc = 2.0 * float(d) - 1.0
                    gr += q * wp.vec3(sa * wb * wd, wa * sb * wd, wa * wb * sc)
        new[ax] = s
        old[ax] = so_
        cm[ax, 0] = gr[0] * idx
        cm[ax, 1] = gr[1] * idx
        cm[ax, 2] = gr[2] * idx
    vn = new + al * (v[p] - old)
    mid = vat(u0, u1, u2, g + 0.5 * dt * idx * new)
    xn = x[p] + dt * mid
    qs = to_ship(xn, S1, R1t, G)
    ds = s_sdf(qs, sd, so, sh)
    if ds < 0.25 * dx:
        ep = 0.5 * sh
        nn = wp.vec3(
            s_sdf(qs + wp.vec3(ep, 0.0, 0.0), sd, so, sh) - s_sdf(qs - wp.vec3(ep, 0.0, 0.0), sd, so, sh),
            s_sdf(qs + wp.vec3(0.0, ep, 0.0), sd, so, sh) - s_sdf(qs - wp.vec3(0.0, ep, 0.0), sd, so, sh),
            s_sdf(qs + wp.vec3(0.0, 0.0, ep), sd, so, sh) - s_sdf(qs - wp.vec3(0.0, 0.0, ep), sd, so, sh),
        )
        nn = wp.transpose(R1t) * wp.normalize(nn)
        xn = xn + (0.25 * dx - ds) * nn
        vs = Vs + wp.cross(Om, xn - S1)
        rn = wp.dot(vn - vs, nn)
        if rn < 0.0:
            vn = vn - rn * nn
    ok = wp.isfinite(vn[0] + vn[1] + vn[2] + xn[0] + xn[1] + xn[2])
    vl = wp.length(vn)
    if not ok:
        vn = Vs
        xn = x[p]
        cm = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    elif vl > 26.0:
        vn = vn * (26.0 / vl)
    x[p] = xn
    v[p] = vn
    C[p] = wp.mat33h(
        wp.float16(cm[0, 0]),
        wp.float16(cm[0, 1]),
        wp.float16(cm[0, 2]),
        wp.float16(cm[1, 0]),
        wp.float16(cm[1, 1]),
        wp.float16(cm[1, 2]),
        wp.float16(cm[2, 0]),
        wp.float16(cm[2, 1]),
        wp.float16(cm[2, 2]),
    )


# ---------------------------------------------------------------- cells: 0 air, 1 water to solve, 2 prescribed ring, 3 inside the ship
@wp.kernel
def k_flag(fl: i3, cnt: i3, rho: f3, phis: f3, nx: int, ny: int, nz: int, nb: int, nbz: int):
    i, j, k = wp.tid()
    f = 0
    rho[i, j, k] = wp.min(float(cnt[i, j, k]) / 8.0, 1.25)
    if cnt[i, j, k] > 0:
        f = 1
    if ring_w(i, j, k, nx, ny, nb, nbz, 1) >= 1.0:
        f = 2
    elif (
        phis[i, j, k] < 0.0
        and phis[i + 1, j, k] < 0.0
        and phis[i, j + 1, k] < 0.0
        and phis[i, j, k + 1] < 0.0
        and phis[i + 1, j + 1, k] < 0.0
        and phis[i + 1, j, k + 1] < 0.0
        and phis[i, j + 1, k + 1] < 0.0
        and phis[i + 1, j + 1, k + 1] < 0.0
    ):
        f = 3
    fl[i, j, k] = f


@wp.kernel
def k_smooth(a: f3, b: f3):
    i, j, k = wp.tid()
    nx = a.shape[0]
    ny = a.shape[1]
    nz = a.shape[2]
    b[i, j, k] = 0.4 * a[i, j, k] + 0.1 * (
        a[wp.max(i - 1, 0), j, k]
        + a[wp.min(i + 1, nx - 1), j, k]
        + a[i, wp.max(j - 1, 0), k]
        + a[i, wp.min(j + 1, ny - 1), k]
        + a[i, j, wp.max(k - 1, 0)]
        + a[i, j, wp.min(k + 1, nz - 1)]
    )


@wp.func
def theta(ri: float, rj: float):
    return wp.clamp((ri - 0.45) / wp.max(ri - rj, 1e-3), 0.2, 1.0)


@wp.func
def svel(x: wp.vec3, S: wp.vec3, Vs: wp.vec3, Om: wp.vec3):
    return Vs + wp.cross(Om, x - S)


@wp.kernel
def k_build(
    fl: i3,
    rho: f3,
    cnt: i3,
    w0: f3,
    w1: f3,
    w2: f3,
    u0: f3,
    u1: f3,
    u2: f3,
    o: wp.vec3,
    dx: float,
    S: wp.vec3,
    Vs: wp.vec3,
    Om: wp.vec3,
    dg: f3,
    ox: f3,
    oy: f3,
    oz: f3,
    b: f3,
    kd: float,
):
    i, j, k = wp.tid()
    dg[i, j, k] = 0.0
    ox[i, j, k] = 0.0
    oy[i, j, k] = 0.0
    oz[i, j, k] = 0.0
    b[i, j, k] = 0.0
    if fl[i, j, k] != 1:
        return
    d = float(0.0)
    r = float(0.0)
    nfl = int(0)
    c = o + dx * wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    h = 0.5 * dx
    ri = rho[i, j, k]
    for s in range(6):
        a = s / 2
        m = s % 2
        ii = i
        jj = j
        kk = k
        fi = i
        fj = j
        fk = k
        sg = 2.0 * float(m) - 1.0
        q = c
        if a == 0:
            ii = i + 2 * m - 1
            fi = i + m
            q = c + wp.vec3(sg * h, 0.0, 0.0)
        if a == 1:
            jj = j + 2 * m - 1
            fj = j + m
            q = c + wp.vec3(0.0, sg * h, 0.0)
        if a == 2:
            kk = k + 2 * m - 1
            fk = k + m
            q = c + wp.vec3(0.0, 0.0, sg * h)
        w = 0.0
        u = 0.0
        if a == 0:
            w = w0[fi, fj, fk]
            u = u0[fi, fj, fk]
        if a == 1:
            w = w1[fi, fj, fk]
            u = u1[fi, fj, fk]
        if a == 2:
            w = w2[fi, fj, fk]
            u = u2[fi, fj, fk]
        us = svel(q, S, Vs, Om)[a]
        r -= sg * (w * u + (1.0 - w) * us)
        if kk >= fl.shape[2]:
            d += w
            continue
        t = fl[ii, jj, kk]
        if t == 1 or t == 2:
            nfl += 1
        if t == 1:
            d += w
            if m == 1:
                if a == 0:
                    ox[i, j, k] = w
                if a == 1:
                    oy[i, j, k] = w
                if a == 2:
                    oz[i, j, k] = w
        elif t == 0:
            d += w / theta(ri, rho[ii, jj, kk])
    if nfl == 6:
        r += kd * dx * wp.clamp((float(cnt[i, j, k]) - 8.0) / 8.0, -0.5, 1.0)
    elif cnt[i, j, k] > 11:
        r += kd * dx * wp.min((float(cnt[i, j, k]) - 11.0) / 8.0, 1.0)
    dg[i, j, k] = d
    if d > 1e-6:
        b[i, j, k] = r


@wp.kernel
def k_grad(ax: int, u: f3, w: f3, p: f3, fl: i3, rho: f3, val: i3, o: wp.vec3, dx: float, S: wp.vec3, Vs: wp.vec3, Om: wp.vec3):
    i, j, k = wp.tid()
    im = i
    jm = j
    km = k
    a = wp.vec3(0.5, 0.5, 0.5)
    a[ax] = 0.0
    val[i, j, k] = 0
    if ax == 0:
        im = i - 1
    if ax == 1:
        jm = j - 1
    if ax == 2:
        km = k - 1
    inb = i < fl.shape[0] and j < fl.shape[1] and k < fl.shape[2]
    inm = im >= 0 and jm >= 0 and km >= 0
    f1 = 0
    f0 = 0
    if inb:
        f1 = fl[i, j, k]
    if inm:
        f0 = fl[im, jm, km]
    if f1 == 2 or f0 == 2:
        val[i, j, k] = 1
        return
    if w[i, j, k] <= 0.0:
        u[i, j, k] = svel(o + dx * wp.vec3(float(i) + a[0], float(j) + a[1], float(k) + a[2]), S, Vs, Om)[ax]
        val[i, j, k] = 1
        return
    if f1 != 1 and f0 != 1:
        return
    p1 = 0.0
    p0 = 0.0
    t = 1.0
    if f1 == 1:
        p1 = p[i, j, k]
    if f0 == 1:
        p0 = p[im, jm, km]
    if f1 == 0 and inb:
        t = theta(rho[im, jm, km], rho[i, j, k])
    if f0 == 0 and inm:
        t = theta(rho[i, j, k], rho[im, jm, km])
    u[i, j, k] = u[i, j, k] - (p1 - p0) / t
    val[i, j, k] = 1


@wp.kernel
def k_extrap(u: f3, val: i3, u2: f3, val2: i3):
    i, j, k = wp.tid()
    u2[i, j, k] = u[i, j, k]
    val2[i, j, k] = val[i, j, k]
    if val[i, j, k] > 0:
        return
    s = float(0.0)
    n = int(0)
    if i > 0 and val[i - 1, j, k] > 0:
        s += u[i - 1, j, k]
        n += 1
    if j > 0 and val[i, j - 1, k] > 0:
        s += u[i, j - 1, k]
        n += 1
    if k > 0 and val[i, j, k - 1] > 0:
        s += u[i, j, k - 1]
        n += 1
    if i + 1 < u.shape[0] and val[i + 1, j, k] > 0:
        s += u[i + 1, j, k]
        n += 1
    if j + 1 < u.shape[1] and val[i, j + 1, k] > 0:
        s += u[i, j + 1, k]
        n += 1
    if k + 1 < u.shape[2] and val[i, j, k + 1] > 0:
        s += u[i, j, k + 1]
        n += 1
    if n > 0:
        u2[i, j, k] = s / float(n)
        val2[i, j, k] = 1


# ---------------------------------------------------------------- multigrid (unsmoothed aggregation) preconditioned CG
@wp.kernel
def k_coarse(dg: f3, ox: f3, oy: f3, oz: f3, D: f3, X: f3, Y: f3, Z: f3):
    i, j, k = wp.tid()
    d = float(0.0)
    x = float(0.0)
    y = float(0.0)
    z = float(0.0)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                p = 2 * i + a
                q = 2 * j + b
                r = 2 * k + c
                d += dg[p, q, r]
                if a == 0:
                    d -= 2.0 * ox[p, q, r]
                else:
                    x += ox[p, q, r]
                if b == 0:
                    d -= 2.0 * oy[p, q, r]
                else:
                    y += oy[p, q, r]
                if c == 0:
                    d -= 2.0 * oz[p, q, r]
                else:
                    z += oz[p, q, r]
    if d < 0.004:
        d = 0.0  # closed pocket: rounding noise must not become a divisor
    D[i, j, k] = 0.55 * d
    X[i, j, k] = 0.55 * x
    Y[i, j, k] = 0.55 * y
    Z[i, j, k] = 0.55 * z


@wp.func
def nbsum(p: f3, ox: f3, oy: f3, oz: f3, i: int, j: int, k: int):
    s = float(0.0)
    if i > 0:
        s += ox[i - 1, j, k] * p[i - 1, j, k]
    if j > 0:
        s += oy[i, j - 1, k] * p[i, j - 1, k]
    if k > 0:
        s += oz[i, j, k - 1] * p[i, j, k - 1]
    if i + 1 < p.shape[0]:
        s += ox[i, j, k] * p[i + 1, j, k]
    if j + 1 < p.shape[1]:
        s += oy[i, j, k] * p[i, j + 1, k]
    if k + 1 < p.shape[2]:
        s += oz[i, j, k] * p[i, j, k + 1]
    return s


@wp.kernel
def k_gs(p: f3, b: f3, dg: f3, ox: f3, oy: f3, oz: f3, col: int):
    i, j, h = wp.tid()
    k = 2 * h + ((i + j + col) & 1)
    if k >= p.shape[2]:
        return
    d = dg[i, j, k]
    if d > 1e-6:
        p[i, j, k] = (b[i, j, k] + nbsum(p, ox, oy, oz, i, j, k)) / d


@wp.kernel
def k_resid(p: f3, b: f3, dg: f3, ox: f3, oy: f3, oz: f3, r: f3):
    i, j, k = wp.tid()
    r[i, j, k] = 0.0
    if dg[i, j, k] > 1e-6:
        r[i, j, k] = b[i, j, k] + nbsum(p, ox, oy, oz, i, j, k) - dg[i, j, k] * p[i, j, k]


@wp.kernel
def k_apply(p: f3, dg: f3, ox: f3, oy: f3, oz: f3, q: f3):
    i, j, k = wp.tid()
    q[i, j, k] = dg[i, j, k] * p[i, j, k] - nbsum(p, ox, oy, oz, i, j, k)


@wp.kernel
def k_restrict(r: f3, B: f3):
    i, j, k = wp.tid()
    a = 2 * i
    b = 2 * j
    c = 2 * k
    B[i, j, k] = (
        r[a, b, c]
        + r[a + 1, b, c]
        + r[a, b + 1, c]
        + r[a, b, c + 1]
        + r[a + 1, b + 1, c]
        + r[a + 1, b, c + 1]
        + r[a, b + 1, c + 1]
        + r[a + 1, b + 1, c + 1]
    )


@wp.kernel
def k_prolong(P: f3, p: f3, dg: f3):
    i, j, k = wp.tid()
    if dg[i, j, k] > 1e-6:
        p[i, j, k] = p[i, j, k] + P[i / 2, j / 2, k / 2]


@wp.kernel
def k_axpy(y: f3, x: f3, a: float):
    i, j, k = wp.tid()
    y[i, j, k] = y[i, j, k] + a * x[i, j, k]


@wp.kernel
def k_xpay(y: f3, x: f3, a: float):
    i, j, k = wp.tid()
    y[i, j, k] = x[i, j, k] + a * y[i, j, k]


class MG:
    def __init__(s, dims, levels=5):
        s.L = []
        d = tuple(dims)
        for l in range(levels):
            s.L.append({n: wp.zeros(d, dtype=wp.float32, device=DEV) for n in ("p", "b", "r", "dg", "ox", "oy", "oz")} | {"d": d})
            d = tuple(x // 2 for x in d)
        s.z = wp.zeros(dims, dtype=wp.float32, device=DEV)
        s.q = wp.zeros(dims, dtype=wp.float32, device=DEV)
        s.sr = wp.zeros(dims, dtype=wp.float32, device=DEV)
        s.d = dims

    bad = 0

    def build(s):
        for a, b in zip(s.L[:-1], s.L[1:]):
            wp.launch(k_coarse, b["d"], [a[n] for n in ("dg", "ox", "oy", "oz")] + [b[n] for n in ("dg", "ox", "oy", "oz")], device=DEV)

    def gs(s, L, p, b, order, n):
        for _ in range(n):
            for c in order:
                wp.launch(k_gs, (L["d"][0], L["d"][1], (L["d"][2] + 1) // 2), [p, b, L["dg"], L["ox"], L["oy"], L["oz"], c], device=DEV)

    def cycle(s, r, z):
        n = len(s.L)
        wp.copy(s.L[0]["b"], r)
        for l in range(n - 1):
            L = s.L[l]
            L["p"].zero_()
            s.gs(L, L["p"], L["b"], (0, 1), 2 if l == 0 else 3)
            wp.launch(k_resid, L["d"], [L["p"], L["b"], L["dg"], L["ox"], L["oy"], L["oz"], L["r"]], device=DEV)
            wp.launch(k_restrict, s.L[l + 1]["d"], [L["r"], s.L[l + 1]["b"]], device=DEV)
        L = s.L[-1]
        L["p"].zero_()
        s.gs(L, L["p"], L["b"], (0, 1), 12)
        s.gs(L, L["p"], L["b"], (1, 0), 12)
        for l in range(n - 2, -1, -1):
            L = s.L[l]
            wp.launch(k_prolong, L["d"], [s.L[l + 1]["p"], L["p"], L["dg"]], device=DEV)
            s.gs(L, L["p"], L["b"], (1, 0), 2 if l == 0 else 3)
        wp.copy(z, s.L[0]["p"])

    def solve(s, x, b, tol=1e-3, itmax=40):  # x: start value and result
        A = s.L[0]
        M = [A[n] for n in ("dg", "ox", "oy", "oz")]
        r = wp.zeros_like(b)
        wp.launch(k_resid, s.d, [x, b] + M + [r], device=DEV)
        dot = lambda a, c: float(wp.utils.array_inner(a.flatten(), c.flatten()))
        b2 = dot(b, b) + 1e-20
        rr = dot(r, r)
        if rr < tol * tol * b2:
            return 0, math.sqrt(rr / b2)
        s.cycle(r, s.z)
        wp.copy(s.sr, s.z)
        rz = dot(r, s.z)
        for it in range(1, itmax + 1):
            wp.launch(k_apply, s.d, [s.sr] + M + [s.q], device=DEV)
            al = rz / (dot(s.sr, s.q) + 1e-30)
            if not (math.isfinite(al) and 0 < al < 50):
                s.bad += 1
                break
            wp.launch(k_axpy, s.d, [x, s.sr, al], device=DEV)
            wp.launch(k_axpy, s.d, [r, s.q, -al], device=DEV)
            rr = dot(r, r)
            if rr < tol * tol * b2 or not math.isfinite(rr):
                break
            s.cycle(r, s.z)
            rn = dot(r, s.z)
            wp.launch(k_xpay, s.d, [s.sr, s.z, rn / rz], device=DEV)
            rz = rn
        return it, math.sqrt(rr / b2)


# ---------------------------------------------------------------- filling, clearing, thinning
@wp.kernel
def k_keep(
    x: v3a,
    cid: wp.array(dtype=wp.int32),
    keep: wp.array(dtype=wp.int32),
    o: wp.vec3,
    idx: float,
    nx: int,
    ny: int,
    nz: int,
    nb: int,
    nbz: int,
    cnt: i3,
    seed: int,
    top: float,
):
    p = wp.tid()
    g = (x[p] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    ok = 1
    if i < nb or j < nb or i >= nx - nb or j >= ny - nb or k < nbz or x[p][2] > top:
        ok = 0
    if ok == 1 and k < nz:
        c = cnt[i, j, k]
        if c > 16:
            st = wp.rand_init(seed, p)
            ok = int(wp.randf(st) < 13.0 / float(c))
    keep[p] = ok


@wp.kernel
def k_gather(
    src: v3a, sv: v3a, sc: h9a, keep: wp.array(dtype=wp.int32), pre: wp.array(dtype=wp.int32), x: v3a, v: v3a, C: h9a, sa: fa, a: fa, se: e8a, e: e8a
):
    p = wp.tid()
    if keep[p] == 1:
        q = pre[p]
        x[q] = src[p]
        v[q] = sv[p]
        C[q] = sc[p]
        a[q] = sa[p]
        e[q] = se[p]


@wp.kernel
def k_seedcount(
    need: wp.array(dtype=wp.int32),
    fl: i3,
    cnt: i3,
    eta: wp.array2d(dtype=wp.vec3),
    o: wp.vec3,
    dx: float,
    nx: int,
    ny: int,
    nz: int,
    nb: int,
    nbz: int,
    phis: f3,
    full: int,
):
    t = wp.tid()
    i = t / (ny * nz)
    j = (t / nz) % ny
    k = t % nz
    r = ring_w(i, j, k, nx, ny, nb, nbz, 1) >= 1.0
    z = o[2] + dx * float(k)
    n = 0
    if phis[i, j, k] < 0.0 and phis[i + 1, j + 1, k + 1] < 0.0:
        need[t] = 0
        return
    if r or full == 1:
        if z < eta[i, j][0]:
            n = 8
    elif i > 1 and j > 1 and k > 1 and i < nx - 2 and j < ny - 2 and k < nz - 2:
        c = cnt[i, j, k]
        if (
            c < 4
            and cnt[i - 1, j, k] > 3
            and cnt[i + 1, j, k] > 3
            and cnt[i, j - 1, k] > 3
            and cnt[i, j + 1, k] > 3
            and cnt[i, j, k - 1] > 3
            and cnt[i, j, k + 1] > 3
        ):
            n = 6 - c
    need[t] = n


@wp.kernel
def k_seed(
    need: wp.array(dtype=wp.int32),
    pre: wp.array(dtype=wp.int32),
    base: int,
    eta: wp.array2d(dtype=wp.vec3),
    o: wp.vec3,
    idx: float,
    dx: float,
    ny: int,
    nz: int,
    seed: int,
    u0: f3,
    u1: f3,
    u2: f3,
    x: v3a,
    v: v3a,
    C: h9a,
    isring: int,
    full: int,
    cap: int,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    kx: fa,
    ky: fa,
    kk: fa,
    om: fa,
    ph: fa,
    A: fa,
    B: fa,
    n: int,
):
    t = wp.tid()
    m = need[t]
    if m == 0:
        return
    i = t / (ny * nz)
    j = (t / nz) % ny
    k = t % nz
    st = wp.rand_init(seed, t)
    nx = eta.shape[0]
    for a in range(m):
        q = base + pre[t] + a
        if q >= cap:
            return
        r = wp.vec3(float(a & 1), float((a >> 1) & 1), float((a >> 2) & 1)) * 0.5 + 0.5 * wp.vec3(wp.randf(st), wp.randf(st), wp.randf(st))
        g = wp.vec3(float(i), float(j), float(k)) + r
        y = o + dx * g
        ex = wp.clamp(g[0] - 0.5, 0.0, float(nx - 1) - 0.001)
        ey = wp.clamp(g[1] - 0.5, 0.0, float(ny - 1) - 0.001)
        a0 = int(ex)
        b0 = int(ey)
        fx = ex - float(a0)
        fy = ey - float(b0)
        a1 = wp.min(a0 + 1, nx - 1)
        b1 = wp.min(b0 + 1, ny - 1)
        e = wp.lerp(wp.lerp(eta[a0, b0], eta[a1, b0], fx), wp.lerp(eta[a0, b1], eta[a1, b1], fx), fy)
        bad = s_sdf(to_ship(y, S, Rt, G), sd, so, sh) < 0.0
        if m == 8 and y[2] > e[0]:
            bad = True
        if bad:
            y = wp.vec3(0.0, 0.0, 1.0e6)
        x[q] = y
        C[q] = wp.mat33h(
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
            wp.float16(0.0),
        )
        if full == 1:
            v[q] = w_vel(y[0], y[1], wp.min(y[2], 50.0), e, kx, ky, kk, om, ph, A, B, n)
        else:
            v[q] = vat(u0, u1, u2, g)


@wp.kernel
def k_cell(x: v3a, key: wp.array(dtype=wp.int32), val: wp.array(dtype=wp.int32), o: wp.vec3, idx: float, nx: int, ny: int, nz: int):
    p = wp.tid()
    g = (x[p] - o) * idx
    key[p] = (wp.clamp(int(g[0]), 0, nx - 1) * ny + wp.clamp(int(g[1]), 0, ny - 1)) * nz + wp.clamp(int(g[2]), 0, nz - 1)
    val[p] = p


@wp.kernel
def k_perm(src: v3a, sv: v3a, sc: h9a, val: wp.array(dtype=wp.int32), x: v3a, v: v3a, C: h9a, sa: fa, a: fa, se: e8a, e: e8a):
    p = wp.tid()
    q = val[p]
    x[p] = src[q]
    v[p] = sv[q]
    C[p] = sc[q]
    a[p] = sa[q]
    e[p] = se[q]


@wp.kernel
def k_disp(
    d: wp.array2d(dtype=wp.vec2), o: wp.vec3, dx: float, kx: fa, ky: fa, kk: fa, ph: fa, A: fa, B: fa, n: int
):  # how far the long waves have carried the water that is now at a place
    i, j = wp.tid()
    x = o[0] + (float(i) + 0.5) * dx
    y = o[1] + (float(j) + 0.5) * dx
    r = wp.vec2(0.0, 0.0)
    for a in range(n):
        p = kx[a] * x + ky[a] * y - ph[a]
        g = (B[a] * wp.cos(p) - A[a] * wp.sin(p)) / kk[a]
        r += wp.vec2(g * kx[a], g * ky[a])
    d[i, j] = r


@wp.func
def disp_at(d: wp.array2d(dtype=wp.vec2), g: wp.vec3):
    a = wp.clamp(g[0] - 0.5, 0.0, float(d.shape[0]) - 1.001)
    b = wp.clamp(g[1] - 0.5, 0.0, float(d.shape[1]) - 1.001)
    i = int(a)
    j = int(b)
    f = a - float(i)
    h = b - float(j)
    return wp.lerp(wp.lerp(d[i, j], d[i + 1, j], f), wp.lerp(d[i, j + 1], d[i + 1, j + 1], f), h)


@wp.kernel
def k_einit(x: v3a, e: e8a, a: fa, d: wp.array2d(dtype=wp.vec2), o: wp.vec3, idx: float, base: int):
    p = base + wp.tid()
    q = disp_at(d, (x[p] - o) * idx)
    z = wp.float16(0.0)
    e[p] = vec8h(wp.float16(-q[0]), wp.float16(-q[1]), z, z, z, z, z, z)
    a[p] = 0.0


@wp.kernel
def k_extra(x: v3a, xo: v3a, a: fa, e: e8a, d: wp.array2d(dtype=wp.vec2), o: wp.vec3, idx: float, kl: float, ra: int, rb: int):
    p = wp.tid()
    m = x[p] - xo[p]
    q = e[p]
    t = disp_at(d, (x[p] - o) * idx)
    w = kl * (1.0 - a[p]) * (1.0 - a[p])
    lx = wp.lerp(float(q[0]) - m[0], -t[0], w)
    ly = wp.lerp(float(q[1]) - m[1], -t[1], w)
    f = 1.0 - float(ra)
    g = 1.0 - float(rb)
    e[p] = vec8h(
        wp.float16(lx),
        wp.float16(ly),
        wp.float16(f * (float(q[2]) - m[0])),
        wp.float16(f * (float(q[3]) - m[1])),
        wp.float16(f * (float(q[4]) - m[2])),
        wp.float16(g * (float(q[5]) - m[0])),
        wp.float16(g * (float(q[6]) - m[1])),
        wp.float16(g * (float(q[7]) - m[2])),
    )


@wp.kernel
def k_nudge(
    ax: int,
    u: f3,
    o: wp.vec3,
    dx: float,
    eta: wp.array2d(dtype=wp.vec3),
    htop: wp.array2d(dtype=float),
    tr: fa,
    th: float,
    rate: float,
    x0: float,
    kx: fa,
    ky: fa,
    kk: fa,
    om: fa,
    ph: fa,
    A: fa,
    B: fa,
    n: int,
):  # gentle pull to the wave set ahead of the bow
    i, j, k = wp.tid()
    a = wp.vec3(0.5, 0.5, 0.5)
    a[ax] = 0.0
    x = o + dx * wp.vec3(float(i) + a[0], float(j) + a[1], float(k) + a[2])
    e = eta[wp.min(i, eta.shape[0] - 1), wp.min(j, eta.shape[1] - 1)]
    sc = tr[wp.min(j, tr.shape[0] - 1)]
    e = e * sc
    if x[2] > e[0] + 1.0 or x[0] < x0:
        return
    v = w_vel(x[0], x[1], x[2], e, kx, ky, kk, om, ph, A, B, n) * sc
    if ax == 2 and th > 0.0:
        h = htop[wp.min(i, eta.shape[0] - 1), wp.min(j, eta.shape[1] - 1)]
        if h > -50.0:
            v[2] = v[2] + wp.clamp((e[0] - h) / th, -4.0, 4.0) * wp.exp(-0.12 * wp.max(h - x[2], 0.0))
    u[i, j, k] = wp.lerp(u[i, j, k], v[ax], rate * wp.min(1.0, (x[0] - x0) / 6.0))


@wp.kernel
def k_top(rs: f3, phis: f3, o: wp.vec3, dx: float, h: wp.array2d(dtype=float)):  # height of the water over every column, counted from below
    i, j = wp.tid()
    z = float(-100.0)
    for k in range(rs.shape[2] - 1):
        if rs[i, j, k] > 0.5 and rs[i, j, k + 1] <= 0.5:
            if phis[i, j, k] > 0.8:
                z = o[2] + (float(k) + 0.5 + (rs[i, j, k] - 0.5) / wp.max(rs[i, j, k] - rs[i, j, k + 1], 1e-3)) * dx
            break
    h[i, j] = z


@wp.kernel
def k_push(
    ax: int, u: f3, o: wp.vec3, dx: float, xc: fa, zc: fa, am: fa, V: wp.vec3, lx: float, lz: float, rate: float, na: float, nl: float, tm: float
):  # drives the top of a crest forward so that it topples
    i, j, k = wp.tid()
    a = wp.vec3(0.5, 0.5, 0.5)
    a[ax] = 0.0
    x = o + dx * wp.vec3(float(i) + a[0], float(j) + a[1], float(k) + a[2])
    q = wp.min(j, xc.shape[0] - 1)
    w = am[q]
    if w <= 0.0:
        return
    t = wp.clamp((x[2] - zc[q] + lz) / lz, 0.0, 1.0)
    d = (x[0] - xc[q] + 0.3 * lx) / lx
    w = wp.min(w * rate * t * t * wp.exp(-d * d), 1.0)
    c = wp.curlnoise(wp.rand_init(77), (x - V * tm) / nl, wp.uint32(2))
    u[i, j, k] = wp.lerp(u[i, j, k], V[ax] + na * c[ax], w)


@wp.kernel
def k_lipair(x: v3a, a: fa, o: wp.vec3, dx: float, xc: fa, zc: fa, am: fa, lx: float, lz: float, rate: float):
    p = wp.tid()
    q = wp.clamp(int((x[p][1] - o[1]) / dx), 0, xc.shape[0] - 1)
    w = am[q]
    if w <= 0.0:
        return
    t = wp.clamp((x[p][2] - zc[q] + lz) / lz, 0.0, 1.0)
    d = (x[p][0] - xc[q] + 0.3 * lx) / lx
    a[p] = wp.min(1.0, a[p] + rate * w * t * wp.exp(-d * d))


@wp.kernel
def k_slide(
    x: v3a, a: fa, o: wp.vec3, dx: float, xc: fa, zc: fa, am: fa, top: wp.array2d(dtype=float), depth: float, rate: float, y0: float, tm: float
):  # broken water that slides down the front of the wave below the crest
    p = wp.tid()
    g = (x[p] - o) / dx
    q = wp.clamp(int(g[1]), 0, xc.shape[0] - 1)
    w = am[q]
    if w <= 0.02 or x[p][0] > xc[q] + 1.5 or x[p][0] < xc[q] - 16.0:
        return
    h = top[wp.clamp(int(g[0]), 0, top.shape[0] - 1), q]
    if x[p][2] < h - 0.8:
        return
    s9 = wp.rand_init(63)
    y = x[p][1] - y0
    n = (
        1.0
        + 0.55 * wp.noise(s9, wp.vec3(y / 1.7, tm * 0.9, 2.0))
        + 0.45 * wp.noise(s9, wp.vec3(y / 0.6, tm * 1.6, 7.0))
        + 0.3 * wp.noise(s9, wp.vec3(y / 0.5, x[p][2] / 0.5, tm * 2.0))
    )
    k = wp.clamp((depth * w * n - (zc[q] - x[p][2])) / 0.6, 0.0, 1.0)
    a[p] = wp.min(1.0, a[p] + rate * k)


@wp.kernel
def k_deckdrag(
    ax: int, u: f3, o: wp.vec3, dx: float, S: wp.vec3, Rt: wp.mat33, G: wp.vec3, Vs: wp.vec3, Om: wp.vec3, k: float
):  # water that runs over the deck breaks up and is slowed towards the ship
    i, j, h = wp.tid()
    a = wp.vec3(0.5, 0.5, 0.5)
    a[ax] = 0.0
    x = o + dx * wp.vec3(float(i) + a[0], float(j) + a[1], float(h) + a[2])
    q = to_ship(x, S, Rt, G)
    if q[0] < 0.4 or q[0] > 25.0 or wp.abs(q[1]) > 10.0 or q[2] < 0.4 or q[2] > 16.0:
        return
    u[i, j, h] = wp.lerp(
        u[i, j, h], svel(x, S, Vs, Om)[ax], k * wp.clamp((25.0 - q[0]) / 5.0, 0.0, 1.0) * wp.clamp((10.0 - wp.abs(q[1])) / 3.0, 0.0, 1.0)
    )


def last(pre, a, n):
    return int(pre[n - 1 : n].numpy()[0]) + int(a[n - 1 : n].numpy()[0]) if n else 0


@wp.kernel
def k_mom(x: v3a, v: v3a, air: fa, o: wp.vec3, idx: float, nx: int, ny: int, nz: int, mv: wp.array3d(dtype=wp.vec4), mc: wp.array3d(dtype=wp.vec2)):
    p = wp.tid()
    g = (x[p] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
        return
    u = v[p]
    wp.atomic_add(mv, i, j, k, wp.vec4(u[0], u[1], u[2], wp.dot(u, u)))
    wp.atomic_add(mc, i, j, k, wp.vec2(1.0, air[p]))


@wp.kernel
def k_box4(a: wp.array3d(dtype=wp.vec4), b: wp.array3d(dtype=wp.vec4), ax: int):
    i, j, k = wp.tid()
    s = a[i, j, k]
    if ax == 0:
        s += a[wp.max(i - 1, 0), j, k] + a[wp.min(i + 1, a.shape[0] - 1), j, k]
    if ax == 1:
        s += a[i, wp.max(j - 1, 0), k] + a[i, wp.min(j + 1, a.shape[1] - 1), k]
    if ax == 2:
        s += a[i, j, wp.max(k - 1, 0)] + a[i, j, wp.min(k + 1, a.shape[2] - 1)]
    b[i, j, k] = s


@wp.kernel
def k_box2(a: wp.array3d(dtype=wp.vec2), b: wp.array3d(dtype=wp.vec2), ax: int):
    i, j, k = wp.tid()
    s = a[i, j, k]
    if ax == 0:
        s += a[wp.max(i - 1, 0), j, k] + a[wp.min(i + 1, a.shape[0] - 1), j, k]
    if ax == 1:
        s += a[i, wp.max(j - 1, 0), k] + a[i, wp.min(j + 1, a.shape[1] - 1), k]
    if ax == 2:
        s += a[i, j, wp.max(k - 1, 0)] + a[i, j, wp.min(k + 1, a.shape[2] - 1)]
    b[i, j, k] = s


@wp.kernel
def k_air(
    x: v3a,
    air: fa,
    o: wp.vec3,
    idx: float,
    nx: int,
    ny: int,
    nz: int,
    mv: wp.array3d(dtype=wp.vec4),
    mc: wp.array3d(dtype=wp.vec2),
    dt: float,
    v0: float,
    v1: float,
    rate: float,
    tau: float,
):
    p = wp.tid()
    g = (x[p] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
        air[p] = wp.min(1.0, air[p] + dt * 3.0)
        return
    m = mc[i, j, k]
    n = m[0]
    if n < 1.0:
        return
    q = mv[i, j, k] / n
    var = wp.max(q[3] - q[0] * q[0] - q[1] * q[1] - q[2] * q[2], 0.0)
    open = wp.clamp((205.0 - n) / 60.0, 0.0, 1.0)
    s = wp.clamp((var - v0) / v1, 0.0, 1.0) * open
    thin = wp.clamp((60.0 - n) / 50.0, 0.0, 1.0)
    a = air[p]
    near = m[1] / n
    a = wp.lerp(a, near, wp.min(1.0, dt * 1.5))
    a = a + dt * rate * (s * (1.0 - a) + 0.25 * thin * (1.0 - a))
    air[p] = wp.clamp(a - dt * a / tau, 0.0, 1.0)


@wp.kernel
def k_volume(
    cnt: i3, eta: wp.array2d(dtype=wp.vec3), phis: f3, o: wp.vec3, dx: float, nx: int, ny: int, nz: int, nb: int, nbz: int, out: wp.array(dtype=float)
):
    i, j, k = wp.tid()
    if i < nb or j < nb or k < nbz or i >= nx - nb or j >= ny - nb:
        return
    if phis[i, j, k] + phis[i + 1, j + 1, k + 1] < 0.0:
        return
    wp.atomic_add(out, 0, wp.min(1.0, float(cnt[i, j, k]) / 7.0))
    wp.atomic_add(out, 1, wp.clamp((eta[i, j][0] - o[2]) / dx - float(k), 0.0, 1.0))


@wp.kernel
def k_bottom(u: f3, w: float, nx: int, ny: int, nb: int, nbz: int):
    i, j, k = wp.tid()
    if i < nb or j < nb or i >= nx - nb or j >= ny - nb:
        return
    u[i, j, k] = u[i, j, k] + w


class Flip:
    def __init__(
        s, dx, box, sdf=None, cap=None, nb=6, nbz=3, ns=10, al=0.97
    ):  # box: (x0, x1, y0, y1, z0, z1): x, y from the eye's place (ship), z world
        import waves

        s.mo = waves.mo
        s.L = waves.Long()
        s.dx = dx
        s.box = box
        f = lambda n: int(math.ceil(n / 32) * 32)
        s.nx, s.ny, s.nz = f((box[1] - box[0]) / dx), f((box[3] - box[2]) / dx), int(math.ceil((box[5] - box[4]) / dx / 16) * 16)
        s.nb, s.nbz, s.ns, s.al = nb, nbz, ns, al
        d = (s.nx, s.ny, s.nz)
        s.d = d
        z = lambda q, t=wp.float32: wp.zeros(q, dtype=t, device=DEV)
        fd = [(s.nx + 1, s.ny, s.nz), (s.nx, s.ny + 1, s.nz), (s.nx, s.ny, s.nz + 1)]
        s.fd = fd
        s.u = [z(q) for q in fd]
        s.uo = [z(q) for q in fd]
        s.m = [z(q) for q in fd]
        s.w = [z(q) for q in fd]
        s.vl = [z(q, wp.int32) for q in fd]
        s.t = [z(q) for q in fd]
        s.tv = [z(q, wp.int32) for q in fd]
        s.cnt = z(d, wp.int32)
        s.fl = z(d, wp.int32)
        s.rho = z(d)
        s.rs = z(d)
        s.phis = z(tuple(q + 1 for q in d))
        s.eta = z((s.nx, s.ny), wp.vec3)
        s.p = z(d)
        s.mg = MG(d, 5 if min(d) >= 96 else 4)
        nc = s.nx * s.ny * s.nz
        s.need, s.pre = z(nc, wp.int32), z(nc, wp.int32)
        s.n = 0
        s.cap = cap or int(nc * 5.2)
        s.x, s.v = z(s.cap, wp.vec3), z(s.cap, wp.vec3)
        s.C = z(s.cap, wp.mat33h)
        s.x2, s.v2 = z(s.cap, wp.vec3), z(s.cap, wp.vec3)
        s.C2 = z(s.cap, wp.mat33h)
        s.keep, s.kpre = z(s.cap, wp.int32), z(s.cap, wp.int32)
        s.a, s.a2 = z(s.cap), z(s.cap)
        s.e, s.e2 = z(s.cap, vec8h), z(s.cap, vec8h)
        s.disp = z((s.nx, s.ny), wp.vec2)
        s.mv, s.mv2, s.mc, s.mc2 = z(d, wp.vec4), z(d, wp.vec4), z(d, wp.vec2), z(d, wp.vec2)
        a = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.float32, device=DEV)
        s.kx, s.ky, s.kk, s.om = a(s.L.kx), a(s.L.ky), a(s.L.k), a(s.L.om)
        s.ncp = len(s.L.kx)
        s.stepno = 0
        gj = s.L.G
        s.push = gj.get("push")
        s.trim = gj.get("trim", [])
        s.drag = gj.get("drag")
        s.nu = gj.get("nudge", 0)
        s.nudge = lambda f: 2.5 * float(np.clip((s.nu - f) / 10, 0, 1)) * (440 <= s.nu) * (f > 400)
        if sdf is None:
            s.sd = wp.full((4, 4, 4), 3.0, dtype=wp.float32, device=DEV)
            s.so = wp.vec3(0, 0, 0)
            s.sh = 1.0
        else:
            q = np.load(sdf)
            s.sd = wp.array(q["d"].astype(np.float32), dtype=wp.float32, device=DEV)
            s.so = wp.vec3(*[float(v) for v in q["o"]])
            s.sh = float(q["h"])
        s.G = wp.vec3(*[float(v) for v in s.mo["G"]])
        from scipy.interpolate import CubicSpline

        s.sp = {n: CubicSpline(s.mo["q"], s.mo[n]) for n in ("X", "Y", "Z", "yaw", "pitch", "roll")}

    def ship(s, f):
        g = [float(s.sp[n](f)) for n in ("X", "Y", "Z", "yaw", "pitch", "roll")]
        cy, sy, cp, sp, cr, sr = np.cos(g[3]), np.sin(g[3]), np.cos(g[4]), np.sin(g[4]), np.cos(g[5]), np.sin(g[5])
        M = (
            np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        )
        return np.array(g[:3]), M

    def frame(s, f):  # wave amplitudes, box place, ship
        A, B = s.L.amp(f)
        a = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.float32, device=DEV)
        s.A, s.B, s.ph = a(A), a(B), a(np.mod(s.L.om * f / FPS, 2 * np.pi))
        s.wv = [s.kx, s.ky, s.kk, s.om, s.ph, s.A, s.B, s.ncp]
        s.we = [s.kx, s.ky, s.ph, s.A, s.B, s.ncp]
        S, M = s.ship(f)
        e = 0.05
        S1, M1 = s.ship(f + e)
        S0, M0 = s.ship(f - e)
        s.S = wp.vec3(*S)
        s.Rt = wp.mat33(*M.T.ravel())
        s.Vs = wp.vec3(*((S1 - S0) * FPS / (2 * e)))
        W = (M1 - M0) @ M.T * FPS / (2 * e)
        s.Om = wp.vec3(W[2, 1], W[0, 2], W[1, 0])
        eye = S + M @ (np.array([0.0, 0, 0]) - s.mo["G"])
        s.on = np.array([math.floor((S[0] + 18.8 + s.box[0]) / s.dx) * s.dx, math.floor((S[1] + s.box[2]) / s.dx) * s.dx, s.box[4]])
        s.o = wp.vec3(*s.on)
        wp.launch(k_eta, (s.nx, s.ny), [s.eta, s.o, s.dx] + s.we, device=DEV)
        wp.launch(k_disp, (s.nx, s.ny), [s.disp, s.o, s.dx, s.kx, s.ky, s.kk, s.ph, s.A, s.B, s.ncp], device=DEV)
        wp.launch(k_nodes, s.phis.shape, [s.phis, s.o, s.dx, s.S, s.Rt, s.G, s.sd, s.so, s.sh], device=DEV)

    def seed(s, full):
        nc = s.nx * s.ny * s.nz
        wp.launch(k_seedcount, nc, [s.need, s.fl, s.cnt, s.eta, s.o, s.dx, s.nx, s.ny, s.nz, s.nb, s.nbz, s.phis, full], device=DEV)
        wp.utils.array_scan(s.need, s.pre, inclusive=False)
        add = last(s.pre, s.need, nc)
        add = min(add, s.cap - s.n)
        s.stepno += 1
        wp.launch(
            k_seed,
            nc,
            [
                s.need,
                s.pre,
                s.n,
                s.eta,
                s.o,
                1 / s.dx,
                s.dx,
                s.ny,
                s.nz,
                s.stepno * 7 + 3,
                s.u[0],
                s.u[1],
                s.u[2],
                s.x,
                s.v,
                s.C,
                1,
                full,
                s.cap,
                s.S,
                s.Rt,
                s.G,
                s.sd,
                s.so,
                s.sh,
            ]
            + s.wv,
            device=DEV,
        )
        (wp.launch(k_einit, add, [s.x, s.e, s.a, s.disp, s.o, 1 / s.dx, s.n], device=DEV) if add > 0 else None)
        s.n += add

    def start(s, f):
        s.frame(f)
        s.n = 0
        s.seed(1)
        s.f = f
        s.compact()

    def compact(s):
        a = lambda q, n=None: q[: s.n]
        wp.launch(k_keep, s.n, [s.x, None, s.keep, s.o, 1 / s.dx, s.nx, s.ny, s.nz, s.nb, s.nbz, s.cnt, s.stepno * 13 + 1, 1e5], device=DEV)
        wp.utils.array_scan(s.keep[: s.n], s.kpre[: s.n], inclusive=False)
        m = last(s.kpre, s.keep, s.n)
        wp.launch(k_gather, s.n, [s.x, s.v, s.C, s.keep, s.kpre, s.x2, s.v2, s.C2, s.a, s.a2, s.e, s.e2], device=DEV)
        s.x, s.x2, s.v, s.v2, s.C, s.C2, s.a, s.a2, s.e, s.e2 = s.x2, s.x, s.v2, s.v, s.C2, s.C, s.a2, s.a, s.e2, s.e
        s.n = m

    def sort(s):
        key, val = wp.zeros(2 * s.n, dtype=wp.int32, device=DEV), wp.zeros(2 * s.n, dtype=wp.int32, device=DEV)
        wp.launch(k_cell, s.n, [s.x, key, val, s.o, 1 / s.dx, s.nx, s.ny, s.nz], device=DEV)
        wp.utils.radix_sort_pairs(key, val, s.n)
        wp.launch(k_perm, s.n, [s.x, s.v, s.C, val, s.x2, s.v2, s.C2, s.a, s.a2, s.e, s.e2], device=DEV)
        s.x, s.x2, s.v, s.v2, s.C, s.C2, s.a, s.a2, s.e, s.e2 = s.x2, s.x, s.v2, s.v, s.C2, s.C, s.a2, s.a, s.e2, s.e

    def step(s, df):  # df: share of a frame
        dt = df / FPS
        L = wp.launch
        s.frame(s.f)
        T = s.T = {}
        t0 = time.time()

        def tick(n):
            nonlocal t0
            if s.timing:
                wp.synchronize_device(DEV)
                T[n] = T.get(n, 0) + time.time() - t0
                t0 = time.time()

        s.compact()
        s.seed(0) if s.stepno else None
        tick("seed")
        if s.stepno % 4 == 0 or s.stepno < 3:
            s.sort()
            tick("sort")
        for q in s.u + s.m:
            q.zero_()
        s.cnt.zero_()
        L(k_p2g, s.n, [s.x, s.v, s.C, s.o, 1 / s.dx, s.dx, s.nx, s.ny, s.nz] + s.u + s.m + [s.cnt], device=DEV)
        tick("p2g")
        for a in range(3):
            L(k_norm, s.fd[a], [s.u[a], s.m[a], 0.0, s.uo[a]], device=DEV)
            L(k_frac, s.fd[a], [a, s.w[a], s.phis], device=DEV)
        L(k_grav, s.fd[2], [s.u[2], s.m[2], -GR * dt], device=DEV)
        ng = s.nudge(s.f)
        if ng > 0:
            s.crest()
            y = s.on[1] + (np.arange(s.ny) + 0.5) * s.dx - float(s.S[1])
            s.tr = wp.array(
                np.prod([1 - r * np.exp(-(((y - yc) / wd) ** 2)) for yc, wd, r in s.trim] + [1 + 0 * y], 0).astype(np.float32),
                dtype=wp.float32,
                device=DEV,
            )
        for a in range(3):
            if ng > 0:
                L(k_nudge, s.fd[a], [a, s.u[a], s.o, s.dx, s.eta, s.htop, s.tr, 0.5, ng * dt, float(s.S[0]) + 18.8 + 24.0] + s.wv, device=DEV)
            if s.push and a != 1:
                s.crest_push(a, dt)
            dk = (
                0.0
                if not s.drag
                else (
                    float(np.interp(s.f, *np.array(s.drag["k"], float).T, left=0.0, right=0.0))
                    if isinstance(s.drag["k"], list)
                    else s.drag["k"] * (s.drag["f0"] < s.f < s.drag["f1"])
                )
            )
            if dk > 0 and a < 2:
                L(k_deckdrag, s.fd[a], [a, s.u[a], s.o, s.dx, s.S, s.Rt, s.G, s.Vs, s.Om, dk * dt], device=DEV)
            L(k_ringvel, s.fd[a], [a, s.u[a], s.o, s.dx, s.eta, s.nx, s.ny, s.nz, s.nb, s.nbz, s.ns, dt * 3.0, s.phis] + s.wv, device=DEV)
        vo = wp.zeros(2, dtype=wp.float32, device=DEV)
        L(k_volume, s.d, [s.cnt, s.eta, s.phis, s.o, s.dx, s.nx, s.ny, s.nz, s.nb, s.nbz, vo], device=DEV)
        vo = vo.numpy()
        s.vol = vo[0] * s.dx**3, vo[1] * s.dx**3
        area = (s.nx - 2 * s.nb) * (s.ny - 2 * s.nb) * s.dx**2
        s.wb = float(np.clip((vo[1] - vo[0]) * s.dx**3 / area / s.tau, -4, 4))
        L(k_bottom, (s.nx, s.ny, s.nbz + 1), [s.u[2], s.wb, s.nx, s.ny, s.nb, s.nbz], device=DEV)
        tick("ring")
        L(k_flag, s.d, [s.fl, s.cnt, s.rho, s.phis, s.nx, s.ny, s.nz, s.nb, s.nbz], device=DEV)
        L(k_smooth, s.d, [s.rho, s.rs], device=DEV)
        A = s.mg.L[0]
        b = s.rho
        L(
            k_build,
            s.d,
            [s.fl, s.rs, s.cnt] + s.w + s.u + [s.o, s.dx, s.S, s.Vs, s.Om, A["dg"], A["ox"], A["oy"], A["oz"], b, 1.0 / dt * 0.05],
            device=DEV,
        )
        s.mg.build()
        tick("build")
        s.p.zero_()
        s.it, s.res = s.mg.solve(s.p, b, 2e-3, 30)
        tick("solve")
        for a in range(3):
            L(k_grad, s.fd[a], [a, s.u[a], s.w[a], s.p, s.fl, s.rs, s.vl[a], s.o, s.dx, s.S, s.Vs, s.Om], device=DEV)
        for a in range(3):
            for _ in range(3):
                L(k_extrap, s.fd[a], [s.u[a], s.vl[a], s.t[a], s.tv[a]], device=DEV)
                L(k_extrap, s.fd[a], [s.t[a], s.tv[a], s.u[a], s.vl[a]], device=DEV)
        tick("extrap")
        S1, M1 = s.ship(s.f + df)
        wp.copy(s.x2, s.x, count=s.n)
        L(
            k_g2p,
            s.n,
            [s.x, s.v, s.C, s.o, 1 / s.dx, s.dx, dt, s.al, s.nx, s.ny, s.nz]
            + s.u
            + s.uo
            + [wp.vec3(*S1), wp.mat33(*M1.T.ravel()), s.G, s.Vs, s.Om, s.sd, s.so, s.sh, GR],
            device=DEV,
        )
        P = s.period
        c0, c1 = s.f, s.f + df
        ra = int(math.floor(c1 / P) > math.floor(c0 / P))
        rb = int(math.floor(c1 / P + 0.5) > math.floor(c0 / P + 0.5))
        L(k_extra, s.n, [s.x, s.x2, s.a, s.e, s.disp, s.o, 1 / s.dx, dt / 1.5, ra, rb], device=DEV)
        s.f += df
        s.stepno += 1
        tick("g2p")

    def aerate(s, df, v0=1.2, v1=6.0, rate=5.0, tau=3.0):  # once per frame: air mixed in where the water tears
        s.mv.zero_()
        s.mc.zero_()
        L = wp.launch
        L(k_mom, s.n, [s.x, s.v, s.a, s.o, 1 / s.dx, s.nx, s.ny, s.nz, s.mv, s.mc], device=DEV)
        for a in range(3):
            L(k_box4, s.d, [s.mv, s.mv2, a], device=DEV)
            L(k_box2, s.d, [s.mc, s.mc2, a], device=DEV)
            s.mv, s.mv2, s.mc, s.mc2 = s.mv2, s.mv, s.mc2, s.mc
        if s.push and s.push.get("slide") and s.push["slide"][0][0] < s.f < s.push["slide"][-1][0]:
            H, xc, zc = s.crest()
            y = s.on[1] + (np.arange(s.ny) + 0.5) * s.dx - float(s.S[1])
            am = np.zeros(s.ny)
            f32 = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.float32, device=DEV)
            for yc, wd, a, f0 in s.push["y"]:
                am = np.maximum(am, a * np.exp(-(((y - yc) / wd) ** 4)))
            L(
                k_slide,
                s.n,
                [
                    s.x,
                    s.a,
                    s.o,
                    s.dx,
                    f32(xc),
                    f32(zc),
                    f32(am),
                    s.htop,
                    float(np.interp(s.f, *np.array(s.push["slide"], float).T)),
                    14.0 * df / FPS,
                    float(s.S[1]),
                    s.f / FPS,
                ],
                device=DEV,
            )
        (
            L(k_lipair, s.n, [s.x, s.a, s.o, s.dx, *s.lip, s.push["lx"], s.push["lz"] * 0.8, s.push.get("air", 6.0) * df / FPS], device=DEV)
            if getattr(s, "lip", None) and s.push
            else None
        )
        L(k_air, s.n, [s.x, s.a, s.o, 1 / s.dx, s.nx, s.ny, s.nz, s.mv, s.mc, df / FPS, v0, v1, rate, tau], device=DEV)

    trim = []  # [(place across, width, share taken off the wave)] while it is guided
    push = None  # dict(f0, f1, V, lx, lz, rate, y=[(place across, half width, strength, first frame)])

    def crest(s):  # crest line ahead of the bow: x and height for every row of cells across
        h = getattr(s, "htop", None) or wp.zeros((s.nx, s.ny), dtype=wp.float32, device=DEV)
        s.htop = h
        wp.launch(k_top, (s.nx, s.ny), [s.rs, s.phis, s.o, s.dx, h], device=DEV)
        H = h.numpy()
        from scipy.ndimage import gaussian_filter, gaussian_filter1d

        x = s.on[0] + (np.arange(s.nx) + 0.5) * s.dx
        bow = float(s.S[0]) + 18.8 + 24.4
        g = (x > bow - 1.0) & (x < bow + 32.0) & (np.arange(s.nx) < s.nx - s.nb - 6)
        Q = gaussian_filter(np.where(H < -50, -4.0, H), (1.2, 1.5))
        Q = Q[g]
        i = Q.argmax(0)
        xc = x[g][i]
        zc = Q.max(0)
        return H, gaussian_filter1d(xc, 2.5 / s.dx), gaussian_filter1d(zc, 1.5 / s.dx)

    def crest_push(s, ax, dt):
        P = s.push
        if not P["f0"] <= s.f <= P["f1"]:
            s.lip = None
            return
        if ax == 0:
            H, s.xc, s.zc = s.crest()
        y = s.on[1] + (np.arange(s.ny) + 0.5) * s.dx - float(s.S[1])
        am = np.zeros(s.ny)
        for yc, wd, a, f0 in P["y"]:
            am = np.maximum(am, a * np.exp(-(((y - yc) / wd) ** 4)) * np.clip((s.f - f0) / 5, 0, 1))
        am *= np.clip((P["f1"] - s.f) / 4, 0, 1)
        a = lambda q: wp.array(np.asarray(q, np.float32), dtype=wp.float32, device=DEV)
        wp.launch(
            k_push,
            s.fd[ax],
            [
                ax,
                s.u[ax],
                s.o,
                s.dx,
                a(s.xc),
                a(s.zc),
                a(am),
                wp.vec3(-P["V"], 0.0, P.get("Vz", 1.0)),
                P["lx"],
                P["lz"],
                P["rate"] * dt,
                P.get("noise", 0.0),
                P.get("nl", 1.6),
                s.f / FPS,
            ],
            device=DEV,
        )
        s.lip = (a(s.xc), a(s.zc), a(am))

    timing = False
    tau = 0.5
    period = 14  # frames after which a carried pattern starts anew (two of them, half a period apart)


if __name__ == "__main__":
    dx = float(sys.argv[1])
    f0, f1 = int(sys.argv[2]), int(sys.argv[3])
    F = Flip(dx, (-6, 58, -22, 22, -14.5, 15))
    print("grid", F.d, "cells M", np.prod(F.d) / 1e6)
    F.start(f0)
    print("particles M", F.n / 1e6)
    F.timing = True
    for f in range(f0, f1):
        t = time.time()
        F.step(0.5)
        F.step(0.5)
        vm = float(np.abs(F.v.numpy()[: F.n : 97]).max())
        print(
            f,
            "n",
            round(F.n / 1e6, 2),
            "it",
            F.it,
            f"{F.res:.1e}",
            "vmax",
            round(vm, 1),
            {k: round(v, 3) for k, v in F.T.items()},
            round(time.time() - t, 2),
            "s",
            flush=True,
        )
