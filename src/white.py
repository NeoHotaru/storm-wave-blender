"""Whitewater that flies beside the simulated water: clumps of drops (kind 0) and mist (kind 1). Born where the hull slams (sheets along the flare), where water hits the deck and walls, where a crest is torn off, and out of single particles. Clumps that fall back leave foam on the water."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
from flip import *

ia = wp.array(dtype=wp.int32)


@wp.func
def wind(
    x: wp.vec3, S: wp.vec3, Rt: wp.mat33, G: wp.vec3, tm: float, wf: float, up: float, lat: float
):  # blows along the course against the ship, up in front of the bridge and over the bow
    q = to_ship(x, S, Rt, G)
    w = wp.vec3(-13.0 * wf, 1.0 * wf, 0.3)
    c = wp.curlnoise(wp.rand_init(5), (x + wp.vec3(11.0 * tm, 0.0, 0.0)) / 4.5, wp.uint32(2))
    w = (
        w
        + 2.6 * (0.3 + 0.7 * wf) * c
        + wp.vec3(0.0, lat, 0.0)
        + wp.vec3(0.0, 0.0, up * wp.clamp((9.0 - q[2]) / 6.0, 0.0, 1.0) * wp.clamp((q[0] - 6.0) / 6.0, 0.0, 1.0))
    )
    if q[2] < 10.5 and q[2] > 0.0 and q[0] < 9.0 and wp.abs(q[1]) < 8.0:
        f = wp.clamp((q[0] - 0.7) / 8.0, 0.0, 1.0)
        w = wp.vec3(w[0] * f, w[1] + (1.0 - f) * q[1] * 0.5, w[2] + (1.0 - f) * 6.5)
    if q[0] > 17.0 and q[0] < 31.0 and wp.abs(q[1]) < 6.0 and q[2] < 5.0:
        w = w + wp.vec3(3.0, 0.4 * q[1], 5.0)
    return w


@wp.func
def s_nrm(q: wp.vec3, sd: f3, so: wp.vec3, sh: float):
    e = 0.12
    return wp.normalize(
        wp.vec3(
            s_sdf(q + wp.vec3(e, 0.0, 0.0), sd, so, sh) - s_sdf(q - wp.vec3(e, 0.0, 0.0), sd, so, sh),
            s_sdf(q + wp.vec3(0.0, e, 0.0), sd, so, sh) - s_sdf(q - wp.vec3(0.0, e, 0.0), sd, so, sh),
            s_sdf(q + wp.vec3(0.0, 0.0, e), sd, so, sh) - s_sdf(q - wp.vec3(0.0, 0.0, e), sd, so, sh),
        )
    )


@wp.kernel
def k_jet(
    x: v3a,
    v: v3a,
    a: fa,
    den: f3,
    o: wp.vec3,
    idx: float,
    nx: int,
    ny: int,
    nz: int,
    seed: int,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    dt: float,
    tm: float,
    Vs: wp.vec3,
    Om: wp.vec3,
    eta: wp.array2d(dtype=wp.vec3),
    kx: fa,
    ky: fa,
    kk: fa,
    om: fa,
    ph: fa,
    A: fa,
    B: fa,
    nw: int,
    cnt: ia,
    sp: v3a,
    sv: v3a,
    sr: fa,
    sa: fa,
    sk: ia,
    si: ia,
    cap: int,
    idb: int,
    n0: int,
    qj: float,
    cj: float,
    ql: float,
    vmax: float,
):
    p = wp.tid()
    g = (x[p] - o) * idx
    if g[0] < 8.0 or g[1] < 8.0 or g[2] < 4.0 or g[0] >= float(nx - 8) or g[1] >= float(ny - 8) or g[2] >= float(nz - 4):
        return
    qs = to_ship(x[p], S, Rt, G)
    if qs[0] < -1.0 or qs[0] > 25.4 or qs[2] > 9.0 or wp.abs(qs[1]) > 8.5:
        return
    ds = s_sdf(qs, sd, so, sh)
    if ds > 0.6 or ds < -0.3:
        return
    ns = s_nrm(qs, sd, so, sh)
    nn = wp.transpose(Rt) * ns
    vh = Vs + wp.cross(Om, x[p] - S)
    st = wp.rand_init(seed, p)
    z = wp.vec3(0.0, 0.0, 1.0)
    if ns[2] > 0.3 or (qs[2] > 0.15 and ns[0] > 0.5 and qs[0] < 12.0):  # water lands on the deck or runs against a wall
        rel = v[p] - vh
        rn = -wp.dot(rel, nn)
        if rn < 2.5:
            return
        a[p] = wp.min(1.0, a[p] + dt * 12.0)
        q = ql * (rn - 2.5) * dt
        n = int(q) + int(wp.randf(st) < q - wp.floor(q))
        if n == 0:
            return
        b = wp.atomic_add(cnt, 0, n)
        for i in range(n):
            c = b + i
            if c >= cap:
                return
            j = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
            u = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
            sp[c] = x[p] + j * 0.1
            sv[c] = vh + (rel + rn * nn) * 0.6 + nn * (rn * (0.15 + 0.75 * wp.randf(st) * wp.randf(st))) + u * (0.16 * rn)
            sr[c] = wp.clamp(0.011 * wp.exp(0.5 * wp.randn(st)), 0.004, 0.03)
            sk[c] = 0
            sa[c] = 0.0
            si[c] = idb + c - n0
            if wp.randf(st) < 0.12:
                sk[c] = 1
                sr[c] = 0.18 + 0.22 * wp.randf(st)
        return
    if qs[0] > 13.0 and qs[2] > -1.2 and wp.length(v[p] - vh) > 3.5:
        a[p] = wp.min(1.0, a[p] + dt * 16.0)  # torn white at the rim of the bow
    if qs[0] < 4.0 or qs[2] > 2.4 or qj <= 0.0:
        return
    h = (x[p] + nn * 0.5 + z * 0.55 - o) * idx - wp.vec3(0.5, 0.5, 0.5)
    if tri(den, h) > 0.35:
        return  # under water: no spray
    ww = w_vel(x[p][0], x[p][1], x[p][2], eta[int(g[0]), int(g[1])], kx, ky, kk, om, ph, A, B, nw)
    ue = wp.dot(vh - ww, nn)
    if ue < 1.0:
        return
    t = wp.normalize(z - wp.dot(z, nn) * nn + wp.vec3(1e-4, 0.0, 0.0))
    s9 = wp.rand_init(41)
    n1 = wp.noise(s9, wp.vec4(qs[0] / 0.6, qs[1] / 0.6, qs[2] / 1.6, tm * 5.0))
    n2 = wp.noise(s9, wp.vec4(qs[0] / 1.5 + 9.0, qs[1] / 1.5, qs[2] / 3.0, tm * 3.0))
    q = qj * (ue - 1.0) * dt * wp.clamp(0.55 + 1.6 * n2 + 0.8 * n1, 0.03, 2.0)
    n = int(q) + int(wp.randf(st) < q - wp.floor(q))
    vj = wp.min(cj * ue * (1.0 + 0.7 * n1 + 0.5 * n2), vmax)
    a[p] = wp.min(1.0, a[p] + dt * 10.0)
    v[p] = wp.lerp(v[p], vh + t * (0.6 * vj), 0.15)
    if n == 0:
        return
    b = wp.atomic_add(cnt, 0, n)
    for i in range(n):
        c = b + i
        if c >= cap:
            return
        r = wp.randf(st)
        j = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
        u = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
        f = 0.35 + 0.75 * wp.sqrt(r)
        sp[c] = x[p] + j * 0.1 + t * (wp.randf(st) * vj * dt)
        sv[c] = vh + t * (vj * f) + nn * (vj * 0.16 * wp.randf(st)) + u * (0.045 * vj + 0.15)
        sr[c] = wp.clamp(0.012 * wp.exp(0.5 * wp.randn(st)), 0.004, 0.03)
        sk[c] = 0
        sa[c] = 0.0
        si[c] = idb + c - n0
        if wp.randf(st) < 0.10:
            sk[c] = 1
            sr[c] = 0.18 + 0.22 * wp.randf(st)
            sv[c] = sv[c] * 0.8


@wp.kernel
def k_script(
    rs: float,
    carry: float,
    tight: float,
    fin: float,
    lean: float,
    side: float,
    x0: float,
    x1: float,
    z0: float,
    dz: float,
    v0: float,
    th0: float,
    th1: float,
    ms: float,
    seed: int,
    tm: float,
    dt: float,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    Vs: wp.vec3,
    Om: wp.vec3,
    base: int,
    sp: v3a,
    sv: v3a,
    sr: fa,
    sa: fa,
    sk: ia,
    si: ia,
    cap: int,
    idb: int,
):  # splash seen in the original: thrown from the hull's side at a given place, height and speed
    p = wp.tid()
    c = base + p
    if c >= cap:
        return
    st = wp.rand_init(seed, p)
    s9 = wp.rand_init(57)
    xs = x0 + (x1 - x0) * wp.randf(st)
    n1 = wp.noise(s9, wp.vec3(xs / 0.55, tm * 5.0, side))
    n2 = wp.noise(s9, wp.vec3(xs / 1.6 + 7.0, tm * 2.5, side))
    q = wp.vec3(xs, side * 9.0, z0 + dz * wp.randn(st))
    near = float(9.0)
    for _ in range(40):
        d = s_sdf(q, sd, so, sh)
        near = d
        if d < 0.07:
            break
        q = q - wp.vec3(0.0, side * wp.max(d * 0.8, 0.02), 0.0)
        if q[1] * side < 0.0:
            break
    ns = s_nrm(q, sd, so, sh)
    out = wp.normalize(wp.vec3(ns[0], ns[1] + 1e-4 * side, 0.0))
    th = th0 + (th1 - th0) * wp.sqrt(wp.randf(st))
    dr = out * wp.cos(th) + wp.vec3(0.0, 0.0, wp.sin(th))
    R = wp.transpose(Rt)
    x = S + R * (q - G)
    rq = wp.randf(st)
    vj = v0 * ((1.0 - tight) * (0.42 + 0.6 * wp.sqrt(rq)) + tight * (0.84 + 0.18 * rq)) * wp.max(1.0 + fin * (0.55 * n1 + 0.45 * n2), 0.15)
    dr = wp.normalize(
        dr
        + wp.vec3(
            lean * wp.noise(s9, wp.vec3(xs / 0.8 + 3.0, tm * 2.0, side + 9.0)) * 1.8,
            lean * wp.noise(s9, wp.vec3(xs / 0.7 + 13.0, tm * 2.0, side + 4.0)),
            0.0,
        )
    )
    u = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
    v = (Vs + wp.cross(Om, x - S)) * carry + R * dr * vj + u * (0.05 * vj + 0.1)
    sp[c] = x + v * (dt * wp.randf(st))
    sv[c] = v
    sa[c] = 0.0
    si[c] = idb + p
    sk[c] = 0
    sr[c] = wp.clamp(0.012 * rs * wp.exp(0.5 * wp.randn(st)), 0.0025, 0.03)
    if wp.randf(st) < ms:
        sk[c] = 1
        sr[c] = 0.16 + 0.2 * wp.randf(st)
        sv[c] = v * 0.85
    if wp.randf(st) > 0.6 + fin * (1.6 * n2 + 0.9 * n1) or near > 0.12:
        sp[c] = wp.vec3(0.0, 0.0, 1.0e6)  # fingers and gaps; no hull at this height: nothing


@wp.kernel
def k_box(
    tight: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    va: wp.vec3,
    sp_: float,
    ms: float,
    fin: float,
    seed: int,
    tm: float,
    dt: float,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    Vs: wp.vec3,
    Om: wp.vec3,
    base: int,
    sp: v3a,
    sv: v3a,
    sr: fa,
    sa: fa,
    sk: ia,
    si: ia,
    cap: int,
    idb: int,
):  # splash thrown up where water runs against a wall on the deck
    p = wp.tid()
    c = base + p
    if c >= cap:
        return
    st = wp.rand_init(seed, p)
    s9 = wp.rand_init(71)
    q = wp.vec3(x0 + (x1 - x0) * (0.5 + 0.27 * wp.randn(st)), 0.5 * (y0 + y1) + (y1 - y0) * 0.30 * wp.randn(st), z0 + (z1 - z0) * wp.randf(st))
    n1 = wp.noise(s9, wp.vec3(q[1] / 0.6, tm * 4.0, 1.0))
    n2 = wp.noise(s9, wp.vec3(q[1] / 1.7, tm * 2.0, 5.0))
    R = wp.transpose(Rt)
    x = S + R * (q - G)
    rq = wp.randf(st)
    k = ((1.0 - tight) * (0.35 + 0.7 * wp.sqrt(rq)) + tight * (0.84 + 0.18 * rq)) * wp.max(1.0 + fin * (0.5 * n1 + 0.5 * n2), 0.2)
    u = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
    v = Vs + wp.cross(Om, x - S) + R * (va * k + sp_ * (wp.vec3(n2 * 1.6, n1 * 2.0, 0.0) + 0.45 * u))
    sp[c] = x + v * (dt * wp.randf(st))
    sv[c] = v
    sa[c] = 0.0
    si[c] = idb + p
    sk[c] = 0
    sr[c] = wp.clamp(0.012 * wp.exp(0.5 * wp.randn(st)), 0.004, 0.03)
    if wp.randf(st) < ms:
        sk[c] = 1
        sr[c] = 0.16 + 0.2 * wp.randf(st)
        sv[c] = v * 0.85
    if wp.randf(st) > 0.7 + fin * (1.2 * n2 + 0.8 * n1):
        sp[c] = wp.vec3(0.0, 0.0, 1.0e6)


@wp.kernel
def k_emit(
    x: v3a,
    v: v3a,
    a: fa,
    den: f3,
    o: wp.vec3,
    idx: float,
    nx: int,
    ny: int,
    nz: int,
    seed: int,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    dt: float,
    tm: float,
    xc: fa,
    zc: fa,
    am: fa,
    lx: float,
    lz: float,
    qc: float,
    cnt: ia,
    sp: v3a,
    sv: v3a,
    sr: fa,
    sa: fa,
    sk: ia,
    si: ia,
    cap: int,
    idb: int,
    n0: int,
    kd: int,
    qd: float,
    qm: float,
    wf: float,
):
    p = wp.tid()
    g = (x[p] - o) * idx
    if g[0] < 8.0 or g[1] < 8.0 or g[2] < 4.0 or g[0] >= float(nx - 8) or g[1] >= float(ny - 8) or g[2] >= float(nz - 2):
        return
    d = tri(den, g - wp.vec3(0.5, 0.5, 0.5))
    if d > 0.66:
        return
    ds = s_sdf(to_ship(x[p], S, Rt, G), sd, so, sh)
    if ds < 0.35:
        return
    st = wp.rand_init(seed, p)
    n = 0
    m = 0
    w = wind(x[p], S, Rt, G, tm, wf, 0.0, 0.0)
    sp_ = wp.length(v[p] - 0.4 * w)
    single = 0
    lip = 0.0
    jy = wp.clamp(int(g[1]), 0, am.shape[0] - 1)
    if am[jy] > 0.0:
        tt = wp.clamp((x[p][2] - zc[jy] + lz) / lz, 0.0, 1.0)
        dd = (x[p][0] - xc[jy] + 0.45 * lx) / lx
        lip = (
            am[jy]
            * tt
            * wp.exp(-dd * dd)
            * wp.clamp(0.35 + 1.8 * wp.noise(wp.rand_init(43), wp.vec4(x[p][0] / 0.9, x[p][1] / 0.9, x[p][2] / 0.9, tm * 2.0)), 0.0, 1.6)
        )
    if d < 0.15:
        h = wp.clamp(a[p] * 2.0 + (wp.length(v[p]) - 9.0) / 8.0, 0.0, 1.0)
        n = int(float(kd) * h * h)
        m = int(wp.randf(st) < 0.12 * h * h)
        single = 1
    else:
        e = a[p] * wp.clamp((sp_ - 6.0) / 9.0, 0.0, 1.5) * dt
        q = qd * e + qc * lip * dt
        n = int(q) + int(wp.randf(st) < q - wp.floor(q))
        q = qm * e + 0.08 * qc * lip * dt
        m = int(q) + int(wp.randf(st) < q - wp.floor(q))
    if n + m == 0:
        return
    b = wp.atomic_add(cnt, 0, n + m)
    for i in range(n + m):
        c = b + i
        if c >= cap:
            return
        j = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
        u = wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st))
        sp[c] = x[p] + j * 0.30
        vs = wp.min(wp.length(v[p]), 14.0)
        b0 = v[p]
        si[c] = idb + c - n0
        if lip > 0.05:
            b0 = b0 + wp.vec3(-2.6 * wp.randf(st), 0.0, 0.9 * wp.randf(st))
        if i < n:
            sv[c] = b0 + u * (0.3 + 0.07 * vs)
            sr[c] = wp.clamp(0.0095 * wp.exp(0.55 * wp.randn(st)), 0.0035, 0.03)
            sk[c] = 2
        else:
            sv[c] = wp.lerp(b0, w, 0.25) + u * (0.5 + 0.06 * vs)
            sr[c] = 0.2 + 0.25 * wp.randf(st)
            sk[c] = 1
        sa[c] = 0.0
    if single == 1:
        x[p] = wp.vec3(0.0, 0.0, 1.0e6)


@wp.kernel
def k_fly(
    sp: v3a,
    sv: v3a,
    sr: fa,
    sa: fa,
    sk: ia,
    keep: ia,
    dep: f3,
    den: f3,
    o: wp.vec3,
    idx: float,
    nx: int,
    ny: int,
    nz: int,
    dt: float,
    tm: float,
    seed: int,
    S: wp.vec3,
    Rt: wp.mat33,
    G: wp.vec3,
    Vs: wp.vec3,
    Om: wp.vec3,
    sd: f3,
    so: wp.vec3,
    sh: float,
    wf: float,
    life: float,
    up: float,
    gr: float,
    lat: float,
):
    p = wp.tid()
    x = sp[p]
    v = sv[p]
    w = wind(x, S, Rt, G, tm, wf, up, lat)
    vt = 0.55
    ok = 1
    if sk[p] != 1:
        vt = (
            8.5 * wp.sqrt(wp.clamp(sr[p] / 0.02, 0.05, 1.6)) * (1.0 + 1.2 * wp.exp(-sa[p] / 0.35))
        )  # a fresh dense clump is slowed less than single drops
    u = v - w
    u = u / (1.0 + dt * GR * wp.length(u) / (vt * vt))
    v = w + u - wp.vec3(0.0, 0.0, GR * dt)
    if sk[p] == 1:
        v = v + wp.vec3(0.0, 0.0, GR * dt * 0.97)
    y = x + dt * v
    q = to_ship(y, S, Rt, G)
    ds = s_sdf(q, sd, so, sh)
    g = (y - o) * idx
    sa[p] = sa[p] + dt
    if ds < 0.03:
        nn = wp.transpose(Rt) * s_nrm(q, sd, so, sh)
        y = y + (0.05 - ds) * nn
        vh = Vs + wp.cross(Om, y - S)
        rel = v - vh
        rn = wp.dot(rel, nn)
        if rn < 0.0:
            if sk[p] != 1:
                st = wp.rand_init(seed, p)
                v = (
                    vh
                    + (rel - rn * nn) * wp.where(nn[2] > 0.6, 0.38, 0.7)
                    - nn * (rn * (0.05 + 0.3 * wp.randf(st)))
                    + wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st)) * (-0.08 * rn)
                )
                sa[p] = sa[p] + 0.3
            else:
                v = v - rn * nn
        if ds < -0.8:
            ok = 0
    if g[0] < 1.0 or g[1] < 1.0 or g[2] < 2.0 or g[0] > float(nx - 2) or g[1] > float(ny - 2) or g[2] > float(nz) + 14.0:
        ok = 0
    elif g[2] < float(nz - 2) and tri(den, g - wp.vec3(0.5, 0.5, 0.5)) > 0.6:
        ok = 0
        if sk[p] != 1:
            wp.atomic_add(dep, int(g[0]), int(g[1]), int(g[2]), 1.0)
    if sk[p] != 1 and sa[p] > 7.0:
        ok = 0
    if sk[p] == 1:
        sr[p] = sr[p] + dt * gr
        ok = wp.where(sa[p] > life, 0, ok)
    if not wp.isfinite(v[0] + v[1] + v[2] + y[0]):
        ok = 0
    sp[p] = y
    sv[p] = v
    keep[p] = ok


@wp.kernel
def k_spack(sp: v3a, sv: v3a, sr: fa, sa: fa, sk: ia, si: ia, keep: ia, pre: ia, p2: v3a, v2: v3a, r2: fa, a2: fa, k2: ia, i2: ia):
    p = wp.tid()
    if keep[p] == 1:
        q = pre[p]
        p2[q] = sp[p]
        v2[q] = sv[p]
        r2[q] = sr[p]
        a2[q] = sa[p]
        k2[q] = sk[p]
        i2[q] = si[p]


@wp.kernel
def k_land(x: v3a, a: fa, dep: f3, o: wp.vec3, idx: float, nx: int, ny: int, nz: int, k: float):  # foam where clumps fell back into the water
    p = wp.tid()
    g = (x[p] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    h = int(wp.floor(g[2]))
    if i < 1 or j < 1 or h < 1 or i >= nx - 1 or j >= ny - 1 or h >= nz - 1:
        return
    s = dep[i, j, h] + 0.5 * (dep[i - 1, j, h] + dep[i + 1, j, h] + dep[i, j - 1, h] + dep[i, j + 1, h] + dep[i, j, h + 1] + dep[i, j, h - 1])
    if s > 0.0:
        a[p] = wp.min(1.0, a[p] + k * s)


class Spray:
    def __init__(s, F, cap=2600000):
        z = lambda t: wp.zeros(cap, dtype=t, device=DEV)
        T = (wp.vec3, wp.vec3, wp.float32, wp.float32, wp.int32, wp.int32)
        s.F, s.cap, s.n = F, cap, 0
        s.A, s.B = [z(t) for t in T], [z(t) for t in T]
        s.keep, s.pre = z(wp.int32), z(wp.int32)
        s.den = wp.zeros(F.d, dtype=wp.float32, device=DEV)
        s.dep = wp.zeros(F.d, dtype=wp.float32, device=DEV)
        s.k = 0
        s.idn = 0
        s.zero = wp.zeros(F.ny, dtype=wp.float32, device=DEV)
        import json, os

        G = F.L.G.get("spray", {})
        s.scr = json.load(open(os.environ.get("SPLASH") or (PROJ + "ref/splash.json")))
        s.kd, s.qd, s.qm, s.qj, s.cj, s.ql, s.vmax, s.qc, s.kl = [
            G.get(n, v)
            for n, v in (("kd", 14), ("qd", 60.0), ("qm", 12.0), ("qj", 10.0), ("cj", 2.2), ("ql", 9.0), ("vmax", 19.0), ("qc", 9.0), ("kl", 0.10))
        ]

    def density(s, kernel):
        F = s.F
        s.den.zero_()
        wp.launch(kernel, F.n, [F.x, F.o, 1 / F.dx, *F.d, s.den], device=DEV)

    def step(s, df=1.0):  # after the water has moved to F.f; density must be up to date
        F = s.F
        dt = df / FPS
        tm = F.f / FPS
        F.frame(F.f)
        s.k += 1
        sh = [F.S, F.Rt, F.G, F.sd, F.so, F.sh]
        s.dep.zero_()
        L = wp.launch
        wf = float(
            np.interp(F.f, [500, 512, 524, 532, 562, 572, 590, 820, 845, 925, 945], [1.0, 0.3, 0.45, 0.65, 0.65, 0.6, 1.0, 1.0, 0.38, 0.42, 1.1])
        )  # the great wave pushes the air in front of it towards the ship
        late = float(np.interp(F.f, [600, 660], [0, 1]))  # after the great wave the mist is thinner and gone sooner
        for h in range(2):
            if s.n:
                L(
                    k_fly,
                    s.n,
                    [
                        *s.A[:5],
                        s.keep,
                        s.dep,
                        s.den,
                        F.o,
                        1 / F.dx,
                        *F.d,
                        dt / 2,
                        tm,
                        s.k * 17 + h,
                        F.S,
                        F.Rt,
                        F.G,
                        F.Vs,
                        F.Om,
                        F.sd,
                        F.so,
                        F.sh,
                        wf,
                        3.6 - 1.5 * late,
                        late * float(np.interp(F.f, [930, 1000], [3.6, 0.5])),
                        0.32 + 0.30 * late,
                        late * float(np.interp(F.f, [900, 922, 1236, 1246], [2.4, -1.8, -1.8, 3.5])),
                    ],
                    device=DEV,
                )
                s.pack()
        if s.n:
            L(k_land, F.n, [F.x, F.a, s.dep, F.o, 1 / F.dx, *F.d, s.kl], device=DEV)
        n0 = s.n
        c = wp.array([n0], dtype=wp.int32, device=DEV)
        lip = getattr(F, "lip", None)
        P = F.push or {}
        xc, zc, am = lip if lip else (s.zero, s.zero, s.zero)
        L(
            k_jet,
            F.n,
            [
                F.x,
                F.v,
                F.a,
                s.den,
                F.o,
                1 / F.dx,
                *F.d,
                s.k * 31 + 7,
                *sh,
                dt,
                tm,
                F.Vs,
                F.Om,
                F.eta,
                *F.wv,
                c,
                *s.A,
                s.cap,
                s.idn,
                n0,
                s.qj,
                s.cj,
                s.ql,
                s.vmax,
            ],
            device=DEV,
        )
        L(
            k_emit,
            F.n,
            [
                F.x,
                F.v,
                F.a,
                s.den,
                F.o,
                1 / F.dx,
                *F.d,
                s.k * 37 + 5,
                *sh,
                dt,
                tm,
                xc,
                zc,
                am,
                P.get("lx", 4.0),
                P.get("lz", 2.0) * 0.8,
                s.qc,
                c,
                *s.A,
                s.cap,
                s.idn,
                n0,
                s.kd,
                s.qd * (1 - 0.4 * late) * float(np.interp(F.f, [440, 495, 515], [0.3, 0.3, 1.0])),
                s.qm * (1 - 0.65 * late),
                wf,
            ],
            device=DEV,
        )
        s.n = min(int(c.numpy()[0]), s.cap)
        for q, e in enumerate(s.scr):
            a = e["f"]
            g = float(np.interp(F.f, a, [0, 1, 1, 0])) if a[0] < F.f < a[3] else 0.0
            N = min(int(e["n"] * g * df), s.cap - s.n)
            u = (F.f - a[0]) / (a[3] - a[0])
            lp = lambda k: float(e[k][0] + (e[k][1] - e[k][0]) * u) if k in e else 0.0
            if N > 0 and "box" in e:
                L(
                    k_box,
                    N,
                    [
                        float(e.get("tight", 0.0)),
                        *[float(v) for v in e["box"]],
                        wp.vec3(*[float(v) for v in e["dir"]]),
                        float(e.get("spread", 1.5)),
                        float(e.get("m", 0.1)),
                        float(e.get("fin", 1.0)),
                        s.k * 41 + q * 1013,
                        tm,
                        dt,
                        F.S,
                        F.Rt,
                        F.G,
                        F.Vs,
                        F.Om,
                        s.n,
                        *s.A,
                        s.cap,
                        s.idn + s.n - n0,
                    ],
                    device=DEV,
                )
                s.n += N
                continue
            if N > 0:
                L(
                    k_script,
                    N,
                    [
                        float(e.get("rs", 1.0)),
                        float(e.get("carry", 0.8)),
                        float(e.get("tight", 0.0)),
                        float(e.get("fin", 1.0)),
                        float(e.get("lean", 0.0)),
                        float(e["side"]),
                        float(e["x"][0]),
                        float(e["x"][1]),
                        lp("z"),
                        float(e.get("dz", 0.35)),
                        lp("v"),
                        math.radians(e["th"][0]),
                        math.radians(e["th"][1]),
                        float(e.get("m", 0.1)),
                        s.k * 41 + q * 1013,
                        tm,
                        dt,
                        *sh,
                        F.Vs,
                        F.Om,
                        s.n,
                        *s.A,
                        s.cap,
                        s.idn + s.n - n0,
                    ],
                    device=DEV,
                )
                s.n += N
        s.idn = (s.idn + s.n - n0) % 1500000000

    def pack(s):
        wp.utils.array_scan(s.keep[: s.n], s.pre[: s.n], inclusive=False)
        m = last(s.pre, s.keep, s.n)
        wp.launch(k_spack, s.n, [*s.A, s.keep, s.pre, *s.B], device=DEV)
        s.A, s.B = s.B, s.A
        s.n = m
