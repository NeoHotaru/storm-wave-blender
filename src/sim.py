"""Runs the water and saves every frame: density of the water, values carried by it near the surface, air inside, drops and mist. python sim.py f0 f1 outdir [dx] [first frame saved]   -> outdir/w_####.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, time, json, numpy as np

sys.path.insert(0, (PROJ + "src"))
from flip import *

v4 = wp.array3d(dtype=wp.vec4)


@wp.kernel
def k_dens(x: v3a, o: wp.vec3, idx: float, nx: int, ny: int, nz: int, den: f3):
    g = (x[wp.tid()] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    if i < 1 or j < 1 or k < 1 or i >= nx - 1 or j >= ny - 1 or k >= nz - 1:
        return
    f = g - wp.vec3(float(i) + 0.5, float(j) + 0.5, float(k) + 0.5)
    for a in range(-1, 2):
        wa = wp.where(a == 0, 0.75 - f[0] * f[0], 0.5 * (0.5 + float(a) * f[0]) * (0.5 + float(a) * f[0]))
        for b in range(-1, 2):
            wb = wp.where(b == 0, 0.75 - f[1] * f[1], 0.5 * (0.5 + float(b) * f[1]) * (0.5 + float(b) * f[1]))
            for c in range(-1, 2):
                wc = wp.where(c == 0, 0.75 - f[2] * f[2], 0.5 * (0.5 + float(c) * f[2]) * (0.5 + float(c) * f[2]))
                wp.atomic_add(den, i + a, j + b, k + c, 0.125 * wa * wb * wc)


@wp.kernel
def k_acc(x: v3a, v: v3a, a: fa, e: e8a, o: wp.vec3, idx: float, nx: int, ny: int, nz: int, which: int, m: v4):
    p = wp.tid()
    g = (x[p] - o) * idx
    i = int(wp.floor(g[0]))
    j = int(wp.floor(g[1]))
    k = int(wp.floor(g[2]))
    if i < 0 or j < 0 or k < 0 or i >= nx or j >= ny or k >= nz:
        return
    q = e[p]
    r = wp.vec4(float(q[0]), float(q[1]), a[p], 1.0)
    if which == 1:
        r = wp.vec4(float(q[2]), float(q[3]), float(q[4]), 1.0)
    if which == 2:
        r = wp.vec4(float(q[5]), float(q[6]), float(q[7]), 1.0)
    if which == 3:
        r = wp.vec4(v[p][0], v[p][1], v[p][2], 1.0)
    wp.atomic_add(m, i, j, k, r)


from white import Spray


def save(F, P, fn):
    den = P.den.numpy()
    sm = np.zeros_like(den)
    T = F.t[0]
    band = None
    from scipy.ndimage import maximum_filter, minimum_filter

    d8 = np.clip(den * 200, 0, 255).astype(np.uint8)
    a = maximum_filter(d8, 3)
    b = minimum_filter(d8, 3)
    band = np.flatnonzero((a > 24) & (b < 180))
    R = []
    for w in range(4):
        F.mv.zero_()
        wp.launch(k_acc, F.n, [F.x, F.v, F.a, F.e, F.o, 1 / F.dx, *F.d, w, F.mv], device=DEV)
        A, B = F.mv, F.mv2
        for ax in range(3):
            wp.launch(k_box4, F.d, [A, B, ax], device=DEV)
            A, B = B, A
        q = A.numpy()
        if w == 0:
            c = q[..., 3]
            air = np.clip(q[..., 2] / np.maximum(c, 1e-3) * 255, 0, 255).astype(np.uint8)[::2, ::2, ::2]
        q = q.reshape(-1, 4)[band]
        R.append((q[:, :3] / np.maximum(q[:, 3:], 1e-3)).astype(np.float16))
    n = P.n
    x, v, r, a, k, si = [t[: max(n, 1)].numpy() for t in P.A]
    o = np.array(F.on)
    L = np.array(F.d) * F.dx
    L[2] += 12 * F.dx
    u = np.clip((x - o) / L * 65535, 0, 65535).astype(np.uint16)
    vv = np.clip(v / 0.2, -127, 127).astype(np.int8)
    g = k != 1
    d = (
        {}
        if n == 0
        else dict(
            dp=u[g],
            dv=vv[g],
            dr=np.clip(r[g] / 0.0002, 0, 255).astype(np.uint8),
            da=np.clip(a[g] / 0.03, 0, 255).astype(np.uint8),
            di=si[g],
            dk=k[g].astype(np.uint8),
            mi=si[~g],
            mp=u[~g],
            mv=vv[~g],
            mr=r[~g].astype(np.float16),
            ma=a[~g].astype(np.float16),
        )
    )
    np.savez(fn, den=d8, band=band.astype(np.int32), lab=R[0], pa=R[1], pb=R[2], vel=R[3], air=air, o=o, dx=F.dx, L=L, f=F.f, period=F.period, **d)
    return len(band)


if __name__ == "__main__":
    ONLY = set(map(int, os.environ["ONLY"].split(","))) if os.environ.get("ONLY") else None
    f0, f1, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    dx = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
    fs = int(sys.argv[5]) if len(sys.argv) > 5 else f0
    os.makedirs(out, exist_ok=True)
    F = Flip(dx, (-6, 70.8, -28.8, 28.8, -13.0, 20.6), sdf=(HEAVY + "ship/sdf.npz"), cap=int(21.5e6 * (0.3 / dx) ** 3))
    F.start(f0)
    P = Spray(F)
    print("grid", F.d, "particles M", round(F.n / 1e6, 1), flush=True)
    t0 = time.time()
    for f in range(f0, f1 + 1):
        t = time.time()
        P.density(k_dens)
        if f >= fs and (ONLY is None or f in ONLY):
            nb = save(F, P, f"{out}/w_{f:04d}.npz")
        t1 = time.time()
        F.step(0.5)
        F.step(0.5)
        F.aerate(1.0, v0=0.9, v1=5.0, rate=8.0, tau=5.0)
        P.density(k_dens)
        P.step()
        if f % 10 == 0:
            print(
                f,
                "M",
                round(F.n / 1e6, 1),
                "vol",
                round(F.vol[0] / F.vol[1], 3),
                "drops k",
                P.n // 1000,
                "save",
                round(t1 - t, 2),
                "step",
                round(time.time() - t1, 2),
                "it",
                F.it,
                f"{F.res:.0e}",
                "bad",
                F.mg.bad,
                "total",
                round(time.time() - t0),
                flush=True,
            )
