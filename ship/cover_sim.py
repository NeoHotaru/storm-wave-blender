"""Canvas cover of the gun: small XPBD cloth solver (numba) over the form in cover_shape.py. Results are cached in ref/cover_*.npz and read by parts_gun.py.
Order:  python cover_sim.py grid | python cover_sim.py bags | blender -b --factory-startup -P cover_quads.py | python cover_sim.py low A | hood A | low B | hood B
low = lower cover (between the neck rope and the platform), hood = upper cover (over the breech, lashed at the neck, free skirt below). A = before the wave, B = barrel up, stuffing washed out, wet canvas.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, time, numpy as np, numba as nb

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import cover_shape as S

R = PROJ + "ship/ref/"
H = 0.02
O = np.array([4.70, -1.46, 2.24])
N = (152, 147, 128)
AX = [O[i] + H * np.arange(N[i]) for i in range(3)]
from ropes import ROPE0, ROPE1
from ropes import ROPE2, ROPE2B

TR = np.array([6.58, 0.0, 3.972])
AXIS_L, RING_R = 0.45, 0.068
S_A, S_B = -0.9, 40.0
GAX, SKIRT_R = (6.285, -0.083), 0.615


def axis(deg):
    a = np.radians(deg)
    return np.array([np.cos(a), 0, np.sin(a)])


# --- grids ---------------------------------------------------------------------------------------------------------------------------------------
def normalise(D):
    g = np.gradient(D, H)
    return (D / np.maximum(np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2), 0.35)).astype(np.float32)


def slab():
    X, Y, Z = np.meshgrid(*AX, indexing="ij")
    q = [np.abs(X - 5.61) - 0.69, np.abs(Y) - 0.72, np.abs(Z - 2.45) - 0.22]
    return (np.sqrt(sum(np.maximum(a, 0) ** 2 for a in q)) + np.minimum(np.maximum(np.maximum(q[0], q[1]), q[2]), 0)).astype(np.float32)


def grids():
    from scipy.ndimage import gaussian_filter as gf

    p = S.parts()
    t = time.time()
    f = lambda L: normalise(S.field(*AX, S.pack(L)))
    sl = slab()
    o = {}
    o["bodyA_low"] = np.minimum(f(p["core"] + p["big"] + p["low"]), sl)
    o["bodyA"] = np.minimum(f(p["core"] + p["dome"] + p["neck"] + p["big"] + p["low"]), sl)
    gun = p["core"] + [q for q in p["dome"][:1] + p["dome"][2:]] + [S.pillow(TR + axis(S_B) * 0.26, (0.17, 0.115, 0.115), 0, S_B, 0, 2.2, 0.12)]
    X, Y, Z = np.meshgrid(*AX, indexing="ij")
    r = np.hypot(X - GAX[0], Y - GAX[1])
    d1, d2 = r - (SKIRT_R - 0.015), Z - 3.43
    rr = 0.06
    cyl = (
        np.minimum(np.maximum(d1 + rr, d2 + rr), 0) + np.hypot(np.maximum(d1 + rr, 0), np.maximum(d2 + rr, 0)) - rr
    )  # after the wave the stuffing is gone, the cover hangs straight round the turntable
    o["bodyB_low"] = np.minimum(np.minimum(f(p["core"]), cyl.astype(np.float32)), sl)
    o["bodyB"] = np.minimum(np.minimum(f(gun + p["neck"]), cyl.astype(np.float32)), sl)
    for k, src, off in (
        ("bag_low", f(p["core"] + p["big"] + p["low"]), 0.022),
        ("bag_hood", f(p["core"] + p["dome"] + p["neck"] + p["big"] + p["low"]), 0.030),
    ):
        q = np.clip(src, -0.3, 0.5)
        o[k] = np.minimum(gf(q, 1.3 if k == "bag_low" else 1.4) - off, q - 0.016)
    np.savez(R + "cover_grid.npz", **o)
    print("grids", round(time.time() - t, 1), "s", {k: round(float((v < 0).mean()), 3) for k, v in o.items()})


# --- start shapes --------------------------------------------------------------------------------------------------------------------------------
def clip(V, F, g):  # keep g > 0; corners next to the cut are moved onto it, so no slivers appear
    V = np.array(V, float)
    g = np.array(g, float)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    E = E[(g[E[:, 0]] > 0) != (g[E[:, 1]] > 0)]
    done = set()
    for a, b in E:
        t = g[a] / (g[a] - g[b]) if g[a] != g[b] else 0.5
        c, u = (a, t) if t < 0.5 else (b, 1 - t)
        if u < 0.28 and a not in done and b not in done and g[a] * g[b] < 0:
            V[c] = V[a] + (V[b] - V[a]) * t
            g[c] = 0
            done.add(c)
    K = []
    idx = {}
    V = list(V)

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in idx:
            t = g[a] / (g[a] - g[b])
            idx[k] = len(V)
            V.append(V[a] + (V[b] - V[a]) * t)
        return idx[k]

    pos, neg = (g[F] > 0).sum(1), (g[F] < 0).sum(1)
    K += F[(neg == 0) & (pos > 0)].tolist()
    for f in F[(neg > 0) & (pos > 0)]:
        q = []
        for i in range(3):
            a, b = f[i], f[(i + 1) % 3]
            if g[a] >= 0:
                q.append(a)
            if g[a] * g[b] < 0:
                q.append(cut(a, b))
        K += [(q[0], q[i], q[i + 1]) for i in range(1, len(q) - 1)]
    F = np.array(K, int)
    V = np.array(V)
    u, F = np.unique(F, return_inverse=True)
    return V[u], F.reshape(-1, 3)


def biggest(V, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc

    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    _, l = cc(coo_matrix((np.ones(len(e)), e.T), (len(V),) * 2), directed=False)
    k = np.bincount(l[F[:, 0]]).argmax()
    F = F[l[F[:, 0]] == k]
    u, F = np.unique(F, return_inverse=True)
    return V[u], F.reshape(-1, 3)


def hem(x, y):
    d = np.array([-0.80, -0.60])
    q = np.clip(((x - 6.1) * d[0] + (y - 0.05) * d[1]) / 0.80, 0, 1)
    return ROPE1(x, y) - (0.045 + 0.20 * q * q * (3 - 2 * q) + 0.008 * np.sin(5 * np.arctan2(y, x - 6.1)))


def bags():
    from skimage.measure import marching_cubes as mc

    G = np.load(R + "cover_grid.npz")
    o = {}
    V, F, _, _ = mc(G["bag_low"], 0, spacing=(H,) * 3)
    V = V + O
    V, F = clip(V, F, ROPE1(V[:, 0], V[:, 1]) + 0.015 - V[:, 2])
    V, F = clip(V, F, V[:, 2] - 2.705)
    o["low"] = biggest(V, F)
    V, F, _, _ = mc(G["bag_hood"], 0, spacing=(H,) * 3)
    V = V + O
    V, F = clip(V, F, V[:, 2] - hem(V[:, 0], V[:, 1]))
    d = axis(S_A)
    q = V - TR
    r = np.linalg.norm(q - np.outer(q @ d, d), axis=1)
    V, F = clip(V, F, np.where(q @ d > 0, r - 0.088, 1.0))
    o["hood"] = biggest(V, F)
    for k, (V, F) in o.items():
        a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        _, cn = np.unique(e, axis=0, return_counts=True)
        print(
            k,
            len(V),
            len(F),
            "edges with 1/2/3+ faces",
            (cn == 1).sum(),
            (cn == 2).sum(),
            (cn > 2).sum(),
            "area",
            round(a, 2),
            "outward",
            round(float((n * (V[F].mean(1) - V.mean(0))).sum(1).mean() > 0), 2),
        )
        np.savez(R + f"cover_bag_{k}.npz", V=V, F=F)


PR_LOW, PR_HOOD = -26.0, -12.0  # m/s2 along the normal: minus = lashed tight on the stuffing, so the creases between the pillows stay


def core():  # dark filling under the canvas, inside both states
    from skimage.measure import marching_cubes as mc
    from scipy.ndimage import gaussian_filter as gf

    G = np.load(R + "cover_grid.npz")
    D = np.maximum(G["bodyA"], G["bodyB"]) + 0.035
    X, Y, Z = np.meshgrid(*AX, indexing="ij")
    D = gf(np.maximum(np.maximum(D, 2.66 - Z), np.abs(Y) - 0.60), 1.0)
    V, F, _, _ = mc(D, 0, spacing=(H,) * 3, step_size=2)
    V, F = biggest(V + O, F)
    np.savez(R + "cover_core.npz", V=V, F=F)
    print("core", V.shape, F.shape, V.min(0), V.max(0))


# --- solver --------------------------------------------------------------------------------------------------------------------------------------
@nb.njit(cache=True, fastmath=True)
def tri(D, x, y, z, ox, oy, oz, h):  # trilinear value and gradient
    fx, fy, fz = (x - ox) / h, (y - oy) / h, (z - oz) / h
    i, j, k = int(fx), int(fy), int(fz)
    if i < 0 or j < 0 or k < 0 or i >= D.shape[0] - 1 or j >= D.shape[1] - 1 or k >= D.shape[2] - 1:
        return 1.0, 0.0, 0.0, 1.0
    a, b, c = fx - i, fy - j, fz - k
    v000, v100, v010, v110, v001, v101, v011, v111 = (
        D[i, j, k],
        D[i + 1, j, k],
        D[i, j + 1, k],
        D[i + 1, j + 1, k],
        D[i, j, k + 1],
        D[i + 1, j, k + 1],
        D[i, j + 1, k + 1],
        D[i + 1, j + 1, k + 1],
    )
    x00, x10, x01, x11 = v000 + (v100 - v000) * a, v010 + (v110 - v010) * a, v001 + (v101 - v001) * a, v011 + (v111 - v011) * a
    y0, y1 = x00 + (x10 - x00) * b, x01 + (x11 - x01) * b
    gx = ((v100 - v000) * (1 - b) + (v110 - v010) * b) * (1 - c) + ((v101 - v001) * (1 - b) + (v111 - v011) * b) * c
    gy = (x10 - x00) * (1 - c) + (x11 - x01) * c
    gz = y1 - y0
    n = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
    return y0 + (y1 - y0) * c, gx / n, gy / n, gz / n


@nb.njit(cache=True, fastmath=True)
def solve(x, w, E, L, s):  # distance constraints, s = share of the error removed per pass
    for c in range(len(E)):
        i, j = E[c, 0], E[c, 1]
        wi, wj = w[i], w[j]
        ws = wi + wj
        if ws == 0:
            continue
        dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
        l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
        q = s[c] * (l - L[c]) / (l * ws)
        x[i, 0] -= wi * q * dx
        x[i, 1] -= wi * q * dy
        x[i, 2] -= wi * q * dz
        x[j, 0] += wj * q * dx
        x[j, 1] += wj * q * dy
        x[j, 2] += wj * q * dz


@nb.njit(cache=True, fastmath=True)
def collide(x, p, w, D, ox, oy, oz, h, d0, mu, band, pull):  # body contact with friction; band[i] > 0: rope presses the cloth to the body
    for i in range(len(x)):
        if w[i] == 0:
            continue
        d, gx, gy, gz = tri(D, x[i, 0], x[i, 1], x[i, 2], ox, oy, oz, h)
        if d < d0:
            q = min(d0 - d, 0.02)
            x[i, 0] += gx * q
            x[i, 1] += gy * q
            x[i, 2] += gz * q
            vx, vy, vz = x[i, 0] - p[i, 0], x[i, 1] - p[i, 1], x[i, 2] - p[i, 2]
            vn = vx * gx + vy * gy + vz * gz
            tx, ty, tz = vx - vn * gx, vy - vn * gy, vz - vn * gz
            t = np.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
            f = min(1.0, mu * q / t)
            x[i, 0] -= f * tx
            x[i, 1] -= f * ty
            x[i, 2] -= f * tz
        elif band[i] > 0 and d > d0 + 0.004:
            q = min((d - d0 - 0.004) * pull * band[i], 0.01)
            x[i, 0] -= gx * q
            x[i, 1] -= gy * q
            x[i, 2] -= gz * q * 0.3


@nb.njit(cache=True, fastmath=True)
def selfcol(x, p, w, X0, h, cell, head, nxt, mu):  # keeps every two vertices at least h apart (pairs that are close at rest are left alone)
    n = len(x)
    m = len(head)
    head[:] = -1
    for i in range(n):
        a, b, c = int(np.floor(x[i, 0] / cell)), int(np.floor(x[i, 1] / cell)), int(np.floor(x[i, 2] / cell))
        k = ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) % m
        nxt[i] = head[k]
        head[k] = i
    for i in range(n):
        a, b, c = int(np.floor(x[i, 0] / cell)), int(np.floor(x[i, 1] / cell)), int(np.floor(x[i, 2] / cell))
        for da in range(-1, 2):
            for db in range(-1, 2):
                for dc in range(-1, 2):
                    j = head[(((a + da) * 73856093) ^ ((b + db) * 19349663) ^ ((c + dc) * 83492791)) % m]
                    while j >= 0:
                        if j > i:
                            dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                            l2 = dx * dx + dy * dy + dz * dz
                            if l2 < h * h and l2 > 1e-12:
                                r2 = (X0[i, 0] - X0[j, 0]) ** 2 + (X0[i, 1] - X0[j, 1]) ** 2 + (X0[i, 2] - X0[j, 2]) ** 2
                                if r2 > 2.6 * h * h and w[i] + w[j] > 0:
                                    l = np.sqrt(l2)
                                    q = (h - l) / l / (w[i] + w[j]) * 0.8
                                    for k in range(3):
                                        e = (dx, dy, dz)[k] * q
                                        x[i, k] += w[i] * e
                                        x[j, k] -= w[j] * e
                                    for k in range(3):  # rub
                                        vi, vj = x[i, k] - p[i, k], x[j, k] - p[j, k]
                                        r = (vi - vj) * mu * 0.5
                                        x[i, k] -= r * (w[i] > 0)
                                        x[j, k] += r * (w[j] > 0)
                        j = nxt[j]


@nb.njit(cache=True, fastmath=True)
def normals(x, Q, n):
    n[:] = 0
    for f in range(len(Q)):
        a, b, c, d = Q[f, 0], Q[f, 1], Q[f, 2], Q[f, 3]
        ux, uy, uz = x[c, 0] - x[a, 0], x[c, 1] - x[a, 1], x[c, 2] - x[a, 2]
        vx, vy, vz = x[d, 0] - x[b, 0], x[d, 1] - x[b, 1], x[d, 2] - x[b, 2]
        X, Y, Z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for q in (a, b, c, d):
            n[q, 0] += X
            n[q, 1] += Y
            n[q, 2] += Z
    for i in range(len(n)):
        l = np.sqrt(n[i, 0] ** 2 + n[i, 1] ** 2 + n[i, 2] ** 2) + 1e-12
        n[i, 0] /= l
        n[i, 1] /= l
        n[i, 2] /= l


class Cloth:
    def __init__(s, V, Q, seed=0):
        s.x = V.copy()
        s.v = np.zeros_like(V)
        s.Q = Q
        n = len(V)
        r = np.random.default_rng(seed)
        e = np.sort(np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1)
        e = e[e[:, 0] != e[:, 1]]
        s.E = np.unique(e, axis=0)
        u, c = np.unique(e, axis=0, return_counts=True)
        s.border = np.unique(u[c == 1])
        sh = np.vstack([Q[:, [0, 2]], Q[:, [1, 3]]])
        sh = sh[sh[:, 0] != sh[:, 1]]
        nb_ = [[] for _ in range(n)]
        [(nb_[a].append(b), nb_[b].append(a)) for a, b in s.E]
        b = []  # bending: across every vertex to the opposite neighbour
        for i in range(n):
            q = nb_[i]
            if len(q) < 3:
                continue
            d = V[q] - V[i]
            d /= np.linalg.norm(d, axis=1)[:, None] + 1e-12
            c = d @ d.T
            for a in range(len(q)):
                k = int(c[a].argmin())
                if c[a, k] < -0.75 and q[a] < q[k]:
                    b.append((q[a], q[k]))
        s.B = np.unique(np.array(b), axis=0)
        s.C = np.vstack([s.E, sh, s.B])
        s.kind = np.r_[np.zeros(len(s.E), int), np.ones(len(sh), int), np.full(len(s.B), 2)]
        o = r.permutation(len(s.C))
        s.C, s.kind = s.C[o].astype(np.int64), s.kind[o]
        s.X0 = V.copy()
        s.L1 = np.linalg.norm(V[s.C[:, 0]] - V[s.C[:, 1]], axis=1)
        s.w = np.ones(n)
        s.edge = float(np.median(np.linalg.norm(V[s.E[:, 0]] - V[s.E[:, 1]], axis=1)))

    def grow(s, eh, ev):  # rest lengths: a little wider (eh) and longer (ev) than the start shape; numbers or per-vertex arrays
        i, j = s.C.T
        d = s.X0[i] - s.X0[j]
        l = np.linalg.norm(d, axis=1) + 1e-12
        m = np.clip(np.abs(d[:, 2]) / l, 0, 1) ** 2
        f = lambda q: (np.broadcast_to(q, (len(s.x),))[i] + np.broadcast_to(q, (len(s.x),))[j]) / 2
        s.L2 = s.L1 * np.sqrt((1 + f(ev)) ** 2 * m + (1 + f(eh)) ** 2 * (1 - m))

    def run(
        s,
        D,
        T,
        pins=None,
        target=None,
        band=None,
        g=9.81,
        press=0.0,
        sub=10,
        bend=0.10,
        shear=0.45,
        mu=0.5,
        d0=0.006,
        h=0.8,
        damp=2.5,
        tgrow=0.6,
        log=None,
        tpin=0.8,
        smooth_g=None,
    ):
        n = len(s.x)
        x, v = s.x, s.v
        dt = 1 / 60 / sub
        h = h * s.edge
        head = np.empty(1 << 16, np.int64)
        nxt = np.empty(n, np.int64)
        N = np.empty((n, 3))
        w = s.w.copy()
        k = np.array([1.0, shear, bend])[s.kind]
        st = None
        if pins is not None:
            w[pins] = 0
            st = x[pins].copy()
        for f in range(T):
            a = min(1.0, f / 60 / tgrow) if tgrow else 1.0
            L = s.L1 + (s.L2 - s.L1) * a
            b = band(x) if band is not None else np.zeros(n)
            for q in range(sub):
                p = x.copy()
                if np.any(press):
                    normals(x, s.Q, N)
                    v += N * press * dt
                v[:, 2] -= g * dt
                v *= 1 - (damp if f < T - 40 else 45.0) * dt
                x += v * dt * w[:, None]
                if pins is not None:
                    t = min(1.0, (f + q / sub) / 60 / tpin)
                    t = t * t * (3 - 2 * t)
                    x[pins] = st + (target - st) * t
                solve(x, w, s.C, L, k)
                if q % 2 == 0:
                    selfcol(x, p, w, s.X0, h, h, head, nxt, 0.3)
                collide(x, p, w, D, *O, H, d0, mu, b, 0.5 * a)
                v[:] = (x - p) / dt
                sp = np.sqrt((v * v).sum(1))
                v *= np.minimum(1, 3.0 / np.maximum(sp, 1e-9))[:, None]
            if log and (f % log == log - 1 or f == T - 1):
                l = np.linalg.norm(x[s.C[:, 0]] - x[s.C[:, 1]], axis=1)
                e = (l / L)[s.kind == 0]
                print(
                    f"  frame {f + 1}: speed {np.percentile(sp, 90):.3f} m/s, stretch p1 {np.percentile(e, 1):.3f} p50 {np.median(e):.3f} p99 {np.percentile(e, 99):.3f}, z {x[:, 2].min():.2f}..{x[:, 2].max():.2f}",
                    flush=True,
                )
        s.L1 = L
        s.x, s.v = x, v
        return s


def loops(Q, n):  # border loops as ordered vertex lists
    e = {}
    for a, b in np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]):
        if a != b:
            e[(a, b)] = 1
    nx = {a: b for a, b in e if (b, a) not in e}
    o = []
    while nx:
        a, b = nx.popitem()
        q = [a]
        while b != a and b in nx:
            q.append(b)
            b = nx.pop(b)
        o.append(np.array(q))
    return sorted(o, key=len, reverse=True)


VALLEYS = [
    [(597.5, 262), (597, 272), (596.5, 284), (598, 293)],
    [(618, 262), (621, 272), (622, 284), (621, 300)],
    [(647, 266), (650, 273), (650, 285), (648, 301)],
    [(664, 270), (666.5, 278), (667, 288), (666, 300)],
]


def valley_points(D):  # picture lines of the soft vertical folds, laid on the collider by ray marching from the eye
    o = []
    for L in VALLEYS:
        q = np.array(L, float)
        t = np.linspace(0, len(q) - 1, 40)
        uv = np.stack([np.interp(t, range(len(q)), q[:, k]) for k in (0, 1)], 1)
        for i, (u, v) in enumerate(uv):
            d = S.pick.ray(u, v)
            d /= np.linalg.norm(d)
            s = 6.8
            for _ in range(80):
                p = S.pick.E0 + d * s
                g = tri(D, *p, *O, H)[0]
                if g < 0.004:
                    break
                s += max(g * 0.8, 0.004)
            o.append((*p, np.clip(t[i] / 1.2, 0, 1)))
    return np.array(o)


def surface_distance(V, Q, cut=0.30):  # signed distance grid of a cloth (inside = negative), for the layer above it
    from scipy.spatial import cKDTree

    P, N_ = quad_points(V, Q)
    t = cKDTree(P)
    X = np.stack(np.meshgrid(*AX, indexing="ij"), -1).reshape(-1, 3)
    d, i = t.query(X, distance_upper_bound=cut, workers=6)
    ok = np.isfinite(d)
    d = np.minimum(d, cut)
    d[ok] *= np.where(((X[ok] - P[i[ok]]) * N_[i[ok]]).sum(1) < 0, -1, 1)
    return d.reshape(N).astype(np.float32)


def surface_distance_old(V, Q, cut=0.30):
    from scipy.spatial import cKDTree

    m = [V]
    for a, b in ((0.5, 0.5), (0.25, 0.5), (0.75, 0.5), (0.5, 0.25), (0.5, 0.75)):
        A_ = V[Q[:, 0]] + (V[Q[:, 1]] - V[Q[:, 0]]) * a
        B_ = V[Q[:, 3]] + (V[Q[:, 2]] - V[Q[:, 3]]) * a
        m.append(A_ + (B_ - A_) * b)
    t = cKDTree(np.vstack(m))
    X = np.stack(np.meshgrid(*AX, indexing="ij"), -1).reshape(-1, 3)
    d, _ = t.query(X, distance_upper_bound=cut, workers=4)
    return np.minimum(d, cut).reshape(N).astype(np.float32)


def quad_points(V, Q):
    P, N_ = [], []
    n = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    for a in (0.1, 0.5, 0.9):
        for b in (0.1, 0.5, 0.9):
            A_ = V[Q[:, 0]] + (V[Q[:, 1]] - V[Q[:, 0]]) * a
            B_ = V[Q[:, 3]] + (V[Q[:, 2]] - V[Q[:, 3]]) * a
            P.append(A_ + (B_ - A_) * b)
            N_.append(n)
    return np.vstack(P), np.vstack(N_)


def clear(X, Qx, V, Q, gap=0.009, it=4):  # upper cloth lifted off the lower one exactly (the grid is only 2 cm fine)
    from scipy.spatial import cKDTree

    P, N_ = quad_points(V, Q)
    t = cKDTree(P)
    x = X.copy()
    e = np.unique(np.sort(np.vstack([Qx[:, [0, 1]], Qx[:, [1, 2]], Qx[:, [2, 3]], Qx[:, [3, 0]]]), 1), axis=0)
    for k in range(it):
        d, i = t.query(x, distance_upper_bound=0.06, workers=4)
        ok = np.isfinite(d)
        s = np.full(len(x), 1.0)
        s[ok] = ((x[ok] - P[i[ok]]) * N_[i[ok]]).sum(1)
        m = ok & (s < gap) & (s > -0.05)
        lift = np.zeros(len(x))
        lift[m] = gap - s[m]
        x[m] += N_[i[m]] * lift[m][:, None]
        if k < it - 1:
            a = np.zeros_like(x)
            c = np.zeros(len(x))
            [np.add.at(a, e[:, u], x[e[:, v]]) for u, v in ((0, 1), (1, 0))]
            [np.add.at(c, e[:, u], 1) for u in (0, 1)]
            w = np.clip(lift / 0.01, 0, 0.5)[:, None]
            x = x * (1 - w) + a / c[:, None] * w
    print("  lifted", int(m.sum()), "of", len(x), "in the last pass, max", round(float(lift.max()), 4))
    return x


@nb.njit(cache=True, fastmath=True)
def even_pass(x, u, b, n, D, ox, oy, oz, h, it):
    a = np.empty_like(x)
    for k in range(it):
        a[:] = 0
        for c in range(len(u)):
            i, j = u[c, 0], u[c, 1]
            for q in range(3):
                a[i, q] += x[j, q]
                a[j, q] += x[i, q]
        for i in range(len(x)):
            if b[i]:
                continue
            for q in range(3):
                x[i, q] += 0.6 * (a[i, q] / n[i] - x[i, q])
            g, gx, gy, gz = tri(D, x[i, 0], x[i, 1], x[i, 2], ox, oy, oz, h)
            g = min(max(g, -0.01), 0.01) * 0.8
            x[i, 0] -= gx * g
            x[i, 1] -= gy * g
            x[i, 2] -= gz * g


def edges(Q):
    e = np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    e = e[e[:, 0] != e[:, 1]]
    return np.unique(np.sort(e, 1), axis=0, return_counts=True)


def even(V, Q, D, it=80):  # evens out the mesh on its own start surface and closes tiny quads that would crumple
    x = V.copy()
    l0 = None
    for k in range(3):
        u, c = edges(Q)
        b = np.zeros(len(x), bool)
        b[u[c == 1].ravel()] = True
        n = np.maximum(np.bincount(u.ravel(), minlength=len(x)), 1).astype(float)
        even_pass(x, u, b, n, D, *O, H, it)
        l = np.linalg.norm(x[u[:, 0]] - x[u[:, 1]], axis=1)
        l0 = l.min() if l0 is None else l0
        m = l < 0.32 * np.median(l)
        if not m.any():
            break
        p = np.arange(len(x))
        for i, j in u[m]:
            i, j = p[i], p[j]
            (i != j) and p.__setitem__(p == max(i, j), min(i, j))
        Q = p[Q]
        R_ = []
        for f in Q:  # faces that lost a corner become triangles, others vanish
            g = [f[i] for i in range(4) if f[i] != f[i - 1]]
            if len(g) == 4 and len(set(g)) == 4:
                R_.append(g)
            elif len(g) == 3 and len(set(g)) == 3:
                R_.append([*g, g[2]])
        w, Q = np.unique(np.array(R_), return_inverse=True)
        Q = Q.reshape(-1, 4)
        x = x[w]
    print(
        "  evened: shortest edge",
        round(l0, 4),
        "->",
        round(l.min(), 4),
        "median",
        round(float(np.median(l)), 4),
        "longest",
        round(l.max(), 4),
        "verts",
        len(V),
        "->",
        len(x),
    )
    return x, Q


def push_out(V, D, d0, it=40):  # start positions outside the collider
    x = V.copy()
    p = x.copy()
    w = np.ones(len(x))
    b = np.zeros(len(x))
    [collide(x, p, w, D, *O, H, d0, 0.0, b, 0.0) for _ in range(it)]
    return x


def project(P, D, d0, it=60):  # points moved along the gradient to distance d0
    x = np.array(P, float)
    for _ in range(it):
        for i in range(len(x)):
            d, gx, gy, gz = tri(D, *x[i], *O, H)
            q = np.clip(d - d0, -0.03, 0.03) * 0.6
            x[i] -= np.array([gx, gy, gz * 0.15]) * q
    return x


def harmonic(Q, n, fix, val):  # smooth field(s) on the mesh with given values on some vertices
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    e, _ = edges(Q)
    i = np.r_[e[:, 0], e[:, 1]]
    j = np.r_[e[:, 1], e[:, 0]]
    W = coo_matrix((np.ones(len(i)), (i, j)), (n, n)).tocsr()
    L = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    free = np.setdiff1d(np.arange(n), fix)
    val = np.asarray(val, float).reshape(len(fix), -1)
    o = np.zeros((n, val.shape[1]))
    o[fix] = val
    o[free] = np.asarray(spsolve(L[free][:, free].tocsc(), -L[free][:, fix] @ val)).reshape(len(free), -1)
    return o


def low_B(G, t):
    """wet lower cover without stuffing: the same mesh laid over neck, shoulder and a straight skirt, then relaxed so that it hangs in long folds"""
    q = np.load(R + "cover_low_A.npz")
    Q, V, top, bot, ties = (q[k] for k in ("Q", "V", "top", "bot", "ties"))
    n = len(V)
    c0 = np.array(GAX)
    fix = np.r_[top, bot]
    a = np.arctan2(V[fix, 1] - c0[1], V[fix, 0] - c0[0])
    h = harmonic(Q, n, fix, np.c_[np.cos(a), np.sin(a), np.r_[np.zeros(len(top)), np.ones(len(bot))]])
    th = np.arctan2(h[:, 1], h[:, 0])
    w = np.clip(h[:, 2], 0, 1)
    o = np.argsort(a[: len(top)])
    at = a[: len(top)][o]
    rt, zt = np.hypot(*(V[top][o][:, :2] - c0).T), V[top][o][:, 2]
    r0, z0 = np.interp(th, at, rt, period=2 * np.pi), np.interp(th, at, zt, period=2 * np.pi)
    rs = SKIRT_R + 0.006 * np.sin(3 * th + 1) + 0.004 * np.sin(7 * th)
    zb = 2.692 + 0.012 * np.sin(4 * th + 2) + 0.010 * np.sin(9 * th)
    K = [(r0, z0), (rs - 0.030, np.full(n, 3.475)), (rs, np.full(n, 3.41)), (rs + 0.012, zb)]
    L = np.cumsum([np.zeros(n)] + [np.hypot(K[i + 1][0] - K[i][0], K[i + 1][1] - K[i][1]) for i in range(3)], axis=0)
    s_ = np.argsort(np.argsort(w)) / n
    s_ = 0.5 * w / w.max() + 0.5 * s_
    s_[top], s_[bot] = 0, 1
    s_ = s_ * L[-1]
    r = np.zeros(n)
    z = np.zeros(n)
    for i in range(3):
        m = s_ >= L[i] - 1e-9
        u = np.clip((s_ - L[i]) / np.maximum(L[i + 1] - L[i], 1e-6), 0, 1)
        r = np.where(m, K[i][0] + (K[i + 1][0] - K[i][0]) * u, r)
        z = np.where(m, K[i][1] + (K[i + 1][1] - K[i][1]) * u, z)
    P = np.c_[c0[0] + r * np.cos(th), c0[1] + r * np.sin(th), z]
    e, _ = edges(Q)
    for k in range(60):  # even the mesh along the surface, borders stay
        m_ = np.zeros_like(P)
        cn = np.zeros(n)
        [np.add.at(m_, e[:, i], P[e[:, j]]) for i, j in ((0, 1), (1, 0))]
        [np.add.at(cn, e[:, i], 1) for i in (0, 1)]
        N_ = P + 0.5 * (m_ / cn[:, None] - P)
        N_[top], N_[bot] = P[top], P[bot]
        rr = np.hypot(N_[:, 0] - c0[0], N_[:, 1] - c0[1])
        lim = np.interp(N_[:, 2], [2.6, 3.41, 3.475, 3.60], [SKIRT_R + 0.012, SKIRT_R, SKIRT_R - 0.03, 0])
        g = np.where(N_[:, 2] < 3.475, np.maximum(rr, lim), rr) / rr
        N_[:, :2] = c0 + (N_[:, :2] - c0) * g[:, None]
        P = N_
    c = Cloth(P, Q)
    c.grow(0.060, 0.012)
    rng = np.random.default_rng(2)
    fold = 0.010 * np.sin(17 * th + 2 * np.sin(3 * th)) * np.clip((3.40 - P[:, 2]) / 0.3, 0, 1)
    c.x = push_out(
        P + np.c_[np.cos(th), np.sin(th), 0 * th] * (np.maximum(fold, 0) + 0.004)[:, None] + rng.normal(0, 0.0005, P.shape), G["bodyB_low"], 0.010
    )
    pin = np.r_[top, ties[::2]]
    T = c.x[pin].copy()
    c.run(G["bodyB_low"], 150, pin, T, None, press=-2.0, g=20.0, log=50, bend=0.13, sub=9, tgrow=0.5, tpin=0.4, damp=3.0)
    np.savez(R + "cover_low_B.npz", V=c.x, Q=Q, X0=q["X0"], top=top, bot=bot, ties=ties)
    print("low B", round(time.time() - t, 1), "s, height", c.x[:, 2].min().round(3), c.x[:, 2].max().round(3))


def low(which):
    G = np.load(R + "cover_grid.npz")
    t = time.time()
    if which == "A":
        q = np.load(R + "cover_quads_low.npz")
        v_, q_ = even(q["V"], q["Q"], G["bag_low"])
        c = Cloth(push_out(v_, G["bodyA_low"], 0.010), q_)
        up_ = np.clip((c.X0[:, 2] - ROPE2(c.X0[:, 0], c.X0[:, 1]) + 0.05) / 0.10, 0, 1)
        c.grow(0.03 + 0.025 * up_, 0.02 + 0.20 * up_)
    else:
        return low_B(G, t)
    D = G[f"body{which}_low"]
    lp = loops(c.Q, len(c.x))
    z = [c.X0[l, 2].mean() for l in lp[:2]]
    top, bot = (lp[0], lp[1]) if z[0] > z[1] else (lp[1], lp[0])
    print("cloth", len(c.x), "edge", round(c.edge, 4), "loops", [len(l) for l in lp], "z", np.round(z, 2))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c.X0[bot], axis=0), axis=1))]
    if which == "A":
        P = c.x[top].copy()
        P[:, 2] = ROPE1(P[:, 0], P[:, 1]) + 0.01
        P = project(P, D, 0.010)
        P[:, 2] = ROPE1(P[:, 0], P[:, 1]) + 0.01
        k = np.r_[True, np.diff((s / 0.23).astype(int)) > 0]
        k[-3:] = False
        tie = bot[k]
        cen = np.array([6.28, -0.03])
        T = c.x[tie].copy()
        a_ = np.arctan2(T[:, 1] - cen[1], T[:, 0] - cen[0])
        r_ = 1 / (np.abs(np.cos(a_) / 0.47) ** 3.4 + np.abs(np.sin(a_) / 0.58) ** 3.4) ** (1 / 3.4)
        T[:, 0], T[:, 1], T[:, 2] = cen[0] + r_ * np.cos(a_), cen[1] + r_ * np.sin(a_), 2.684
        band = lambda x: np.clip(1 - np.abs(x[:, 2] - ROPE2(x[:, 0], x[:, 1])) / 0.016, 0, 1) ** 0.5 * (x[:, 2] > 2.75)
        c.run(D, 230, np.r_[top, tie], np.vstack([P, T]), band, press=PR_LOW, log=46, bend=0.07, sub=9, mu=0.30)
        ties = tie
    np.savez(R + f"cover_low_{which}.npz", V=c.x, Q=c.Q, X0=c.X0, top=top, bot=bot, ties=ties)
    print("low", which, round(time.time() - t, 1), "s")


def hood(which):
    G = np.load(R + "cover_grid.npz")
    t = time.time()
    l = np.load(R + f"cover_low_{which}.npz")
    D = np.minimum(G[f"body{which}"], surface_distance(l["V"], l["Q"]) - 0.012).astype(np.float32)
    print("collider", round(time.time() - t, 1), "s")
    if which == "A":
        q = np.load(R + "cover_quads_hood.npz")
        v_, q_ = even(q["V"], q["Q"], G["bag_hood"])
        c = Cloth(push_out(v_, D, 0.012), q_, 1)
        hh = np.clip((4.12 - c.X0[:, 2]) / 0.45, 0, 1)
        c.grow(0.018 + 0.075 * hh, 0.02 + 0.13 * hh)
    else:
        q = np.load(R + "cover_hood_A.npz")
        c = Cloth(q["X0"], q["Q"], 1)
        hh = np.clip((4.12 - c.X0[:, 2]) / 0.45, 0, 1)
        c.grow(0.018 + 0.075 * hh, 0.02 + 0.13 * hh)
        c.L1 = c.L2.copy()
        c.x = q["V"].copy()
    lp = loops(c.Q, len(c.x))
    m = [np.linalg.norm(c.X0[k].mean(0) - (TR + [0.3, 0, 0])) for k in lp]
    ring = lp[int(np.argmin(m))]
    skirt = lp[0] if lp[0] is not ring else lp[1]
    print("cloth", len(c.x), "edge", round(c.edge, 4), "loops", [len(k) for k in lp])
    d = axis(S_A if which == "A" else S_B)
    y = np.array([0, 1.0, 0])
    z = np.cross(d, y)
    d0 = axis(S_A)
    z0 = np.cross(d0, y)
    r = c.X0[ring] - TR
    a = np.arctan2(r @ z0, r @ y)
    T = TR + d * AXIS_L + (np.cos(a)[:, None] * y + np.sin(a)[:, None] * z) * RING_R
    free = lambda x: (np.linalg.norm((x - TR)[:, 1:], axis=1) > 0.30) | (x[:, 0] < 6.6)
    rope = lambda x: np.maximum(
        np.clip(1 - np.abs(x[:, 2] - ROPE1(x[:, 0], x[:, 1])) / 0.017, 0, 1) ** 0.5,
        0.6 * np.clip(1 - np.abs(x[:, 2] - ROPE0(x[:, 0], x[:, 1])) / 0.020, 0, 1) ** 0.5 * free(x),
    )
    vp_ = valley_points(D)
    from scipy.spatial import cKDTree

    tv = cKDTree(vp_[:, :3])

    def valley(x):
        d_, i_ = tv.query(x, distance_upper_bound=0.028)
        ok = np.isfinite(d_)
        o = np.zeros(len(x))
        o[ok] = np.clip(1.3 - d_[ok] / 0.022, 0, 1) * vp_[i_[ok], 3] * 0.9
        return o

    band = (lambda x: np.maximum(rope(x), valley(x))) if which == "A" else rope
    if which == "A":
        c.run(
            D,
            200,
            ring,
            T,
            band,
            log=40,
            bend=0.09,
            sub=9,
            d0=0.009,
            press=PR_HOOD * np.clip((np.linalg.norm(c.X0 - TR - axis(S_A) * AXIS_L, axis=1) - 0.30) / 0.16, -0.35, 1)[:, None],
            mu=0.35,
        )
    else:
        c.run(D, 170, ring, T, band, log=34, bend=0.12, sub=9, d0=0.009, g=16.0, tgrow=0, tpin=1.2)
    c.x = clear(c.x, c.Q, l["V"], l["Q"])
    np.savez(R + f"cover_hood_{which}.npz", V=c.x, Q=c.Q, X0=c.X0, ring=ring, skirt=skirt)
    print("hood", which, round(time.time() - t, 1), "s")


if __name__ == "__main__":
    k = sys.argv[1]
    {"grid": grids, "bags": bags, "core": core, "low": lambda: low(sys.argv[2]), "hood": lambda: hood(sys.argv[2])}[k]()
