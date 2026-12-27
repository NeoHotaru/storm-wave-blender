"""Closed collision shapes for the water solver: python collision.py -> heavy/ship/collision_v2.npz (gun deck at z = 2.40) and collision_low_v2.npz (gun deck at z = 0.70 as written in the brief). collision.npz itself is the early version from the block-out; it is left alone because the water simulation was started with it. Checks: every edge in exactly two faces, consistent orientation, volume > 0."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, sys

sys.path.insert(0, (PROJ + "ship"))
import geom as G

OUT = HEAVY + "ship/"


def weld(V, F, e=1e-6):
    k = np.round(V / e).astype(np.int64)
    _, i, j = np.unique(k, axis=0, return_index=True, return_inverse=True)
    j = j.ravel()
    F = j[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[i], F


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def check(V, F):
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    u, n = np.unique(np.sort(E, 1), axis=0, return_counts=True)
    d, m = np.unique(E, axis=0, return_counts=True)
    return bool((n == 2).all()), bool((m == 1).all()), int((n != 2).sum())


def quads(a, b, c, d):
    return np.vstack([np.c_[a, b, c], np.c_[a, c, d]])


def outward(V, F):
    return (V, F) if volume(V, F) > 0 else (V, F[:, ::-1])


def prism(poly, z0, z1):  # convex plan polygon
    p = np.asarray(poly, float)
    n = len(p)
    V = np.vstack([np.c_[p, np.full(n, z0)], np.c_[p, np.full(n, z1)]])
    i = np.arange(n)
    j = (i + 1) % n
    F = [quads(i, j, j + n, i + n)]
    k = np.arange(1, n - 1)
    F += [np.c_[np.zeros(n - 2, int), k + 1, k], np.c_[np.full(n - 2, n), k + n, k + 1 + n]]
    return outward(V, np.vstack(F))


def box(x0, x1, y0, y1, z0, z1):
    return prism([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1)


def ring(x, y, r, n=16):
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[x + r * np.cos(a), y + r * np.sin(a)]


def cyl_y(x, z, r, y0, y1, n=20):
    V, F = prism(ring(0, 0, r, n), y0, y1)
    return outward(np.c_[x + V[:, 0], V[:, 2], z + V[:, 1]], F)


def loft(rings):  # closed stack of rings with the same number of points
    R = np.array(rings)
    m, n = R.shape[:2]
    V = np.vstack([R.reshape(-1, 3), R[0].mean(0), R[-1].mean(0)])
    F = []
    i = np.arange(n)
    j = (i + 1) % n
    for k in range(m - 1):
        F.append(quads(k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i))
    F += [np.c_[np.full(n, m * n), j, i], np.c_[np.full(n, m * n + 1), (m - 1) * n + i, (m - 1) * n + j]]
    return outward(V, np.vstack(F))


def hull():  # closed shell: keel - outer skin - rail - inner bulwark face - deck - centre line, both sides, transom at x = -6
    s = np.unique(np.r_[np.linspace(0, 2.5, 34), np.linspace(2.5, G.S_PLATE, 60), np.linspace(G.S_PLATE, G.s_of_x(-6.0), 70)])
    n = G.normal_in(s)
    n3 = np.c_[n, np.zeros(len(s))]
    n3[0] = (-1, 0, 0)
    cols = []
    tk = 0.12
    inn = 0.02
    for z in np.r_[np.linspace(G.KEEL, G.WL, 9), np.linspace(G.WL, 0, 17)[1:]]:
        o = np.interp(z, [-1.5, 0], [0.02, tk])
        cols.append(G.hull(s, z) - n3 * o)
    top = G.rail(s)
    H = np.maximum(top[:, 2], 0.06)
    D = G.deck_edge(s)
    for h in np.linspace(0, 1, 7)[1:]:
        cols.append((D + (top - D) * h) * [1, 1, 0] + np.c_[np.zeros((len(s), 2)), H * h] - n3 * tk)
    for h in np.linspace(1, 0, 7):
        cols.append((D + (top - D) * h) * [1, 1, 0] + np.c_[np.zeros((len(s), 2)), H * h] + n3 * inn)
    foot = cols[-1]
    for w in np.linspace(0, 1, 12)[1:]:
        cols.append(np.c_[foot[:, 0], foot[:, 1] * (1 - w), np.zeros(len(s))])
    keel = cols[0].copy()
    keel[:, 1] = 0
    cols.insert(0, keel)
    A = np.array(cols).transpose(1, 0, 2)
    A[0, :, 1] = 0
    A[:, :, 1] = np.maximum(A[:, :, 1], 0)
    A[-1, :, 0] = -6.0  # stations x points
    m, k, _ = A.shape
    V = np.vstack([A.reshape(-1, 3), (A * G.M).reshape(-1, 3)])
    id_ = np.arange(m * k).reshape(m, k)
    a, b, c, d = id_[:-1, :-1].ravel(), id_[1:, :-1].ravel(), id_[1:, 1:].ravel(), id_[:-1, 1:].ravel()
    F = quads(a, b, c, d)
    F = np.vstack([F, F[:, ::-1] + m * k])
    e = id_[-1]
    f = e + m * k
    F = np.vstack([F, quads(e[1:-1][:-1], f[1:-1][:-1], f[1:-1][1:], e[1:-1][1:]), [[e[0], f[1], e[1]]], [[e[-1], e[-2], f[-2]]]]) if False else F
    cap = quads(e[:-1], f[:-1], f[1:], e[1:])
    F = np.vstack([F, cap])
    return outward(*weld(V, F, 1e-5))


def gun():  # canvas lump: outer outline of the finished covers (before the wave), slice by slice
    V = np.vstack([np.load(G.HERE + f"ref/cover_{k}_A.npz")["V"] for k in ("low", "hood")])
    a = np.arange(28) * 2 * np.pi / 28
    R = []
    zz = np.r_[np.linspace(2.62, 4.20, 14), 4.29]
    for z in zz:
        P = V[np.abs(V[:, 2] - z) < 0.075][:, :2]
        c = np.array([6.22, -0.03]) if z < 4.1 else (P.min(0) + P.max(0)) / 2
        d = P - c
        t = np.arctan2(d[:, 1], d[:, 0])
        r = np.hypot(*d.T)
        q = np.array([r[np.abs((t - u + np.pi) % (2 * np.pi) - np.pi) < 0.16].max(initial=0.12) for u in a])
        q = (np.roll(q, 1) + 2 * q + np.roll(q, -1)) / 4
        R.append(np.c_[c[0] + q * np.cos(a), c[1] + q * np.sin(a), np.full(28, z)])
    return loft(R)


def shapes(low=False):
    S = {"hull": hull()}
    E = G.EYE
    P = G.PLATFORM.copy()
    fl = G.FLOOR_Z
    up = {}
    up["platform"] = prism(P, -0.25, fl)
    x0, x1, y0, y1, z = G.HATCH
    up["hatch"] = box(x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02, fl - 0.1, z)
    x0, x1, y0, y1, z = G.SLAB
    h = G.SLAB_FRONT
    up["gun_slab"] = prism([(x0, y0), (x1, -h), (x1, h), (x0, y1)], z - 0.24, z)
    up["gun_pedestal"] = prism(ring(*G.GUN_AXIS, 0.45), fl - 0.1, z)
    up["gun"] = gun()
    if low:
        for k, (V, F) in up.items():
            up[k] = (G.to_low(V), F)
        q = G.to_low(np.c_[P, np.full(len(P), fl)])
        hb = np.interp(-q[:, 0], -G._q[:, 0], G._q[:, 1]) - 0.15
        q[:, 1] = np.maximum(q[:, 1], -hb)
        q[3:5, 0] = 0.55
        up["platform"] = prism(q[:, :2], -0.25, q[0, 2])  # cut at the hull side, otherwise it would hang 1.8 m over the sea
    S.update(up)
    S["windlass_bed"] = box(13.35, 14.75, -0.80, 1.12, -0.1, 0.30)
    S["windlass_drum_p"] = cyl_y(14.10, 0.63, 0.40, 0.56, 1.08)
    S["windlass_body"] = cyl_y(14.10, 0.62, 0.50, -0.42, 0.56)
    S["windlass_drum_s"] = cyl_y(14.10, 0.66, 0.36, -0.98, -0.42)
    for i, b in enumerate(G.BOLLARDS):
        d = b[1] - b[0]
        l = np.linalg.norm(d)
        d /= l
        n = np.array([-d[1], d[0]])
        c = b.mean(0)
        S[f"bollard{i}_base"] = prism([c + d * a * (l / 2 + 0.20) + n * e * 0.19 for a, e in ((-1, -1), (1, -1), (1, 1), (-1, 1))], -0.1, 0.10)
        for j in (0, 1):
            S[f"bollard{i}_{j}"] = prism(ring(*b[j], 0.115, 14), -0.1, 0.45)
    S["vent"] = box(9.17, 9.74, 4.725, 5.060, -0.1, 0.55)
    S["air_pipe_0"] = prism(ring(8.79, 5.118, 0.105, 12), -0.1, 0.44)
    S["air_pipe_1"] = prism(ring(8.41, 5.126, 0.100, 12), -0.1, 0.43)
    S["scuttle"] = box(G.SCUTTLE[0] - 0.16, G.SCUTTLE[0] + 0.16, G.SCUTTLE[1] - 0.31, G.SCUTTLE[1] + 0.31, -0.1, 0.11)
    S["bulkhead"] = box(-2.5, 0.55, -7.0, 7.0, 0.0, 9.0)
    return S


if __name__ == "__main__":
    for low, name in ((False, "collision_v2.npz"), (True, "collision_low_v2.npz")):
        S = shapes(low)
        D = {"names": np.array(list(S))}
        ok = True
        for i, (k, (V, F)) in enumerate(S.items()):
            V, F = weld(V, F)
            V, F = outward(V, F)
            a, b, bad = check(V, F)
            vol = volume(V, F)
            ok &= a and b and vol > 0
            D[f"v{i}"], D[f"f{i}"] = V.astype(np.float32), F.astype(np.int32)
            if not low or k in ("platform", "gun"):
                print(
                    f"{k:18s} verts {len(V):6d} tris {len(F):6d}  watertight {a}  oriented {b}  volume {vol:9.3f}  z {V[:, 2].min():6.2f} .. {V[:, 2].max():5.2f}  y {V[:, 1].min():5.2f} .. {V[:, 1].max():5.2f}"
                    + (f"  bad edges {bad}" if bad else "")
                )
        np.savez_compressed(OUT + name, **D)
        print("->", OUT + name, "ALL OK" if ok else "FAILED")
