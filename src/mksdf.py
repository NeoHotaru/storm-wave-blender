"""Signed distance of the ship (ship axes, + outside) for the water solver from closed meshes. python mksdf.py [collision.npz] [h]  -> heavy/ship/sdf.npz ; without a file a simple block-out from the measured points is used."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, json, numpy as np, warp as wp

wp.config.quiet = True
wp.config.kernel_cache_dir = HEAVY + "warp_cache"
wp.init()
D = "cuda:0"
src = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith("npz") else None
h = float(sys.argv[-1]) if len(sys.argv) > 1 and not sys.argv[-1].endswith("npz") else 0.1


def loft(rings):  # closed rings of equal length -> closed mesh with end caps (fans)
    n = len(rings[0])
    V = np.concatenate(rings)
    F = []
    for r in range(len(rings) - 1):
        for i in range(n):
            a, b, c, d = r * n + i, r * n + (i + 1) % n, (r + 1) * n + (i + 1) % n, (r + 1) * n + i
            F += [(a, b, c), (a, c, d)]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, rings[0].mean(0), rings[-1].mean(0)])
    e = (len(rings) - 1) * n
    for i in range(n):
        F += [(c0, (i + 1) % n, i), (c1, e + i, e + (i + 1) % n)]
    return V, np.array(F)


def box(a, b):
    a, b = np.array(a, float), np.array(b, float)
    q = np.array([(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])])
    return loft([np.c_[q, np.full(4, a[2])], np.c_[q, np.full(4, b[2])]])


if src:
    z = np.load(src, allow_pickle=True)
    M = [(z[f"v{i}"], z[f"f{i}"]) for i in range(sum(k.startswith("v") and k[1:].isdigit() for k in z.files))]
    print("meshes", len(M))
else:
    J = json.load(open((PROJ + "ref/ship_points.json")))
    T, B = np.array(J["frames_top_on_rail_port"]), np.array(J["frames_foot_on_deck_port"])
    xs = np.array([-8, -2, 4, 9, 13.8])
    ys = np.array([6.6, 6.4, 5.9, 5.15, 4.15])
    dk = np.vstack([np.c_[xs, ys, 0 * xs], B])
    M = []

    def ring(sc, dxs, z):
        p = dk.copy()
        p[:, 1] *= sc
        p[:, 0] = np.where(p[:, 0] > 13, 13 + (p[:, 0] - 13) * dxs, p[:, 0])
        p[:, 2] = z
        m = p[::-1] * [1, -1, 1]
        return np.vstack([p, m])

    M.append(
        loft(
            [
                ring(0.05, 0.15, -10.5),
                ring(0.42, 0.35, -9.0),
                ring(0.62, 0.55, -6.5),
                ring(0.82, 0.8, -3.0),
                ring(1.02, 1.01, -0.4),
                ring(1.03, 1.02, 0),
            ]
        )
    )
    P = np.vstack([B + [0, 0.02, 0], (B * [1, -1, 1])[::-1]])
    Q = np.vstack([T, (T * [1, -1, 1])[::-1]])
    nrm = lambda C: np.array([0, 0, 0]) + np.c_[np.gradient(C[:, 1]), -np.gradient(C[:, 0])] / np.hypot(np.gradient(C[:, 1]), np.gradient(C[:, 0]))[
        :, None
    ] @ np.array([[1, 0, 0], [0, 1, 0]])
    np_ = nrm(P)
    nq = nrm(Q)
    s = np.sign((np_ * (P - [15, 0, 0])).sum(1)).mean()
    t = 0.12 * np.sign(s)
    R = [np.array([P[i] - t * np_[i] - [0, 0, 0.3], P[i] + t * np_[i] - [0, 0, 0.3], Q[i] + t * nq[i], Q[i] - t * nq[i]]) for i in range(len(P))]
    M.append(loft(R))
    plat = np.array([(-1, 3.9), (8.44, 3.889), (11.362, 1.766), (11.3, -5.2), (8.4, -5.9), (-1, -5.9)])
    M.append(loft([np.c_[plat, np.full(6, -0.2)], np.c_[plat, np.full(6, 0.7)]]))
    M += [
        box((-8, -7, -0.5), (0.55, 7, 9)),
        box((13.2, -1.2, -0.1), (14.9, 1.1, 1.1)),
        box((7.3, -0.55, 0.5), (8.45, 0.5, 1.5)),
        box((8.2, -3.7, 0.5), (10.4, -1.2, 3.3)),
    ] + [
        box((x - 0.18, y - 0.18, -0.1), (x + 0.18, y + 0.18, 0.5))
        for x, y in ((10.87, 3.72), (11.28, 3.21), (19.05, 1.45), (18.6, 1.06), (18.6, -1.04), (19.03, -1.43), (21.4, -0.14), (20.5, -0.13))
    ]
if not src:
    np.savez((HEAVY + "ship/block.npz"), **{f"v{i}": v for i, (v, f) in enumerate(M)}, **{f"f{i}": f for i, (v, f) in enumerate(M)})
o = np.array([-7.5, -8.2, -11.6])
n = [int(v) for v in (np.array([26.6, 8.2, 9.8]) - o) / h]


@wp.kernel
def q(m: wp.uint64, o: wp.vec3, h: float, d: wp.array3d(dtype=float)):
    i, j, k = wp.tid()
    p = o + h * wp.vec3(float(i), float(j), float(k))
    r = wp.mesh_query_point_sign_winding_number(m, p, 60.0)
    if r.result:
        c = wp.mesh_eval_position(m, r.face, r.u, r.v)
        d[i, j, k] = wp.min(d[i, j, k], wp.max(-3.0, r.sign * wp.length(p - c)))


d = wp.full(tuple(n), 3.0, dtype=wp.float32, device=D)
for v, f in M:
    vol = np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
    f = f if vol > 0 else f[:, ::-1]
    m = wp.Mesh(
        points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=D),
        indices=wp.array(f.astype(np.int32).ravel(), dtype=wp.int32, device=D),
        support_winding_number=True,
    )
    wp.launch(q, tuple(n), [m.id, wp.vec3(*o), h, d], device=D)
a = d.numpy()
print("grid", a.shape, "inside m3", (a < 0).sum() * h**3)
np.savez((HEAVY + "ship/sdf.npz") if src else (HEAVY + "ship/sdf_block.npz"), d=(a - (0.06 if src else 0)).astype(np.float16), o=o, h=h)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, g = plt.subplots(1, 3, figsize=(24, 7))
K = lambda ax, v: int(round((v - o[ax]) / h))
g[0].contourf(a[:, K(1, 0)].T, [-9, 0], extent=(o[0], o[0] + h * n[0], o[2], o[2] + h * n[2]))
g[1].contourf(a[:, :, K(2, 0.4)].T, [-9, 0], extent=(o[0], o[0] + h * n[0], o[1], o[1] + h * n[1]))
g[2].contourf(a[K(0, 17)].T, [-9, 0], extent=(o[1], o[1] + h * n[1], o[2], o[2] + h * n[2]))
[x.set_aspect("equal") for x in g]
plt.savefig((PROJ + "qa/sdf.png"), dpi=50)
