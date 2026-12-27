"""Small mesh kit for build.py: solids as numpy arrays, collected in Geo, turned into finished Blender meshes (bevel + weighted normals applied, attributes flood / wear)."""

import bpy, numpy as np, math
from mathutils.geometry import delaunay_2d_cdt, tessellate_polygon
from mathutils import Vector

A = lambda *q: np.array(q, float)
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Geo:
    """list of closed parts; every part: verts, faces (arrays of 3 or 4 or lists), material slot, wear 0..1, uv per vertex or None"""

    def __init__(s):
        s.V, s.F, s.M, s.W, s.U, s.n = [], [], [], [], [], 0

    def add(s, V, F, mat=0, wear=0.0, uv=None):
        V = np.asarray(V, float)
        F = [F] if isinstance(F, np.ndarray) else F
        for f in F:
            if isinstance(f, np.ndarray):
                s.F.append(f + s.n)
                s.M.append(np.full(len(f), mat))
            else:
                s.F.append(np.array([f]) + s.n)
                s.M.append(np.array([mat]))
        s.V.append(V)
        s.W.append(np.broadcast_to(np.asarray(wear, float), (len(V),)).copy())
        s.U.append(np.zeros((len(V), 2)) if uv is None else np.asarray(uv, float))
        s.n += len(V)
        return s

    def join(s, g, T=None, mirror=False):  # copy of another Geo, optionally moved by a function
        V = np.vstack(g.V)
        V = T(V) if T is not None else V
        for f, m in zip(g.F, g.M):
            s.F.append((f[:, ::-1] if mirror else f) + s.n)
            s.M.append(m)
        s.V.append(V)
        s.W.append(np.concatenate(g.W))
        s.U.append(np.vstack(g.U))
        s.n += len(V)
        return s

    def mirrored(s):
        return Geo().join(s, lambda v: v * [1, -1, 1], True)

    # --- solids
    def box(s, c, size, R=None, **k):
        h = np.array(size, float) / 2
        V = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * h
        V = V @ np.asarray(R, float) if R is not None else V  # rows of R = box axes
        return s.add(V + c, np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]), **k)

    def lathe(s, prof, o, d, n=32, x=None, **k):  # prof: (r, h) from bottom axis point to top axis point, closed by the axis
        d = unit(d)
        x = unit(np.cross(d, A(0, 0, 1) if abs(d[2]) < 0.9 else A(1, 0, 0))) if x is None else x
        y = np.cross(d, x)
        a = np.arange(n) * 2 * np.pi / n
        p = [q for q in prof if q[0] > 1e-9]
        r, h = np.array(p).T
        V = (np.asarray(o, float) + d * h[:, None, None] + (np.cos(a)[None, :, None] * x + np.sin(a)[None, :, None] * y) * r[:, None, None]).reshape(
            -1, 3
        )
        m = len(p)
        i = np.arange(n)
        j = (i + 1) % n
        F = [np.vstack([np.c_[q * n + i, q * n + j, (q + 1) * n + j, (q + 1) * n + i] for q in range(m - 1)])] if m > 1 else []
        F += [list(i[::-1]), list((m - 1) * n + i)]
        return s.add(V, F, **k)

    def cyl(s, a, b, r, r1=None, n=24, **k):
        a, b = np.asarray(a, float), np.asarray(b, float)
        return s.lathe([(r, 0), (r if r1 is None else r1, np.linalg.norm(b - a))], a, b - a, n, **k)

    def tube(s, P, r, n=10, closed=False, uv=True, up=None, **k):  # round bar along a path; r number or array; uv = (turns, length)
        P = np.asarray(P, float)
        m = len(P)
        t = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)
        t = unit(t)
        x = np.zeros((m, 3))
        q = np.cross(t[0], A(0, 0, 1) if abs(t[0][2]) < 0.9 else A(1, 0, 0)) if up is None else np.asarray(up, float)
        x[0] = unit(q - t[0] * (q @ t[0]))
        for i in range(1, m):
            q = x[i - 1] - t[i] * (x[i - 1] @ t[i])
            x[i] = unit(q)
        if closed:
            ang = math.atan2(np.cross(x[-1], x[0]) @ t[0], x[-1] @ x[0])
            w = np.linspace(0, ang, m)[:, None]
            x = x * np.cos(w) + np.cross(t, x) * np.sin(w)
        y = np.cross(t, x)
        a = np.arange(n) * 2 * np.pi / n
        R = np.broadcast_to(np.asarray(r, float), (m,))
        V = (P[:, None] + (np.cos(a)[None, :, None] * x[:, None] + np.sin(a)[None, :, None] * y[:, None]) * R[:, None, None]).reshape(-1, 3)
        i = np.arange(n)
        j = (i + 1) % n
        M = m if closed else m - 1
        F = [np.vstack([np.c_[q * n + i, q * n + j, (q + 1) % m * n + j, (q + 1) % m * n + i] for q in range(M)])]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        U = np.c_[np.tile(a / (2 * np.pi), m), np.repeat(L, n)]
        if not closed:
            F += [list(i[::-1]), list((m - 1) * n + i)]
        return s.add(V, F, uv=U, **k)

    def sweep(s, P, X, Y, prof, caps=True, **k):  # closed 2D profile (ccw seen against the path) carried along P with axes X, Y
        P, X, Y = (np.asarray(q, float) for q in (P, X, Y))
        p = np.asarray(prof, float)
        n, m = len(p), len(P)
        V = (P[:, None] + X[:, None] * p[None, :, :1] + Y[:, None] * p[None, :, 1:]).reshape(-1, 3)
        i = np.arange(n)
        j = (i + 1) % n
        F = [np.vstack([np.c_[q * n + i, q * n + j, (q + 1) * n + j, (q + 1) * n + i] for q in range(m - 1)])]
        if caps:
            F += [list(i[::-1]), list((m - 1) * n + i)]
        if np.einsum("ij,ij->", np.cross(np.gradient(P, axis=0), X), Y) * poly_area(p) > 0:
            pass
        else:
            F = [f[:, ::-1] if isinstance(f, np.ndarray) else f[::-1] for f in F]
        return s.add(V, F, **k)

    def plate(s, loops, t, o, ex, ey, **k):  # flat plate: outline + holes in 2D, thickness t along ex x ey, centred
        o, ex, ey = (np.asarray(q, float) for q in (o, ex, ey))
        ez = np.cross(ex, ey)
        L = [np.asarray(q, float) for q in loops]
        L = [q if (poly_area(q) > 0) == (i == 0) else q[::-1] for i, q in enumerate(L)]
        T = np.array(tessellate_polygon([[Vector((a, b, 0)) for a, b in q] for q in L]))
        p = np.vstack(L)
        n = len(p)
        e1, e2 = p[T[:, 1]] - p[T[:, 0]], p[T[:, 2]] - p[T[:, 0]]
        T = np.where((e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 0)[:, None], T, T[:, ::-1])
        B = o + ex * p[:, :1] + ey * p[:, 1:]
        V = np.vstack([B - ez * t / 2, B + ez * t / 2])
        F = [T[:, ::-1], T + n]
        b = 0
        for q in L:
            i = b + np.arange(len(q))
            j = np.roll(i, -1)
            F.append(np.c_[i, j, j + n, i + n])
            b += len(q)
        return s.add(V, F, **k)

    def bolts(s, C, d, r=0.012, h=0.010, **k):  # hexagon heads
        for c in C:
            s.lathe([(r, 0), (r, h * 0.8), (r * 0.8, h)], c, d, 6, **k)
        return s

    # --- to Blender
    def outward(s):
        """closed parts that are wound inside out get turned"""
        V = np.vstack(s.V)
        t = [np.stack([np.repeat(f[:, 0], f.shape[1] - 2), f[:, 1:-1].ravel(), f[:, 2:].ravel()], 1) for f in s.F]
        T = np.vstack(t)
        p = np.arange(len(V))
        while True:
            m = p[T].min(1)
            q = p.copy()
            [np.minimum.at(q, T[:, k], m) for k in range(3)]
            q = q[q]
            if (q == p).all():
                break
            p = q
        e = np.vstack([np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2) for f in s.F])
        u, c = np.unique(np.sort(e, 1), axis=0, return_counts=True)
        op = np.zeros(len(V), bool)
        op[p[u[c != 2][:, 0]]] = True
        o = V[T[:, 0]]
        vol = np.bincount(p[T[:, 0]], np.einsum("ij,ij->i", o, np.cross(V[T[:, 1]], V[T[:, 2]])) / 6, len(V))
        inv = (vol < -1e-10) & ~op
        s.F = [np.where(inv[p[f[:, :1]]], f[:, ::-1], f) for f in s.F]

    def mesh(s, name):
        s.outward()
        V = np.vstack(s.V)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        k = np.concatenate([np.full(len(f), f.shape[1]) for f in s.F])
        L = np.concatenate([f.ravel() for f in s.F])
        st = np.r_[0, np.cumsum(k)[:-1]]
        me.loops.add(len(L))
        me.loops.foreach_set("vertex_index", L.astype(np.int32))
        me.polygons.add(len(k))
        me.polygons.foreach_set("loop_start", st.astype(np.int32))
        me.polygons.foreach_set("material_index", np.concatenate(s.M).astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(k), bool))
        u = me.uv_layers.new(name="UVMap")
        u.data.foreach_set("uv", np.vstack(s.U)[L].astype(np.float32).ravel())
        a = me.attributes.new("wear", "FLOAT", "POINT")
        a.data.foreach_set("value", np.concatenate(s.W).astype(np.float32))
        me.update(calc_edges=True)
        me.validate()
        return me


def poly_area(p):
    x, y = np.asarray(p, float).T
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def rrect(w, h, r, n=5, c=(0, 0)):  # rounded rectangle outline, ccw
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6)
    o = []
    for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        a = np.radians(np.linspace(a0, a0 + 90, n + 1))
        o.append(np.c_[sx * (w / 2 - r) + r * np.cos(a), sy * (h / 2 - r) + r * np.sin(a)])
    return np.vstack(o) + c


def circle(r, n=24, c=(0, 0), ry=None):
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[r * np.cos(a), (r if ry is None else ry) * np.sin(a)] + c


def arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def resample(P, step=None, n=None):
    P = np.asarray(P, float)
    L = arclen(P)
    s = np.linspace(0, L[-1], n or max(2, int(L[-1] / step) + 1))
    return np.stack([np.interp(s, L, P[:, i]) for i in range(P.shape[1])], 1)


def smooth_path(P, step=0.03):  # Catmull-Rom through the points
    P = np.asarray(P, float)
    q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    o = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        a, b, c, d = q[i - 1 : i + 3]
        o.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return resample(np.vstack(o + [P[-1:]]), step)


def sag(a, b, d, n=24):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    return a + (b - a) * t - A(0, 0, 1) * (4 * d * t * (1 - t))


def noise1(x, seed=0, oct=3):
    r = np.random.default_rng(seed)
    o = np.zeros(len(x))
    for i in range(oct):
        f = 2.0**i
        o += np.interp(np.asarray(x) * f + r.uniform(0, 50), np.arange(4096), r.normal(size=4096)) / f
    return o


def finish(ob, bevel=0.0, seg=2, angle=35, weighted=True, sharp=40, edge_slot=None):
    """apply bevel + weighted normals, add the flood attribute; the object keeps a plain mesh"""
    me = ob.data
    if bevel > 0:
        m = ob.modifiers.new("b", "BEVEL")
        m.width = bevel
        m.segments = seg
        m.limit_method = "ANGLE"
        m.angle_limit = math.radians(angle)
        m.use_clamp_overlap = True
        m.miter_outer = "MITER_ARC"
        m.harden_normals = False
    mark_sharp(me, sharp)
    if weighted:
        w = ob.modifiers.new("w", "WEIGHTED_NORMAL")
        w.keep_sharp = True
        w.weight = 100
    if ob.modifiers:
        d = bpy.context.evaluated_depsgraph_get()
        n = bpy.data.meshes.new_from_object(ob.evaluated_get(d), preserve_all_data_layers=True, depsgraph=d)
        ob.modifiers.clear()
        ob.data = n
        nm = me.name
        bpy.data.meshes.remove(me)
        n.name = nm
        me = n
    if "flood" not in me.attributes:
        me.attributes.new("flood", "FLOAT", "POINT")
    return ob


def mark_sharp(me, deg):
    """edges with a bigger angle than deg get a hard normal"""
    ne = len(me.edges)
    npol = len(me.polygons)
    N = np.empty(npol * 3, np.float32)
    me.polygons.foreach_get("normal", N)
    N = N.reshape(-1, 3)
    le = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("edge_index", le)
    lt = np.empty(npol, np.int32)
    me.polygons.foreach_get("loop_total", lt)
    lp = np.repeat(np.arange(npol), lt)
    o = np.argsort(le, kind="stable")
    e, p = le[o], lp[o]
    first = np.r_[True, e[1:] != e[:-1]]
    i = np.flatnonzero(first)
    cnt = np.diff(np.r_[i, len(e)])
    S = np.ones(ne, bool)
    two = cnt == 2
    a, b = p[i[two]], p[i[two] + 1]
    S[e[i[two]]] = (N[a] * N[b]).sum(1) < math.cos(math.radians(deg))
    at = me.attributes.get("sharp_edge") or me.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
    at.data.foreach_set("value", S)


def inside(poly, P):  # even-odd test, vectorised
    p = np.asarray(poly, float)
    q = np.roll(p, -1, 0)
    P = np.asarray(P, float)
    r = np.zeros(len(P), bool)
    for a, b in zip(p, q):
        if a[1] != b[1]:
            c = (a[1] > P[:, 1]) != (b[1] > P[:, 1])
            r ^= c & (P[:, 0] < (b[0] - a[0]) * (P[:, 1] - a[1]) / (b[1] - a[1]) + a[0])
    return r


def near(B, P, d):  # is any point of B closer than d
    from mathutils.kdtree import KDTree

    k = KDTree(len(B))
    [k.insert((b[0], b[1], 0), i) for i, b in enumerate(B)]
    k.balance()
    return np.array([k.find((p[0], p[1], 0))[2] < d for p in P])


def cdt_sheet(outer, holes, grid, margin):  # flat region with holes -> triangles through all given grid points (2D)
    B = [np.asarray(outer, float)] + [np.asarray(h, float) for h in holes]
    g = np.asarray(grid, float)
    g = g[inside(outer, g)]
    g = g[~near(np.vstack(B), g, margin)]
    for h in holes:
        g = g[~inside(h, g)]
    P = np.vstack(B + [g])
    E = []
    b = 0
    for q in B:
        i = b + np.arange(len(q))
        E += np.c_[i, np.roll(i, -1)].tolist()
        b += len(q)
    v, _, f, *_ = delaunay_2d_cdt([Vector(p) for p in P], E, [], 0, 1e-7)
    v = np.array([tuple(q) for q in v])
    T = np.array([q for q in f if len(q) == 3])
    c = v[T].mean(1)
    ok = inside(outer, c)
    for h in holes:
        ok &= ~inside(h, c)
    T = T[ok]
    e1, e2 = v[T[:, 1]] - v[T[:, 0]], v[T[:, 2]] - v[T[:, 0]]
    s = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    T = np.where((s > 0)[:, None], T, T[:, ::-1])
    return v, T


def shell(V2, T, f_in, f_out):  # 2D triangles -> closed thin shell between two mapped surfaces
    a, b = f_in(V2), f_out(V2)
    n = len(V2)
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    k = np.sort(E, 1)
    _, idx, cnt = np.unique(k, axis=0, return_index=True, return_counts=True)
    e = E[idx[cnt == 1]]
    return np.vstack([a, b]), [T[:, ::-1], T + n, np.c_[e[:, 0], e[:, 1], e[:, 1] + n, e[:, 0] + n]]
