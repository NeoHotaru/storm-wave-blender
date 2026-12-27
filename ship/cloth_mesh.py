"""Cloth solver results (quads, npz) -> finished Blender objects: subdivided, with real thickness, hem band and attributes; several states become shape keys. Runs inside Blender, no scipy."""

import bpy, numpy as np
from lib import *


def topo(Q):
    """edges of a quad mesh (triangles are stored as quads with a repeated last corner)"""
    e = np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
    f = np.tile(np.arange(len(Q)), 4)
    ok = e[:, 0] != e[:, 1]
    e, f = e[ok], f[ok]
    k = np.sort(e, 1)
    u, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    return u, inv.ravel(), cnt, f, ok


def catmull(Vs, Q):
    """one Catmull-Clark step for several position sets with the same faces"""
    E, inv, cnt, fe, ok = topo(Q)
    n, m, k = len(Vs[0]), len(E), len(Q)
    four = Q[:, 2] != Q[:, 3]
    bd = cnt == 1
    vb = np.zeros(n, bool)
    vb[E[bd].ravel()] = True
    out = []
    ei = np.full(4 * k, -1)
    ei[ok] = inv
    ei = ei.reshape(4, k).T
    val = np.bincount(E.ravel(), minlength=n)
    fc = np.bincount(np.r_[Q[:, 0], Q[:, 1], Q[:, 2], Q[four, 3]], minlength=n)
    for V in Vs:
        F = np.where(four[:, None], V[Q].mean(1), V[Q[:, :3]].mean(1))
        mid = (V[E[:, 0]] + V[E[:, 1]]) / 2
        s = np.zeros((m, 3))
        np.add.at(s, inv, F[fe])
        P = np.where(bd[:, None], mid, (V[E[:, 0]] + V[E[:, 1]] + s) / (2 + cnt[:, None]))
        fs, es = np.zeros((n, 3)), np.zeros((n, 3))
        [np.add.at(fs, Q[four if j == 3 else slice(None), j], F[four if j == 3 else slice(None)]) for j in range(4)]
        [np.add.at(es, E[:, j], mid) for j in (0, 1)]
        nn = np.maximum(val, 1)[:, None]
        W = (fs / np.maximum(fc, 1)[:, None] + 2 * es / nn + (nn - 3) * V) / nn
        b = np.zeros((n, 3))
        [np.add.at(b, E[bd, j], V[E[bd, 1 - j]]) for j in (0, 1)]
        W[vb] = V[vb] * 0.75 + b[vb] * 0.125
        out.append(np.vstack([W, P, F]))
    a, b, c, d = Q.T
    e0, e1, e2, e3 = ei.T
    f = n + m + np.arange(k)
    q = lambda *z: np.stack(z, 1)
    nq = [q(a, n + e0, f, n + e3)[four], q(b, n + e1, f, n + e0)[four], q(c, n + e2, f, n + e1)[four], q(d, n + e3, f, n + e2)[four]]
    t = ~four
    if t.any():
        nq += [q(a, n + e0, f, n + e3)[t], q(b, n + e1, f, n + e0)[t], q(c, n + e3, f, n + e1)[t]]
    return out, np.vstack(nq)


def vnormals(V, Q):
    f = np.cross(V[Q[:, 2]] - V[Q[:, 0]], V[Q[:, 3]] - V[Q[:, 1]])
    n = np.zeros_like(V)
    [np.add.at(n, Q[:, i], f) for i in range(4)]
    return unit(n)


def relax(V, E, it=1, w=0.25):  # takes solver jitter out, keeps folds (pair of smoothing steps)
    d = np.bincount(E.ravel(), minlength=len(V))[:, None]
    for k in range(it):
        for s in (w, -w * 1.03):
            a = np.zeros_like(V)
            [np.add.at(a, E[:, j], V[E[:, 1 - j]]) for j in (0, 1)]
            V = V + (a / np.maximum(d, 1) - V) * s
    return V


def hem_distance(V, Q, reach=0.08):
    E, inv, cnt, _, _ = topo(Q)
    d = np.full(len(V), 9.0)
    d[E[cnt == 1].ravel()] = 0
    l = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    for _ in range(24):
        np.minimum.at(d, E[:, 0], d[E[:, 1]] + l)
        np.minimum.at(d, E[:, 1], d[E[:, 0]] + l)
    return np.minimum(d, reach)


def sheet(Vs, Q, thick=0.0025, levels=1, hem=0.026, hem_extra=0.0022, smooth=2):
    """states Vs of one cloth -> closed thin shells, wear and hem attributes"""
    E = topo(Q)[0]
    Vs = [relax(V, E, smooth) for V in Vs]
    for _ in range(levels):
        Vs, Q = catmull(Vs, Q)
    E, inv, cnt, fe, ok = topo(Q)
    h = hem_distance(Vs[0], Q)
    t = thick / 2 + hem_extra / 2 * (1 - np.clip((h - hem) / 0.004, 0, 1))
    n = len(h)
    e = np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])[ok]
    b = e[cnt[inv] == 1]
    F = np.vstack([Q, Q[:, ::-1] + n, np.c_[b[:, 1], b[:, 0], b[:, 0] + n, b[:, 1] + n]])
    out = []
    for V in Vs:
        N = vnormals(V, Q)
        out.append(np.vstack([V + N * t[:, None], V - N * t[:, None]]))
    return out, F, np.tile(h, 2)


def to_mesh(name, V, F, attrs):
    tri = F[:, 2] == F[:, 3]
    me = bpy.data.meshes.new(name)
    k = np.where(tri, 3, 4)
    L = F.ravel()[~(np.repeat(tri, 4) & (np.tile(np.arange(4), len(F)) == 3))]
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(L))
    me.loops.foreach_set("vertex_index", L.astype(np.int32))
    me.polygons.add(len(k))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(k)[:-1]].astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(k), bool))
    me.uv_layers.new(name="UVMap")
    for a, v in attrs.items():
        q = me.attributes.new(a, "FLOAT", "POINT")
        q.data.foreach_set("value", np.asarray(v, np.float32))
    me.update(calc_edges=True)
    return me


def keyed(put, name, Vs, F, attrs, mats, coll, root=None, prop="gun_pose", **k):
    """object with the first state as rest shape and the second as shape key driven by SHIP_ROOT[prop]"""
    me = to_mesh(name, Vs[0], F, {"flood": np.zeros(len(Vs[0])), **attrs})
    ob = put(name, me, mats, coll, keep=True, **k)
    if ob and len(Vs) > 1:
        ob.shape_key_add(name="A")
        q = ob.shape_key_add(name="B")
        q.data.foreach_set("co", Vs[1].astype(np.float32).ravel())
        drive(q, "value", root, prop)
    return ob


def drive(owner, path, root, prop, expr="a", index=-1):
    d = owner.driver_add(path, index).driver if index >= 0 else owner.driver_add(path).driver
    v = d.variables.new()
    v.name = "a"
    v.targets[0].id = root
    v.targets[0].data_path = f'["{prop}"]'
    d.expression = expr


def cloth_object(put, name, files, mats, coll, root=None, thick=0.0025, levels=1, **k):
    files = [files] if isinstance(files, str) else files
    q = [np.load(f) for f in files]
    Vs, F, h = sheet([z["V"] for z in q], q[0]["Q"], thick, levels)
    return keyed(put, name, Vs, F, {"hem": h, "wear": np.clip(1 - h / 0.035, 0, 1) * 0.5}, mats, coll, root, **k)
