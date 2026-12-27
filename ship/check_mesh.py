"""Mesh check of the ship: closed parts turned inside out, surfaces that lie on top of each other and could flicker, parts that touch nothing.
blender -b ship.blend -P check_mesh.py -- [group ...]      (groups below; every group takes well under a minute)
A flicker place counts only if it can be seen: same direction, closer than 0.4 mm, different paint or wear, and free air in front of it."""

import bpy, sys, numpy as np, time
from mathutils import Vector
from mathutils.bvhtree import BVHTree

t0 = time.time()
arg = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
GR = dict(
    bow=[
        "BULWARK_PLATING",
        "BULWARK_STRINGERS",
        "BULWARK_STAYS",
        "BULWARK_RAIL",
        "FAIRLEAD_CENTRE",
        "FAIRLEAD_PORT",
        "FAIRLEAD_STBD",
        "DECK_EDGE",
        "DECK",
    ],
    deck=["DECK", "DECK_RAILING", "BOLLARDS", "SCUTTLE", "DECK_FITTINGS", "MOORING_ROPE", "PORT_VENT", "CHAIN_STOPPER"],
    winch=[
        "WINDLASS",
        "WINDLASS_CASING",
        "WINDLASS_GUARD",
        "WINDLASS_BRACKET",
        "WINDLASS_STBD",
        "WINDLASS_WIRE_PORT",
        "WINDLASS_ROPE_STBD",
        "DRUM_HOSE",
        "DECK",
    ],
    house=[
        "GUNDECK_HOUSE",
        "GUNDECK_FLOOR",
        "GUNDECK_COAMING",
        "GUNDECK_POSTS",
        "HATCH",
        "LADDERS",
        "GUN_SLAB",
        "GUN_HOSES",
        "GUNDECK_WIRES",
        "DECK",
    ],
    canvas=["CANVAS_DRUM", "CANVAS_ROLL", "CANVAS_DRAPE", "CANVAS_SHEET", "ROPE_COILS", "WINDLASS", "WINDLASS_CASING", "DECK"],
    gun=[
        "GUN_LASHINGS",
        "GUN_EYELETS",
        "GUN_FLAP_1",
        "GUN_FLAP_2",
        "GUN_FLAP_EYELET",
        "GUN_BARREL",
        "GUN_MUFF",
        "GUN_COVER_HOOD",
        "GUN_COVER_LOW",
        "GUN_SLAB",
    ],
)


def tri(ob):
    me = ob.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    T = np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", T)
    P = np.empty(n, np.int32)
    me.loop_triangles.foreach_get("polygon_index", P)
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    M = np.array(ob.matrix_world, np.float64)
    V = V.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    w = np.zeros(len(V), np.float32)
    a = me.attributes.get("wear")
    a and a.data.foreach_get("value", w)
    return V, T.reshape(-1, 3), mi[P], w


def islands(T, n):
    p = np.arange(n)
    while True:
        m = p[T].min(1)
        q = p.copy()
        [np.minimum.at(q, T[:, k], m) for k in range(3)]
        q = q[q]
        if (q == p).all():
            return p
        p = q


for g in arg or list(GR):
    obs = [bpy.data.objects[n] for n in GR[g] if n in bpy.data.objects]
    V, T, O, Mt, W = [], [], [], [], []
    b = 0
    bad = []
    for i, o in enumerate(obs):
        v, t, m, w = tri(o)
        isl = islands(t, len(v))
        e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        op = np.zeros(len(v), bool)
        np.logical_or.at(op, isl[u[c != 2][:, 0]], True)
        vol = np.bincount(isl[t[:, 0]], np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) / 6, len(v))
        root = np.unique(isl[t[:, 0]])
        inv = [r for r in root if not op[r] and vol[r] < -1e-9]
        if inv:
            bad.append((o.name, len(inv), [v[isl == r].mean(0).round(2).tolist() for r in inv[:3]]))
        V.append(v)
        T.append(t + b)
        O.append(np.full(len(t), i))
        Mt.append([o.data.materials[k].name if k < len(o.data.materials) else "-" for k in m])
        W.append(w)
        b += len(v)
    V, T, O, W = np.vstack(V), np.vstack(T), np.concatenate(O), np.concatenate(W)
    Mt = np.concatenate(Mt)
    N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    A2 = np.linalg.norm(N, axis=1)
    N /= np.maximum(A2, 1e-12)[:, None]
    C = V[T].mean(1)
    isl = islands(T, len(V))[T[:, 0]]
    vl = [Vector(p) for p in V.tolist()]
    tree = BVHTree.FromPolygons(vl, T.tolist(), epsilon=0.0005)
    pr = np.array(tree.overlap(tree))
    pr = pr[pr[:, 0] < pr[:, 1]]
    a, c = pr.T
    k = (isl[a] != isl[c]) & ((N[a] * N[c]).sum(1) > 0.9995) & (np.abs(((C[c] - C[a]) * N[a]).sum(1)) < 0.0004) & (A2[a] > 1e-7) & (A2[c] > 1e-7)
    a, c = a[k], c[k]
    keep = []
    for i, j in zip(a, c):  # real overlap: the middle of the smaller one lies inside the bigger one
        s, l = (i, j) if A2[i] < A2[j] else (j, i)
        q = V[T[l]]
        p = C[s]
        h = [np.cross(q[(m + 1) % 3] - q[m], p - q[m]) @ N[l] for m in range(3)]
        if min(h) < 0:
            continue
        wa, wb = W[T[i]].mean(), W[T[j]].mean()
        if Mt[i] == Mt[j] and abs(wa - wb) < 0.12:
            continue
        n = Vector(N[s])
        hit = tree.ray_cast(Vector(p) + n * 0.0015, n, 0.02)
        if hit[0] is None:
            keep.append((s, l))
    print(f"MESH {g:7s} tris {len(T):7d}  inside out: {bad if bad else 'none'}")
    if keep:
        key = {}
        for s, l in keep:
            key.setdefault((obs[O[s]].name, obs[O[l]].name, Mt[s], Mt[l]), []).append(C[s])
        for q, p in sorted(key.items(), key=lambda z: -len(z[1]))[:14]:
            p = np.array(p)
            print(f"MESH      flicker {len(p):4d} x {q}  e.g. {p[0].round(3).tolist()} .. {p[-1].round(3).tolist()}")
    else:
        print("MESH      no visible flicker places")
    r = np.unique(isl)
    lo = np.stack([np.full(len(V), 9e9)] * 3, 1)
    hi = -lo.copy()
    [np.minimum.at(lo, np.repeat(isl, 3), V[T.ravel()]), np.maximum.at(hi, np.repeat(isl, 3), V[T.ravel()])]
    alone = []
    if len(r) < 4000:  # a part floats if nothing of another part comes closer than 6 mm to its box corners, its middle points or its vertices
        idx = {q: np.flatnonzero(isl == q) for q in r}
        ov = set(isl[pr[:, 0]][isl[pr[:, 0]] != isl[pr[:, 1]]]) | set(isl[pr[:, 1]][isl[pr[:, 0]] != isl[pr[:, 1]]])
        for q in r:
            if q in ov:
                continue
            f = idx[q]
            pts = np.unique(T[f].ravel())
            pts = pts[:: max(1, len(pts) // 400)]
            ok = False
            for p in pts:
                for co, no, fi, d in tree.find_nearest_range(vl[p], 0.006):
                    if isl[fi] != q:
                        ok = True
                        break
                if ok:
                    break
            if not ok:
                alone.append((obs[O[f[0]]].name, V[T[f]].reshape(-1, 3).mean(0).round(2).tolist(), len(f)))
    print("MESH      touching nothing:", alone[:12] if alone else "none", f"({len(r)} parts, {time.time() - t0:.0f} s)")
