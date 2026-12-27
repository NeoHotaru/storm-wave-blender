"""Rest of the ship for the view from outside (breakdown film only): hull aft of the modelled part, superstructure, mast, as plain grey blocks. Called inside Blender: ship_full.add(root, material, glass)"""

import bpy, numpy as np


def mesh(name, V, F, mat, root, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F])
    me.materials.append(mat)
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.parent = root
    bpy.context.scene.collection.objects.link(ob)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return ob


def box(name, x0, x1, y0, y1, z0, z1, mat, root, top=(0, 0, 0), bev=0.10):  # top = (front set back, sides in, back in)
    a, b, c = top
    V = [
        (x0, y0, z0),
        (x1, y0, z0),
        (x1, y1, z0),
        (x0, y1, z0),
        (x0 + c, y0 + b, z1),
        (x1 - a, y0 + b, z1),
        (x1 - a, y1 - b, z1),
        (x0 + c, y1 - b, z1),
    ]
    ob = mesh(name, V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat, root)
    if bev:
        m = ob.modifiers.new("bev", "BEVEL")
        m.width = bev
        m.segments = 2
        m.limit_method = "ANGLE"
    return ob


def tube(name, p, q, r, mat, root, n=12, r2=None):
    p, q = np.array(p, float), np.array(q, float)
    d = q - p
    L = np.linalg.norm(d)
    d /= L
    a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
    V = np.vstack([p + c * r, q + c * (r if r2 is None else r2)])
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    return mesh(name, V, F, mat, root, True)


def add(root, mat, glass, hullmat=None):
    hu = bpy.data.objects["HULL"]
    v = np.zeros(len(hu.data.vertices) * 3, np.float32)
    hu.data.vertices.foreach_get("co", v)
    v = v.reshape(-1, 3)
    x0 = float(v[:, 0].min())
    k = (v[:, 0] < x0 + 0.03) & (v[:, 1] > -0.01)
    q = v[k][np.argsort(-v[k][:, 2])]
    zs = np.r_[np.linspace(0, -9.0, 16), -9.5, -9.9, -10.2, -10.499, -10.5]
    ys = np.interp(-zs, -q[:, 2], q[:, 1])
    ys[-1] = 0.0
    ys[-2] = 2.88
    X = np.r_[np.linspace(-57.5, -40, 9), np.linspace(-37, x0 + 0.01, 9)]
    V, S = [], []
    for x in X:
        u = np.clip((-40 - x) / 17.5, 0, 1)
        z = np.where(zs < -5.2, -5.2 + (zs + 5.2) * (1 - 0.92 * u**1.5), zs)
        y = ys * (1 - 0.10 * u**2)
        S.append(len(V))
        V += [(x, yy, zz) for yy, zz in zip(y, z)] + [(x, -yy, zz) for yy, zz in zip(y[::-1][1:], z[::-1][1:])]
    m = len(zs) * 2 - 1
    F = [(S[i] + j, S[i] + j + 1, S[i + 1] + j + 1, S[i + 1] + j) for i in range(len(X) - 1) for j in range(m - 1)] + [tuple(range(S[0], S[0] + m))]
    F += [(S[i], S[i + 1], S[i + 1] + m - 1, S[i] + m - 1) for i in range(len(X) - 1)]
    mesh("AFT_HULL", V, F, hullmat or mat, root, True)
    o = [
        box("HOUSE1", -27, -0.55, -5.5, 5.5, 0, 5.4, mat, root, (0, 0.25, 0.3)),
        box("BRIDGE", -13.5, -0.35, -5.95, 5.95, 5.4, 8.3, mat, root, (0.55, 0.30, 0.5)),
        box("BRIDGE_TOP", -13.8, -0.05, -6.15, 6.15, 8.3, 8.55, mat, root, (0, 0, 0)),
        box("HOUSE2", -26, -13.4, -4.6, 4.6, 5.4, 7.6, mat, root, (0, 0.3, 0.3)),
        box("DIRECTOR", -8.4, -5.8, -1.3, 1.3, 8.55, 10.9, mat, root, (0.5, 0.35, 0.3)),
        box("FUNNEL", -35.5, -28.5, -2.5, 2.5, 0, 9.6, mat, root, (1.4, 0.55, 0.5)),
        box("HANGAR", -46, -36.5, -4.6, 4.6, 0, 4.9, mat, root, (0.3, 0.3, 0.1)),
        box("BOAT", -24.5, -18, 5.3, 6.6, 2.4, 3.5, mat, root, (0.4, 0.2, 0.3)),
        box("BOAT_S", -24.5, -18, -6.6, -5.3, 2.4, 3.5, mat, root, (0.4, 0.2, 0.3)),
    ]
    for i in range(9):
        y0 = -5.25 + i * 1.19
        box(f"WIN{i}", -0.62, -0.30, y0, y0 + 1.0, 6.35, 7.55, glass, root, (0.30, 0.02, 0), 0)
    for s in (1, -1):
        [
            box(f"WINS{s}{i}", -3.0 - i * 1.6, -1.8 - i * 1.6, min(s * 5.80, s * 5.97), max(s * 5.80, s * 5.97), 6.35, 7.5, glass, root, (0, 0, 0), 0)
            for i in range(5)
        ]
    for a, b in (((-15, 1.6, 7.6), (-14.2, 0.2, 21.5)), ((-15, -1.6, 7.6), (-14.2, -0.2, 21.5)), ((-12.2, 0, 8.5), (-13.9, 0, 21.5))):
        tube("LEG", a, b, 0.17, mat, root, r2=0.09)
    for z, h in ((11.5, 1.35), (14.5, 1.05), (17.5, 0.72)):
        tube("BR", (-14.7, h, z), (-14.7, -h, z), 0.06, mat, root)
        tube("BR2", (-14.7, h, z), (-12.9, 0, z), 0.06, mat, root)
        tube("BR3", (-14.7, -h, z), (-12.9, 0, z), 0.06, mat, root)
    tube("YARD", (-14.2, 3.6, 18.6), (-14.2, -3.6, 18.6), 0.06, mat, root)
    tube("POLE", (-14.1, 0, 21.4), (-14.1, 0, 25.5), 0.05, mat, root)
    box("RADAR", -14.6, -13.6, -1.7, 1.7, 15.6, 16.1, mat, root, (0.2, 0.1, 0.2))
    tube("PLAT", (-13.9, 0, 15.1), (-13.9, 0, 15.5), 1.2, mat, root, 20)
    return o
