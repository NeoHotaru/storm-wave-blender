"""Even quad meshes for the cloth solver (QuadriFlow).  blender -b --factory-startup -P cover_quads.py -- [low|hood] [edge length in m]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, sys, time, numpy as np

R = PROJ + "ship/ref/"
a = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
e = float(a[1]) if len(a) > 1 else 0.017


def edit(*ops):
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    [f() for f in ops]
    bpy.ops.object.mode_set(mode="OBJECT")


def arrays(me):
    v = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", v)
    Q = [tuple(p.vertices) for p in me.polygons]
    return v.reshape(-1, 3).astype(float), np.array([p if len(p) == 4 else (*p, p[2]) for p in Q if len(p) in (3, 4)], np.int64)


for k in a[:1] or ("low", "hood"):
    t = time.time()
    q = np.load(R + f"cover_bag_{k}.npz")
    V, F = q["V"], q["F"]
    best = None
    for merge, seed in (
        ((0.0002, 5), (0.0002, 1), (0.0005, 1), (0, 7)) if k == "low" else ((0.0005, 1), (0.0002, 1), (0.00002, 1), (0, 7))
    ):  # best known first; stops at the first good one
        me = bpy.data.meshes.new(k)
        me.from_pydata(V.tolist(), [], F.tolist())
        me.validate()
        ob = bpy.data.objects.new(k, me)
        bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        [o.select_set(o is ob) for o in bpy.context.scene.objects]
        edit(*([lambda: bpy.ops.mesh.remove_doubles(threshold=merge)] if merge else []), lambda: bpy.ops.mesh.vertices_smooth(factor=0.4, repeat=2))
        area = sum(p.area for p in me.polygons)
        r = bpy.ops.object.quadriflow_remesh(
            mode="FACES", target_faces=int(area / e**2), use_preserve_boundary=True, use_preserve_sharp=False, use_mesh_symmetry=False, seed=seed
        )
        v, Q = arrays(ob.data)
        if "FINISHED" not in r or (Q[:, 2] == Q[:, 3]).mean() > 0.02:
            print(k, "merge", merge, "seed", seed, r)
            continue
        edit(lambda: bpy.ops.mesh.vertices_smooth(factor=0.5, repeat=5))
        v, Q = arrays(ob.data)
        l = np.concatenate([np.linalg.norm(v[Q[:, i]] - v[Q[:, (i + 1) % 4]], axis=1) for i in range(4)])
        b = l.min() / np.median(l)
        print(
            k,
            "merge",
            merge,
            "seed",
            seed,
            "verts",
            len(v),
            "quads",
            len(Q),
            "shortest / median edge",
            round(b, 3),
            round(time.time() - t, 1),
            "s",
            flush=True,
        )
        if best is None or b > best[0]:
            best = (b, v, Q)
        if b > 0.03:
            break
    np.savez(R + f"cover_quads_{k}.npz", V=best[1], Q=best[2])
    print(k, "saved, area", round(area, 2), "verts", len(best[1]))
