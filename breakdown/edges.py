"""Lines of the ship model for the overlay on the original: edges where the surface bends, as segments in ship axes -> heavy/bd/edges.npz   (blender -b ship.blend -P edges.py)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, bmesh, numpy as np

S, G = [], []
want = {
    "BULWARK_RAIL": 0,
    "BULWARK_PLATING": 0,
    "BULWARK_STAYS": 1,
    "BULWARK_STRINGERS": 1,
    "DECK_EDGE": 0,
    "GUNDECK_COAMING": 0,
    "GUNDECK_HOUSE": 0,
    "BOLLARDS": 2,
    "DECK_FITTINGS": 2,
    "GUNDECK_POSTS": 2,
    "DECK_RAILING": 2,
}
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    n = o.name
    k = next((want[w] for w in want if n.startswith(w)), 2 if any(q in n for q in ("WINDLASS", "GUN", "HATCH", "SLAB", "MARK", "LADDER")) else None)
    if k is None or o.hide_render:
        continue
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.dissolve_limit(bm, angle_limit=0.14, verts=bm.verts, edges=bm.edges)
    mw = np.array(o.matrix_world)
    c = 0
    for e in bm.edges:
        try:
            a = e.calc_face_angle() if len(e.link_faces) == 2 else 9.0
        except ValueError:
            a = 9.0
        if a > 0.62 and e.calc_length() > (0.10 if k < 2 else 0.06):
            p, q = [mw[:3, :3] @ np.array(v.co) + mw[:3, 3] for v in e.verts]
            S.append((*p, *q))
            G.append(k)
            c += 1
    bm.free()
    print("EDGES", n, c)
np.savez((HEAVY + "bd/edges.npz"), s=np.array(S, np.float32), g=np.array(G, np.int8))
print("EDGES total", len(S))
