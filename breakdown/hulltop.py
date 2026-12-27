import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import bpy, numpy as np

bpy.ops.wm.open_mainfile(filepath=(HEAVY + "ship/ship.blend"))
h = bpy.data.objects["HULL"]
v = np.zeros(len(h.data.vertices) * 3, np.float32)
h.data.vertices.foreach_get("co", v)
v = v.reshape(-1, 3)
X = np.linspace(v[:, 0].min(), v[:, 0].max(), 60)
Y = np.array([np.abs(v[np.abs(v[:, 0] - x) < 0.6][:, 1]).max() for x in X])
Y[-1] = min(Y[-1], 0.15)
aft = np.array([(-57.5, Y[0] * 0.9), (-45, Y[0] * 0.98)])
P = np.vstack([aft, np.c_[X, Y]])
P = np.vstack([P, (P * [1, -1])[::-1]])
np.save((HEAVY + "bd/hull_top.npy"), P)
print("HULL", P.shape, P.min(0), P.max(0))
