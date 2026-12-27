"""Ship and camera of a frame, numpy only (also for Blender's python). After the great wave the ship's pitch and roll come from the horizon of the clip (shipfix.py); cam(f, False) = the camera of the first solve (window and wiper were tuned with it)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np

mo = np.load((PROJ + "ref/motion.npz"))
G = mo["G"]
Q = mo["q"]
m6 = np.load((PROJ + "ref/motion_v6.npz"))
fx = np.load((PROJ + "ref/camfix.npz"))
import os

_s = PROJ + "ref/shakefix.npz"
SK = dict(np.load(_s)) if os.path.exists(_s) and os.environ.get("NOSHAKE") != "1" else None
FF, FV = fx["f"].astype(float), fx["v"]  # 547-571: turn of the phone measured afterwards (camfix.py)


def _cub(y, f):
    i = int(np.floor(f))
    t = f - i
    j = i - Q[0]
    p = [y[np.clip(j + k, 0, len(y) - 1)] for k in (-1, 0, 1, 2)]
    return p[1] if t == 0 else p[1] + 0.5 * t * (p[2] - p[0] + t * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + t * (3 * (p[1] - p[2]) + p[3] - p[0])))


def ship(f, mo=mo):
    g = [float(_cub(mo[n], f)) for n in ("X", "Y", "Z", "yaw", "pitch", "roll")]
    cy, sy, cp, sp, cr, sr = np.cos(g[3]), np.sin(g[3]), np.cos(g[4]), np.sin(g[4]), np.cos(g[5]), np.sin(g[5])
    return np.array(g[:3]), np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]) @ np.array(
        [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    )


def rv(w):
    t = np.linalg.norm(w)
    k = w / max(t, 1e-12)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def jolt(f, fix=True):
    return (
        np.eye(3) if SK is None else rv(np.array([np.interp(f, SK["f"], SK["v" if fix else "w"][:, j]) for j in range(3)]))
    )  # shake of the phone the first solve had smoothed away (shake.py)


def cam(f, fix=True, raw=False):
    mo = globals()["mo"] if fix else m6
    S, M = ship(f, mo)
    c = np.array([_cub(mo["cam"][:, j], f) for j in range(6)])
    A = rv(c[:3]) @ mo["M0"]
    A = rv(np.array([np.interp(f, FF, FV[:, j]) for j in range(3)])).T @ A if fix else A
    A = A if raw else jolt(f, fix) @ A
    return S + M @ (mo["E0"] + c[3:] - G), A @ M.T, S, M
