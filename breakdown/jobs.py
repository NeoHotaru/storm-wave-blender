"""Camera of the breakdown film for the pictures from outside: from the place of the phone (frame 498, time stands still) out to port while a cut runs through the sea, then the same place while the wave comes in. -> heavy/bd/jobs_fly.json, jobs_side.json"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, json, numpy as np

sys.path[:0] = [(PROJ + "breakdown"), (PROJ + "src")]
import seacam, clock as K
from clock import soft, ease
from scipy.spatial.transform import Rotation as Rt, Slerp

B = HEAVY + "bd/"
KN = 46
f = K.FZ
eye, A, S, M = seacam.cam(f)
sxm = float(np.mean([seacam.ship(g)[0][0] for g in range(max(f - 45, 0), f + 46, 5)]))
LENS0, LENS1 = 506.6 / 626 * 36, 38.0


def look(p, q):
    d = np.asarray(q, float) - p
    d /= np.linalg.norm(d)
    r = np.cross(d, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return np.stack([r, np.cross(d, r), d])  # rows right, down, forward


P0, R0 = np.array(eye, float), np.array(A, float)
ys = float(S[1])
P3 = np.array([sxm + 33.0, ys + 86.0, 7.0])
R3 = look(P3, [sxm + 31.0, ys, 0.5])
sl = Slerp([0, 1], Rt.from_matrix(np.stack([R0.T, R3.T])))
P1, P2 = P0 + np.array([10.0, 9.0, 3.4]), P3 + np.array([-7.0, -30.0, 6.5])
n = int(round((K.S["side"] - K.S["fly"]) * 30))
J = []
bez = lambda u: (1 - u) ** 3 * P0 + 3 * u * (1 - u) ** 2 * P1 + 3 * u**2 * (1 - u) * P2 + u**3 * P3
for i in range(n):
    t = i / 30
    u = float(ease((t - 0.25) / (n / 30 - 0.35)))
    w = float(ease((t - 0.30) / (n / 30 - 0.75)))
    k = float(soft((t - 0.75) / 1.75))
    J.append(
        dict(
            f=f,
            mesh=f"{B}m_knife/{int(round(k * (KN - 1))):04d}.npz",
            out=f"{B}fly/{i:04d}.png",
            eye=bez(u).tolist(),
            R=sl(w).as_matrix().T.tolist(),
            lens=float(LENS0 + (LENS1 - LENS0) * w),
        )
    )
json.dump(J, open(B + "jobs_fly.json", "w"))
json.dump(
    [dict(f=g, mesh=f"{B}m_cut/{g:04d}.npz", out=f"{B}side/{g:04d}.png", eye=P3.tolist(), R=R3.tolist(), lens=LENS1) for g in range(498, 572)],
    open(B + "jobs_side.json", "w"),
)
print(n, "fly pictures,", KN, "cuts; camera", P0.round(1), "->", P3.round(1))
