"""Quick shaded pictures of the simulated covers beside the original.  python cover_view.py out.jpg A|B [key0|sides]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os

sys.dont_write_bytecode = True
sys.path.insert(0, (PROJ + "ship"))
import cv2, numpy as np, numba as nb, pick, compare as C

R = PROJ + "ship/ref/"


@nb.njit(cache=True, fastmath=True)
def raster(P, N, T, w, h):
    Z = np.full((h, w), 1e9)
    I = np.zeros((h, w, 3))
    for t in range(len(T)):
        a, b, c = T[t]
        x0, y0, x1, y1, x2, y2 = P[a, 0], P[a, 1], P[b, 0], P[b, 1], P[c, 0], P[c, 1]
        ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(ar) < 1e-9:
            continue
        for j in range(max(int(np.ceil(min(y0, y1, y2))), 0), min(int(max(y0, y1, y2)), h - 1) + 1):
            for i in range(max(int(np.ceil(min(x0, x1, x2))), 0), min(int(max(x0, x1, x2)), w - 1) + 1):
                u = ((x1 - i) * (y2 - j) - (x2 - i) * (y1 - j)) / ar
                v = ((x2 - i) * (y0 - j) - (x0 - i) * (y2 - j)) / ar
                q = 1 - u - v
                if u < -1e-6 or v < -1e-6 or q < -1e-6:
                    continue
                z = 1 / (u / P[a, 2] + v / P[b, 2] + q / P[c, 2])
                if z < Z[j, i]:
                    Z[j, i] = z
                    I[j, i] = N[a] * u + N[b] * v + N[c] * q
    return Z, I


def mesh(files):
    V, T, n = [], [], 0
    for f in files:
        q = np.load(R + f)
        Q = q["Q"]
        V.append(q["V"])
        T.append(np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) + n)
        n += len(q["V"])
    return np.vstack(V), np.vstack(T)


def nrm(V, T):
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n = np.zeros_like(V)
    [np.add.at(n, T[:, i], f) for i in range(3)]
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)


def shade(Z, I, view):
    l = np.linalg.norm(I, axis=2) + 1e-9
    N = I / l[..., None]
    s = np.sign((N * view).sum(-1))
    N = N * np.where(s > 0, -1, 1)[..., None]
    L = 0.10 + 0.52 * np.clip(N[..., 2] * 0.5 + 0.5, 0, 1) ** 1.5 + 0.12 * np.clip(N[..., 1], -1, 1)
    L[Z > 1e8] = 0.13
    return (np.clip(C.srgb(np.clip(L, 0.01, 1)), 0, 1) * 255).astype(np.uint8)


def key0(V, T, box, s):
    c = (V - pick.E0) @ pick.M0.T
    P = np.c_[(c[:, 0] / c[:, 2] * pick.F + pick.CX - box[0] + 0.5) * s, (c[:, 1] / c[:, 2] * pick.F + pick.CY - box[1] + 0.5) * s, c[:, 2]]
    w, h = int((box[2] - box[0]) * s), int((box[3] - box[1]) * s)
    Z, I = raster(P, nrm(V, T), T, w, h)
    return shade(Z, I, pick.M0[2])


def cam(V, T, eye, at, f, w, h):
    z = np.subtract(at, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c = (V - eye) @ np.stack([x, y, z]).T
    P = np.c_[c[:, 0] / c[:, 2] * f + w / 2, c[:, 1] / c[:, 2] * f + h / 2, c[:, 2]]
    Z, I = raster(P, nrm(V, T), T, w, h)
    return shade(Z, I, z)


if __name__ == "__main__":
    out, which = sys.argv[1:3]
    fs = [f for f in (f"cover_low_{which}.npz", f"cover_hood_{which}.npz") if os.path.exists(R + f)]
    if len(sys.argv) > 4:
        fs = sys.argv[4].split(",")
    V, T = mesh(fs)
    if len(sys.argv) > 3 and sys.argv[3] == "sides":
        cv2.imwrite(
            out,
            np.hstack(
                [
                    cam(V, T, np.array(e, float), (6.2, 0, 3.4), 900, 560, 620)
                    for e in ((6.2, 4.5, 4.6), (2.2, 2.2, 4.2), (10.5, 2.0, 4.6), (6.4, -4.6, 4.4))
                ]
            ),
            [1, 92],
        )
    else:
        box = (545, 222, 695, 392)
        a = cv2.cvtColor(C.ref(*box, 6, "ship_sr.png"), cv2.COLOR_BGR2GRAY)
        cv2.imwrite(out, np.hstack([a, key0(V, T, box, 6)]), [1, 92])
