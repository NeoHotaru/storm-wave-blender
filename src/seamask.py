"""Mask of the ship in the original picture of a frame (626 x 360, True = ship) from the collision meshes, widened."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, cv2, sys

sys.path.insert(0, (PROJ + "src"))
import seacam

z = np.load((HEAVY + "ship/collision.npz"), allow_pickle=True)
V = [z[f"v{i}"].astype(float) for i in range(len(z["names"]))]
Fc = [z[f"f{i}"] for i in range(len(z["names"]))]
NM = [str(n) for n in z["names"]]


def mask(f, grow=4, W=626, H=360):
    eye, A, S, M = seacam.cam(f)
    m = np.zeros((H, W), np.uint8)
    sc = W / 626.0
    for v, t in zip(V, Fc):
        p = ((v - seacam.G) @ M.T + S - eye) @ A.T
        ok = (p[t][:, :, 2] > 0.25).all(1)
        q = p[:, :2] / np.maximum(p[:, 2:], 0.25) * 506.6 + [312.5, 179.5]
        T = q[t[ok]]
        T = T[(np.abs(T) < 4000).all((1, 2))]
        (
            cv2.fillPoly(m, list(np.round(T * sc * 16).astype(np.int32)), 255, shift=4)
            if len(T) < 500
            else [cv2.fillConvexPoly(m, a, 255, shift=4) for a in np.round(T * sc * 16).astype(np.int32)]
        )
    return cv2.dilate(m, np.ones((2 * grow + 1,) * 2, np.uint8)) > 0


if __name__ == "__main__":
    import time

    t = time.time()
    O = []
    for f in (0, 100, 290, 450):
        m = mask(f)
        im = cv2.imread(f"{PROJ}ref/f/{f+1:04d}.png")
        im[m] = im[m] // 2 + np.array([0, 0, 110], np.uint8)
        O.append(im)
    print(NM, round(time.time() - t, 2))
    cv2.imwrite((PROJ + "qa/mask.jpg"), np.vstack([np.hstack(O[:2]), np.hstack(O[2:])]))
