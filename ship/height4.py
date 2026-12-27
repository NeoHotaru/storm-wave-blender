"""Direct parallax at the platform edge: shift of the coaming line against deck things right behind it, frame by frame (neighbouring patches, so lens errors cancel)."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2
from multiprocessing import Pool

sys.path.insert(0, (PROJ + "ship"))
import stack as S

sc = S.sc
cv2.setNumThreads(1)
s = 4
BOX = (385, 270, 470, 326)
g = np.array([(u, v) for u in np.linspace(BOX[0], BOX[2], 4) for v in np.linspace(BOX[1], BOX[3], 4)])
P = S.plane_pts(g, "z=0")
W, H = int((BOX[2] - BOX[0]) * s), int((BOX[3] - BOX[1]) * s)
A = np.array([[1 / s, 0, BOX[0]], [0, 1 / s, BOX[1]], [0, 0, 1.0]])


def load(f):
    q = sc.project(P, f)
    if q[:, 0].min() < 3 or q[:, 0].max() > 622 or q[:, 1].min() < 3 or q[:, 1].max() > 356:
        return None
    a = cv2.cvtColor(cv2.imread(S.R + f"ref/f/{f + 1:04d}.png"), cv2.COLOR_BGR2GRAY)
    h, _ = cv2.findHomography(g.astype(np.float32), q.astype(np.float32))
    return cv2.warpPerspective(a, h @ A, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP).astype(np.float32)


hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 10)
rows = {"far": (int((272 - 270) * s), int((305 - 270) * s)), "edge": (int((308.5 - 270) * s), int((323 - 270) * s))}


def reg(I, ref, r):
    a, b = rows[r]
    t = hp(ref)[a:b, 24:-24]
    o = []
    for i in I:
        R = cv2.matchTemplate(hp(i)[max(a - 8, 0) : b + 8, 12:-12], t, cv2.TM_CCOEFF_NORMED)
        _, m, _, (x, y) = cv2.minMaxLoc(R)
        q = lambda p, k: 0 if k == 0 or k == len(p) - 1 else (p[k - 1] - p[k + 1]) / (2 * (p[k - 1] - 2 * p[k] + p[k + 1]) - 1e-12)
        o.append(((x + q(R[y], x) - 12) / s, (y + q(R[:, x], y) - min(a, 8)) / s, m))
    return np.array(o)


if __name__ == "__main__":
    with Pool(8) as p:
        fb = list(range(0, 536, 3))
        fa = list(range(1120, 1238, 3))
        I = p.map(load, fb + fa, chunksize=8)
    k = [i for i, a in enumerate(I) if a is not None]
    F = np.array(fb + fa)[k]
    I = np.array([I[i] for i in k])
    pre = F < 600
    ref = I[pre].mean(0)
    d = {}
    for r in rows:
        d[r] = reg(I, ref, r)
    rel = d["edge"][:, :2] - d["far"][:, :2]
    good = (d["edge"][:, 2] > 0.8) & (d["far"][:, 2] > 0.8)
    for n, m in (("before", pre & good), ("after", ~pre & (d["edge"][:, 2] > 0.6) & (d["far"][:, 2] > 0.35))):
        print(
            n,
            "frames",
            m.sum(),
            "relative shift edge - far: mean",
            rel[m].mean(0).round(2),
            "std",
            rel[m].std(0).round(2),
            "range v",
            rel[m, 1].min().round(2) if m.any() else None,
            rel[m, 1].max().round(2) if m.any() else None,
        )
    m = pre & good
    t = F[m]
    w = 9
    sm = np.array([np.median(rel[m][max(0, i - w) : i + w + 1], 0) for i in range(m.sum())])
    print("slow drift over the clip (median of 19):")
    print(" ".join(f"{a}:({x:.2f},{y:.2f})" for a, (x, y) in list(zip(t, sm))[::9]))
    print("std of the slow part", sm.std(0).round(3), " noise std", (rel[m] - sm).std(0).round(3))
