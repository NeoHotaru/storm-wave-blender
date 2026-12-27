"""Height of flat things from parallax: python height.py name u0 v0 u1 v1 [frames]. For each assumed plane height the frames are warped to key 0; the height whose frame-to-frame shifts of the patch are smallest is the true one."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

cv2.setNumThreads(1)
sys.path.insert(0, (PROJ + "ship"))
import stack as S

sc = S.sc
R = S.R


def shifts(box, z, fr, s=4, ref=None):
    u0, v0, u1, v1 = box
    W, H = int((u1 - u0) * s), int((v1 - v0) * s)
    g = np.array([(u, v) for u in np.linspace(u0, u1, 4) for v in np.linspace(v0, v1, 4)])
    P = S.plane_pts(g, f"z={z}")
    A = np.array([[1 / s, 0, u0], [0, 1 / s, v0], [0, 0, 1.0]])
    I = []
    for f in fr:
        h, _ = cv2.findHomography(g.astype(np.float32), sc.project(P, f).astype(np.float32))
        I.append(cv2.warpPerspective(IM[f], h @ A, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP))
    return np.array(I)


def hp(a):
    a = a.astype(np.float32)
    return a - cv2.GaussianBlur(a, (0, 0), 12)


if __name__ == "__main__":
    name = sys.argv[1]
    box = tuple(map(float, sys.argv[2:6]))
    fr0 = S.frames(sys.argv[6] if len(sys.argv) > 6 else "0:536:4")
    c = np.array([(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])])
    fr = []
    for f in fr0:
        q = sc.project(S.plane_pts(c, "z=1"), f)
        if q[:, 0].min() > 3 and q[:, 0].max() < 622 and q[:, 1].min() > 3 and q[:, 1].max() < 356:
            fr.append(f)
    IM = {f: cv2.cvtColor(cv2.imread(R + f"ref/f/{f + 1:04d}.png"), cv2.COLOR_BGR2GRAY) for f in fr}
    win = None
    res = []
    for z in np.arange(-0.6, 4.01, 0.4):
        I = shifts(box, z, fr)
        ref = hp(I.mean(0))
        win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F) if win is None else win
        for _ in range(2):  # register to the mean, twice
            d = np.array([cv2.phaseCorrelate(ref, hp(a), win)[0] for a in I])
            ref = hp(np.mean([cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, -y]]), a.shape[::-1]) for a, (x, y) in zip(I, d)], 0))
        d = (d - np.median(d, 0)) / 4
        r = np.hypot(*d.T)
        k = r < np.percentile(r, 85)
        res.append((z, np.sqrt((d[k] ** 2).mean(0)).round(3), round(float(np.sqrt((r[k] ** 2).mean())), 3)))
    zz, rr = np.array([a[0] for a in res]), np.array([a[2] for a in res])
    i = int(np.clip(rr.argmin(), 1, len(rr) - 2))
    p = np.polyfit(zz[i - 1 : i + 2], rr[i - 1 : i + 2] ** 2, 2)
    print(f"{name:16s} frames {len(fr):3d}  best z = {-p[1] / 2 / p[0]:.2f}   rms px by z:", " ".join(f"{z:.1f}:{r:.2f}" for z, r in zip(zz, rr)))
