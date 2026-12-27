"""Local stacks: python stack.py out.jpg u0 v0 u1 v1 scale frames(a:b[:step][,a:b]) plane(z=.7 | x=9 | y=-2) [min visible share]
Each frame is warped with its measured camera onto the key-0 picture through the given plane; interquartile mean per pixel. Coordinates = key-0 pixels.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

cv2.setNumThreads(2)
R = PROJ
sys.path.insert(0, R + "src")
import shipcam as sc


def frames(s):
    o = []
    for p in s.split(","):
        o += list(range(*[int(q) for q in p.split(":")]))
    return o


def plane_pts(uv, pl):
    ax, v = pl.split("=")
    k = "xyz".index(ax)
    v = float(v)
    out = []
    for q in uv:
        E, d = sc.ray(q)
        out.append(E + d * ((v - E[k]) / d[k]))
    return np.array(out)


def stack(u0, v0, u1, v1, s, fr, pl, vis=0.3, nmax=150):
    W, H = int((u1 - u0) * s), int((v1 - v0) * s)
    g = np.array([(u, v) for u in np.linspace(u0, u1, 5) for v in np.linspace(v0, v1, 5)])
    P = plane_pts(g, pl)
    A = np.array([[1 / s, 0, u0], [0, 1 / s, v0], [0, 0, 1.0]])
    cand = []
    gg = np.array([(u, v) for u in np.linspace(u0, u1, 12) for v in np.linspace(v0, v1, 12)])
    PP = plane_pts(gg, pl)
    for f in fr:  # cheap visibility test first, keep the best nmax frames
        q = sc.project(PP, f)
        c = ((q[:, 0] > 2) & (q[:, 0] < 623) & (q[:, 1] > 2) & (q[:, 1] < 357)).mean()
        if c >= vis:
            cand.append((c, f))
    cand.sort(reverse=True)
    used = sorted(f for _, f in cand[:nmax])
    print("frames", len(cand), "used", len(used), used[:2], used[-2:])
    if not used:
        return None, used
    acc = np.full((len(used), H, W, 3), 255, np.uint8)
    n = np.zeros((H, W), np.int32)
    for i, f in enumerate(used):
        q = sc.project(P, f)
        h, _ = cv2.findHomography(g.astype(np.float32), q.astype(np.float32))
        a = cv2.imread(R + f"ref/f/{f + 1:04d}.png")
        T = h @ A
        b = cv2.warpPerspective(a, T, (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
        m = cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), T, (W, H), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        b = np.minimum(b, 254)
        b[~m] = 255
        acc[i] = b
        n += m
    acc.sort(axis=0)
    lo, hi = n // 4, np.maximum(n // 4 + 1, n - n // 4)
    s_ = np.zeros((H, W, 3), np.float32)
    c_ = np.zeros((H, W, 1), np.float32)
    for k in range(len(used)):
        w = ((k >= lo) & (k < hi) & (k < n))[..., None]
        s_ += acc[k] * w
        c_ += w
    return s_ / np.maximum(c_, 1), used


def enhance(b, s, k=1.2, stretch=True):
    b = b.astype(np.float32)
    g = cv2.GaussianBlur(b, (0, 0), s * 0.8)
    b = b + k * (b - g)
    if stretch:
        q = b[b.sum(2) > 5]
        lo, hi = np.percentile(q, [0.7, 99.3])
        b = (b - lo) / (hi - lo) * 235 + 10
    return np.clip(b, 0, 255).astype(np.uint8).copy()


def ticks(b, u0, v0, s, st=None):
    st = st or (10 if s >= 6 else 20)
    H, W = b.shape[:2]
    for x in range(int(np.ceil(u0 / st) * st), int(u0 + W / s), st):
        X = int((x - u0) * s)
        cv2.line(b, (X, 0), (X, 6), (0, 255, 255), 1)
        cv2.putText(b, str(x), (X + 2, 16), 0, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    for y in range(int(np.ceil(v0 / st) * st), int(v0 + H / s), st):
        Y = int((y - v0) * s)
        cv2.line(b, (0, Y), (6, Y), (0, 255, 255), 1)
        cv2.putText(b, str(y), (8, Y + 4), 0, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return b


if __name__ == "__main__":
    o = sys.argv[1]
    u0, v0, u1, v1, s = map(float, sys.argv[2:7])
    vis = float(sys.argv[9]) if len(sys.argv) > 9 else 0.3
    b, _ = stack(u0, v0, u1, v1, s, frames(sys.argv[7]), sys.argv[8], vis)
    if b is not None:
        np.save(o.rsplit(".", 1)[0] + ".npy", b.astype(np.float32))
        cv2.imwrite(o, ticks(enhance(b, s), u0, v0, s), [1, 94])
