"""Turn of the phone that brings my ship onto the clip's, for frames with drops and fog: every angle inside a sensible range gets a score, then the best path that is steady in time is taken (no picture is followed from frame to frame).
poseerr2.py f0 f1 step out.npz   (CPU only, straight from the EXR pictures)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, numpy as np, cv2, OpenEXR
from multiprocessing import Pool

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv

F = 506.6
K = np.array([[F, 0, 312.5], [0, F, 179.5], [0, 0, 1.0]])
Ki = np.linalg.inv(K)
RX, RY, RZ = np.radians(np.arange(-3.2, 5.61, 0.4)), np.radians(np.arange(-4, 4.01, 0.4)), np.radians(np.arange(-3.2, 4.81, 0.8))
_c = {}
yy, xx = np.mgrid[0:360:2, 0:626:2].astype(np.float32)
PT = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
rot = lambda v: cv2.Rodrigues(np.asarray(v, float))[0]


def grad(im, s):
    g = cv2.GaussianBlur(im, (0, 0), s)
    return cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)


def pics(f):
    O = _c.setdefault("o", yuv.Reader("ref/orig.mp4"))
    n = "e1" if 726 <= f < 1048 else "e" if f >= 1048 else "d2" if f > 450 else "c" if f > 395 else "b" if f > 333 else "a"
    C = {
        k: v.pixels[::3, ::3].astype(np.float32)
        for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, v in q.channels.items()
        if "Combined" in k or "Depth" in k or "Index" in k
    }
    Z, I = C["ViewLayer.Depth.Z"], C["ViewLayer.Object Index.X"]
    near = ((np.abs(I - 2) < 0.5) & (Z < 13.0) & (Z > 0)).astype(np.float32)
    Y = 0.299 * C["ViewLayer.Combined.R"] + 0.587 * C["ViewLayer.Combined.G"] + 0.114 * C["ViewLayer.Combined.B"]
    m = (np.clip(Y, 0, 1) ** (1 / 2.2) * 255).astype(np.float32)
    sz = lambda a: cv2.resize(a, (626, 368), interpolation=cv2.INTER_LINEAR)[:360]
    m, near = sz(m), sz(near)
    o = O(f)[:360, :626].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    w = cv2.dilate(near, np.ones((7, 7)))
    return m * (w > 0.05) + np.float32(np.percentile(o, 80)) * (w <= 0.05), w, o


def prep(f, sg):
    m, w, o = pics(f)
    gx, gy = grad(m, sg)
    ox, oy = grad(o, sg)
    a = np.sqrt(ox**2 + oy**2)
    nm = a + 0.15 * np.percentile(a, 99.5)
    return gx, gy, cv2.GaussianBlur(w, (0, 0), sg), (ox / nm)[::2, ::2], (oy / nm)[::2, ::2]


def score(P, v):
    q = K @ rot(v) @ Ki @ PT
    u, t = (q[0] / q[2]).astype(np.float32).reshape(xx.shape), (q[1] / q[2]).astype(np.float32).reshape(xx.shape)
    r = [cv2.remap(a, u, t, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for a in P[:3]]
    g = np.sqrt(r[0] ** 2 + r[1] ** 2)
    return float((r[2] * np.abs(r[0] * P[3] + r[1] * P[4])).sum() / ((r[2] * g).sum() + 1e-6))


def volume(f):
    cv2.setNumThreads(1)
    P = prep(f, 4.0)
    return f, np.array([[[score(P, (a, b, c)) for c in RZ] for b in RY] for a in RX], np.float32)


def refine(q):
    f, v = q
    v0 = np.array(v, float)
    best = v0.copy()
    for sg, d in ((3.0, 0.006), (1.8, 0.003)):
        P = prep(f, sg)
        rng = np.random.default_rng(int(f))
        fit = lambda v: score(P, v) - 9.0 * float(((v - v0) ** 2).sum())
        s = fit(best)
        for _ in range(140):
            c = best + rng.normal(size=3) * d
            t = fit(c)
            if t > s:
                best, s = c, t
    P = prep(f, 1.8)
    return f, best, score(P, best), score(P, np.zeros(3))


if __name__ == "__main__":
    f0, f1, st, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    fr = [
        f
        for f in range(f0, f1, st)
        if os.path.exists(
            f"{HEAVY}r1920/{'e1' if 726 <= f < 1048 else 'e' if f >= 1048 else 'd2' if f > 450 else 'c' if f > 395 else 'b' if f > 333 else 'a'}/{f:04d}.exr"
        )
    ]
    with Pool(int(os.environ.get("NP", "8"))) as p:
        V = [v for _, v in p.map(volume, fr, chunksize=2)]
        n = [len(RX), len(RY), len(RZ)]
        G = np.stack(np.meshgrid(RX, RY, RZ, indexing="ij"), -1)
        A = [(v - v.mean()) / v.std() for v in V]
        C = np.zeros((len(fr), *n))
        B = []
        C[0] = A[0] * 1.0
        for i in range(1, len(fr)):  # best path: a step of one grid place costs a little, more places more
            c = C[i - 1]
            pick = np.stack(np.unravel_index(np.arange(c.size), n), -1).reshape(*n, 3)
            for ax, k in ((0, 0.40), (1, 0.40), (2, 0.55)):
                L = c.shape[ax]
                d = np.abs(np.arange(L)[:, None] - np.arange(L)[None]).astype(float) * k
                m = np.moveaxis(c, ax, -1)[..., None, :] - d
                j = m.argmax(-1)
                c = np.moveaxis(np.take_along_axis(m, j[..., None], -1)[..., 0], -1, ax)
                q = np.moveaxis(pick, ax, -2)
                q = np.take_along_axis(q, j[..., None].repeat(3, -1), -2)
                pick = np.moveaxis(q, -2, ax)
            B.append(pick)
            C[i] = c + A[i]
        i = np.array(np.unravel_index(C[-1].argmax(), n))
        path = [i]
        for b in B[::-1]:
            i = b[tuple(i)]
            path.append(i)
        path = path[::-1]
        v0 = np.array([G[tuple(q)] for q in path])
        r = []
        for f, a, q in zip(fr, A, path):  # top of the score between the grid places, from its neighbours
            v = G[tuple(q)].copy()
            for ax, R_ in enumerate((RX, RY, RZ)):
                k = q[ax]
                if 0 < k < len(R_) - 1:
                    i0, i1 = list(q), list(q)
                    i0[ax] -= 1
                    i1[ax] += 1
                    l, c_, h = a[tuple(i0)], a[tuple(q)], a[tuple(i1)]
                    den = l - 2 * c_ + h
                    v[ax] += (np.clip(0.5 * (l - h) / den, -0.6, 0.6) if den < -1e-6 else 0.0) * (R_[1] - R_[0])
            r.append((f, v, float(a[tuple(q)]), float(a[tuple(int(np.argmin(np.abs(R_))) for R_ in (RX, RY, RZ))])))
    for (f, v, s, s0), g in zip(r, v0):
        print(
            f,
            "grid",
            np.degrees(g).round(1),
            "fine",
            np.degrees(v).round(2),
            "score",
            round(s, 3),
            "without",
            round(s0, 3),
            "px right/down",
            np.round([-v[1] * F, v[0] * F], 0),
        )
    np.savez(out, f=np.array(fr), v=np.array([q[1] for q in r]), s=np.array([q[2] for q in r]), s0=np.array([q[3] for q in r]))
