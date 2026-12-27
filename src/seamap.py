"""Broad light of water and sky, clip against my pictures (live.py with LOOK=dc): ratio of the calm water (foam, wiper, ship and white water left out) in 14 columns and 11 steps of distance below the horizon, the sky in 14 x 8 -> ref/seamap.npz
seamap.py tag[,tag] [out=ref/seamap.npz] [keep=1: refine an existing table by the ratio that is left]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, glob, cv2, numpy as np, OpenEXR
from multiprocessing import Pool

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv
import seacam

NX, NY = 14, 8
OFS = np.array([0, 8, 16, 26, 38, 54, 76, 106, 148, 206, 290], float)
BGR = np.array([0.114, 0.587, 0.299], np.float32)
lin = lambda x: np.where(x < 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4).astype(np.float32)
g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
RUN = [("a", 0, 333), ("b", 334, 395), ("c", 396, 450), ("d2", 451, 571), ("e1", 726, 1047), ("e", 1048, 1300)]
_o = {}


def one(q):
    f, fn = q
    O = _o.setdefault("o", yuv.Reader("ref/orig.mp4"))
    n = next(r for r, a, b in RUN if a <= f <= b)
    C = {}
    for p in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts:
        for k, v in p.channels.items():
            if "Index" in k or "Depth" in k or k == "ViewLayer.Combined.A":
                C[k.split(".")[1] if "Combined" not in k else "A"] = v.pixels[::3, ::3].astype(np.float32)
    I = next(v for k, v in C.items() if "Index" in k)
    Z = C["Depth"]
    sz = lambda a: cv2.resize(a, (626, 368), interpolation=cv2.INTER_LINEAR)[:360]
    sea = cv2.erode((sz((np.abs(I - 1) < 0.5).astype(np.float32)) > 0.95).astype(np.uint8), np.ones((9, 9)))
    sky = cv2.erode((sz(C["A"]) < 0.02).astype(np.uint8), np.ones((9, 9)))
    Z = sz(Z)
    m = np.load(fn).astype(np.float32)
    o = O(f)[:360, :626].astype(np.float32)

    def calm(x):
        L = x @ BGR
        b = cv2.medianBlur(L.clip(0, 255).astype(np.uint8), 31).astype(np.float32)
        return (L < b + 16) & (L > b - 40) & (L > 45) & ((L < 178) | (Z > 170))

    def ratio(k, s1, s2):
        k = k.astype(np.float32)
        A = [[g(lin(x[..., ::-1] / 255) * k[..., None], s) for x in (o, m)] + [g(k, s)[..., None]] for s in (s1, s2)]
        r = [(a + 1.5e-3 * w + 1e-6) / (b + 1.5e-3 * w + 1e-6) for a, b, w in A]
        c = np.clip(A[0][2] / 0.12, 0, 1)
        r2 = np.where(A[1][2] > 0.004, r[1], np.median(r[1][A[1][2][..., 0] > 0.02], 0) if (A[1][2] > 0.02).any() else 1.0)
        r = r2 + (r[0] - r2) * c
        return cv2.resize(np.clip(r, 0.55, 1.8).astype(np.float32), (NX, NY), interpolation=cv2.INTER_AREA), float(k.mean())

    k = (calm(o) & calm(m) & (sea > 0)).astype(np.float32)
    ka = float(k.mean())
    A = seacam.cam(f)[1]
    yy, xx = np.mgrid[0:360, 0:626].astype(np.float32)
    d = yy + 0.5 - (179.5 - 506.6 * (((xx + 0.5 - 312.5) / 506.6) * A[0, 2] + A[2, 2]) / A[1, 2])
    r_ = np.interp(d, OFS, np.arange(len(OFS)))
    c_ = (xx + 0.5) / 626 * NX - 0.5
    Lin = [lin(x[..., ::-1] / 255) for x in (o, m)]
    N_ = np.zeros((2, len(OFS), NX, 3))
    W_ = np.zeros((len(OFS), NX))
    p = k > 0
    R0, C0, r1, c1 = np.floor(r_[p]).astype(int), np.floor(c_[p]).astype(int), r_[p] % 1, c_[p] % 1
    for dr in (0, 1):
        for dc in (0, 1):
            w_ = np.abs(1 - dr - r1) * np.abs(1 - dc - c1)
            a_, b_ = np.clip(R0 + dr, 0, len(OFS) - 1), np.clip(C0 + dc, 0, NX - 1)
            np.add.at(W_, (a_, b_), w_)
            [np.add.at(N_[q], (a_, b_), Lin[q][p] * w_[:, None]) for q in (0, 1)]
    sm = lambda x, s1, s2: (
        g(x.astype(np.float32), 1e-3 + s1)
        if x.ndim == 2
        else np.stack(
            [cv2.GaussianBlur(x[..., j].astype(np.float32), (0, 0), sigmaX=s2, sigmaY=s1, borderType=cv2.BORDER_REPLICATE) for j in range(3)], -1
        )
    )
    w2 = lambda s1, s2: cv2.GaussianBlur(W_.astype(np.float32), (0, 0), sigmaX=s2, sigmaY=s1, borderType=cv2.BORDER_REPLICATE)
    a = np.ones((len(OFS), NX, 3))
    have = 0.0 * W_
    for s1, s2, lo in ((3.0, 5.0, 1.0), (1.2, 2.2, 6.0), (0.55, 0.8, 25.0)):
        w_ = w2(s1, s2)[..., None]
        q = (sm(N_[0], s1, s2) + 1e-3 * w_) / (sm(N_[1], s1, s2) + 1e-3 * w_ + 1e-9)
        c = np.clip(w_ / lo, 0, 1)
        a = a + (np.where(w_ > 1e-3, q, a) - a) * c
    a = np.clip(a, 0.55, 1.8).astype(np.float32)
    Lo = o @ BGR
    b, kb = ratio((sky > 0) & (Lo > 60) & (Lo > cv2.medianBlur(Lo.clip(0, 255).astype(np.uint8), 31).astype(np.float32) - 14), 45.0, 120.0)
    return f, a, ka, b, kb


if __name__ == "__main__":
    ar = [q for q in sys.argv[1:] if "=" not in q]
    op = dict(q.split("=") for q in sys.argv[1:] if "=" in q)
    out = op.get("out", "ref/seamap.npz")
    J = sorted({int(os.path.basename(p)[:4]): p for t in ar[0].split(",") for p in glob.glob(f"{HEAVY}look/{t}/*.npy")}.items())
    with Pool(6) as P:
        r = sorted(P.map(one, J, chunksize=4))
    f = np.array([q[0] for q in r], float)
    T = {}
    for nm, i, lo in (("sea", 1, 0.02), ("sky", 3, 0.01)):
        v = np.log(np.stack([q[i] for q in r]))
        w = np.array([q[i + 1] for q in r])
        w = np.where(w > lo, 1.0, 1e-3)
        x = np.zeros_like(v)
        for k in range(len(f)):
            h = np.exp(-0.5 * ((f - f[k]) / 5.0) ** 2) * w * (np.abs(f - f[k]) < 60) + 1e-9 * np.exp(-np.abs(f - f[k]) / 50.0)
            x[k] = (v * h[:, None, None, None]).sum(0) / h.sum()
        T[nm] = np.exp(x)
    if op.get("keep"):
        z = np.load("ref/seamap.npz")
        [
            T.__setitem__(
                n,
                (
                    T[n]
                    * np.stack([[[np.interp(f, z["f"], z[n][:, y, x_, c]) for c in range(3)] for x_ in range(NX)] for y in range(NY)]).transpose(
                        3, 0, 1, 2
                    )
                ).clip(0.5, 2.0),
            )
            for n in ("sea", "sky")
        ]
    np.savez(out, f=f, **T)
    print(
        "SEAMAP",
        len(f),
        "frames; water ratio 5/50/95 %",
        np.percentile(T["sea"], (5, 50, 95)).round(2),
        "sky",
        np.percentile(T["sky"], (5, 50, 95)).round(2),
    )
    [
        print(int(f[k]), "sea G per column/row", T["sea"][k][2:9:2, ::3, 1].round(2).tolist(), "sky", T["sky"][k][0, ::4, 1].round(2).tolist())
        for k in range(0, len(f), max(1, len(f) // 8))
    ]
