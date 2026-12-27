"""Trial: broad light of the water taken from the clip (very coarse) and the phone's noise reduction, on finished pictures. seamap_try.py f,f out.jpg [sigma]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, glob, os, cv2, numpy as np, OpenEXR

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import yuv, soft, seacam, final

P = sorted((int(os.path.basename(p)[:4]), p) for p in glob.glob((HEAVY + "parts_1920/[0-9][0-9][0-9][0-9].mkv")))
O = yuv.Reader("ref/orig.mp4")
SG = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0
rows = []
lin = lambda x: np.where(x < 0.04045, x / 12.92, ((np.maximum(x, 0) + 0.055) / 1.055) ** 2.4)
srgb = lambda x: np.where(x < 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)
g = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)


def index(f):
    n = final.runs(f)[-1][0]
    I = {
        k: v.pixels
        for q in OpenEXR.File(f"{HEAVY}r1920/{n}/{f:04d}.exr", separate_channels=True).parts
        for k, v in q.channels.items()
        if "Index" in k
    }["ViewLayer.Object Index.X"]
    return cv2.resize((np.abs(I - 1) < 0.5).astype(np.float32), (626, 368), interpolation=cv2.INTER_AREA)[:360]


def calm(L, sea):  # water without foam, wiper and drops: 1 inside
    b = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 31).astype(np.float32)
    return ((sea > 0.98) & (L < b + 18) & (L > b - 40) & (L > 45)).astype(np.float32)


def field(o, m, sea):
    s = cv2.erode(sea, np.ones((9, 9)))
    Lo, Lm = (x @ np.array([0.114, 0.587, 0.299], np.float32) for x in (o, m))
    ko, km = calm(Lo, s), calm(Lm, s)
    k = ko * km
    A = [g(lin(x / 255).astype(np.float32) * k[..., None], SG) for x in (o, m)]
    w = g(k, SG)[..., None]
    r = (A[0] + 2e-3 * w + 1e-5) / (A[1] + 2e-3 * w + 1e-5)
    c = np.clip(w / 0.10, 0, 1)
    return np.clip(1 + (r - 1) * c, 0.5, 2.0)


def nr(im, d=9, sc=20, ss=3.0):
    return cv2.bilateralFilter(im.astype(np.float32), d, sc, ss)


if __name__ == "__main__":
    for f in [int(q) for q in sys.argv[1].split(",")]:
        a, p = max(q for q in P if q[0] <= f)
        m = soft.picture(yuv.Reader(p)(f - a).astype(np.float32))
        o = O(f)[:360, :626].astype(np.float32)
        sea = index(f)
        r = field(o, m, sea)
        s = g(sea, 1.0)[..., None]
        m2 = srgb(lin(m / 255) * (1 + (r - 1) * s)).astype(np.float32) * 255
        m3 = nr(m2)
        L = [cv2.resize(x.clip(0, 255).astype(np.uint8), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC) for x in (o, m, m2, m3)]
        rows += [np.hstack(L[:2]), np.hstack(L[2:])]
    cv2.imwrite(sys.argv[2], np.vstack(rows), [1, 92])
