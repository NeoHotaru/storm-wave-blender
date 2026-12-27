"""the wiper arm is stiff: its two edges are smooth curves. Rows where something behind it disturbed the measurement (wiper2.py) are put back on the curve; where an edge has left the picture the curve goes on outside. python wiperfix.py  (reads the first table qa/wiper2_before_smooth.npz, writes ref/wiper2.npz)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d as gf

R = PROJ
sys.path.append((PROJ + "src"))
import yuv

z = dict(np.load(R + "qa/wiper2_before_smooth.npz"))
o = {k: v.copy() for k, v in z.items()}
y = np.arange(360.0)
x = np.arange(626)[None]
rd = yuv.Reader(R + "ref/orig.mp4")
show = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else []


def fit(v, g):
    w = g.copy()
    n = 2 if g.sum() > 90 else 1
    for _ in range(14):
        c = np.polyfit(y[w], v[w], n)
        r = v - np.polyval(c, y)
        s = 1.48 * np.median(np.abs(r[w])) + 0.25
        q = g & (np.abs(r) < 3.0 * s)
        if q.sum() < 30:
            break
        w = q
    p = np.polyval(c, y)
    e = gf(np.where(w, np.clip(r, -1.2, 1.2), 0.0), 8.0) * 0.8
    return p + e, s


for i, f in enumerate(z["f"]):
    L, Rr = z["L"][i], z["R"][i]
    row = np.isfinite(L) & np.isfinite(Rr)
    gl, gr = row & (L > 4) & (L < 621), row & (Rr > 4) & (Rr < 621)
    nl = fit(L, gl) if gl.sum() > 45 else None
    nr = fit(Rr, gr) if gr.sum() > 45 else None
    if nl is None and nr is None:
        continue
    if nl is None or nr is None:
        b = gl & gr
        wd = np.median((Rr - L)[b]) if b.sum() > 8 else np.nan
    if nl is None and np.isfinite(wd):
        nl = (nr[0] - wd, 9.0)
    if nr is None and np.isfinite(wd):
        nr = (nl[0] + wd, 9.0)
    v = rd(f)[:360, :626].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32)
    v = cv2.GaussianBlur(v, (0, 0), 0.8)
    dk = v < 46
    mid = np.where(row, (L + Rr) / 2, 0.0)
    res = []

    def cost(e, side):  # points of the picture this edge gets wrong in every row
        m = (x > e[:, None]) if side < 0 else (x < e[:, None])
        zone = (x <= mid[:, None]) & (x > mid[:, None] - 75) if side < 0 else (x >= mid[:, None]) & (x < mid[:, None] + 75)
        return gf(((m != dk) & zone).sum(1).astype(float), 2.0)

    for k, v0, n, sd in (("L", L, nl, -1), ("R", Rr, nr, 1)):
        if n is None:
            continue
        c0, c1 = cost(v0, sd), cost(n[0], sd)
        t = np.clip((c0 - c1 - 1.0) / 2.0, 0, 1) * (np.abs(n[0] - v0) > 2.0)
        t = gf(t, 1.5)
        q = v0 * (1 - t) + n[0] * t
        k_ = row
        q = np.where(k_, gf(np.where(k_, q, np.interp(y, y[k_], q[k_])), 1.6), v0)
        z[k][i] = q
        if (t > 0.5).any():
            print(f, k, "rows put back:", int((t > 0.5).sum()), "by up to %.0f points" % np.abs(q - v0)[t > 0.5].max())
    for t in (o, z):
        m = (x > t["L"][i][:, None]) & (x < t["R"][i][:, None]) & row[:, None]
        near = cv2.dilate(m.astype(np.uint8), np.ones((1, 25), np.uint8)) > 0
        a = dk & near
        res.append((a & m).sum() / max((a | m).sum(), 1))
    if abs(res[1] - res[0]) > 0.002:
        print(f, "overlap with the dark arm of the clip: before %.3f after %.3f" % tuple(res))
np.savez_compressed(R + "ref/wiper2.npz", **z)
