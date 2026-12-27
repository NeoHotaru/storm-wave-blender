"""Wiper arm measured again: middle of the soft edge at both sides (sub-pixel), width of the soft edge (motion blur), narrow gap between arm and blade -> ref/wiper2.npz, qa/wiper2.jpg
f, L, R (360 rows; -1e3 / 1e3 = outside the picture, nan = no arm in the row), sl, sr (sigma of the two edges in points), gx, gw (middle and half width of the gap, nan = none)
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np

sys.path.append((PROJ + "src"))
import yuv
from scipy.ndimage import gaussian_filter1d as gf, median_filter as mf

rd = yuv.Reader("ref/orig.mp4")
F = [f for a, b in ((68, 73), (88, 92), (218, 223), (238, 243), (342, 348), (361, 366), (461, 491)) for f in range(a, b + 1)]
out = []
T = []


def edge(r, i, d, th_in):  # from dark column i outwards in direction d: where half of the step to the outside is reached, and the width of the step
    n = len(r)
    o = [r[j] for j in range(i + d * 14, i + d * 30, d) if 0 <= j < n]
    if len(o) < 6:
        return None
    hi = float(np.median(o))
    lo = th_in
    if hi - lo < 45:
        return None
    q = []
    for t in (0.2, 0.5, 0.8):
        v = lo + t * (hi - lo)
        j = i
        while 0 <= j + d < n and r[j + d] < v:
            j += d
        if not 0 <= j + d < n:
            return None
        a, b = r[j], r[j + d]
        q.append(j + d * float(np.clip((v - a) / max(b - a, 1e-3), 0, 1)))
    return q[1], abs(q[2] - q[0]) / 1.68


def fit(y, v, k):  # smooth outline that keeps real steps: median, then a short blur, ends straight
    x = np.interp(np.arange(360), y, v)
    x = mf(x, 2 * k + 1, mode="nearest")
    return gf(x, k * 0.8, mode="nearest")


for f in F:
    v = rd(f)[:360, :626].astype(np.float32)
    g = v.max(-1)
    m = (g < 60).astype(np.uint8)
    cut = int(np.interp(f, [470, 477, 480, 491], [626, 626, 600, 594])) if f >= 470 else 626
    m[:, cut:] = 0  # window post at the right edge is not the arm
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 9), np.uint8))
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = [i for i in range(1, n) if st[i][4] > 420 and st[i][3] > 40 and (st[i][1] < 60 or st[i][0] < 3)]
    if not best:
        print(f, "none")
        continue
    q = lab == max(best, key=lambda i: st[i][4])
    ys = np.where(q.any(1))[0]
    L, R, wl, wr = [], [], [], []
    vb = cv2.GaussianBlur(g, (0, 0), sigmaX=0.01, sigmaY=1.2)
    for y in ys:
        c = np.where(q[y])[0]
        l, r = c[0], c[-1]
        e = edge(vb[y], l, -1, 14.0) if l > 2 else None
        h = edge(vb[y], r, 1, 14.0) if r < 623 else None
        L.append(-1e3 if l <= 2 else e[0] if e else l - 1.0)
        R.append(1e3 if r >= 623 else h[0] if h else r + 1.0)
        wl.append(e[1] if e else np.nan)
        wr.append(h[1] if h else np.nan)
    L, R = np.array(L), np.array(R)
    a = np.full((360, 2), np.nan)
    for j, X in enumerate((L, R)):
        ok = np.abs(X) < 900
        if ok.sum() > 12:
            s = fit(ys[ok], X[ok], 6)
            far = np.interp(np.arange(360), ys, (~ok).astype(float)) > 0.5
            # rows whose edge lies outside: go on along the line of the last rows that were seen
        if ok.sum() > 12:
            yo = ys[ok]
            for y in np.where(far)[0]:
                e = yo[np.argsort(np.abs(yo - y))[:26]]
                k = np.polyfit(e, np.interp(e, ys, X), 1)
                s[y] = np.polyval(k, y)
            s = np.where(far, np.minimum(s, -2) if j == 0 else np.maximum(s, 628), s)
            a[:, j] = s
        else:
            a[:, j] = -60 if j == 0 else 690
    if f == 222:
        a[:, 1] = 690  # its right edge is just outside
    if f == 478:
        a[:, 1] = 690  # arm and post touch
    lo, hi = ys[0], ys[-1]
    a[:lo] = np.nan if lo > 3 else a[lo]
    a[hi + 1 :] = np.nan if hi < 352 else a[hi]
    sl, sr = [float(np.nanmedian(w)) if np.isfinite(w).sum() > 10 else np.nan for w in (wl, wr)]
    sl = sr if not np.isfinite(sl) else sl
    sr = sl if not np.isfinite(sr) else sr
    gx, gw = np.full(360, np.nan), np.full(360, np.nan)
    if 469 <= f <= 486:  # light seen between arm and blade
        P, Wd, Yg = [], [], []
        for y in range(2, 150):
            if not np.isfinite(a[y]).all():
                continue
            l, r = int(max(a[y, 0] + 6, 0)), int(min(a[y, 1] - 6, 625))
            if r - l < 8:
                continue
            s = vb[y, l:r]
            i = int(np.argmax(s))
            if s[i] > 78:
                P.append(l + i)
                Wd.append(float((s > 14 + 0.5 * (min(s[i], 215) - 14)).sum()) / 2)
                Yg.append(y)
        if len(P) > 25:
            P, Wd, Yg = map(np.array, (P, Wd, Yg))
            k = np.polyfit(Yg, P, 1)
            ok = np.abs(P - np.polyval(k, Yg)) < 5
            k = np.polyfit(Yg[ok], P[ok], 1)
            y = np.arange(Yg[ok].min(), Yg[ok].max() + 1)
            gx[y] = np.polyval(k, y)
            gw[y] = np.interp(y, Yg[ok], gf(mf(Wd[ok], 7), 3.0))
    out.append((f, a[:, 0], a[:, 1], sl, sr, gx, gw))
    print(
        f,
        "rows",
        lo,
        hi,
        "L",
        np.round(a[[5, 100, 200, 300], 0]),
        "R",
        np.round(a[[5, 100, 200, 300], 1]),
        "soft %.1f %.1f" % (sl, sr),
        "gap",
        (
            (int(np.nanmin(np.where(np.isfinite(gx))[0])), int(np.nanmax(np.where(np.isfinite(gx))[0])), round(float(np.nanmean(gw)), 1))
            if np.isfinite(gx).any()
            else "-"
        ),
    )
    p = v.clip(0, 255).astype(np.uint8).copy()
    for y in range(360):
        for x, c in ((a[y, 0], (0, 0, 255)), (a[y, 1], (0, 255, 0)), (gx[y], (255, 200, 0))):
            if np.isfinite(x) and 0 <= x < 626:
                p[y, int(x)] = c
    cv2.putText(p, str(f), (6, 22), 0, 0.7, (0, 0, 0), 3)
    cv2.putText(p, str(f), (6, 22), 0, 0.7, (80, 255, 255), 1)
    T.append(p)
np.savez(
    "ref/wiper2.npz",
    f=np.array([o[0] for o in out]),
    L=np.stack([o[1] for o in out]),
    R=np.stack([o[2] for o in out]),
    sl=np.array([o[3] for o in out]),
    sr=np.array([o[4] for o in out]),
    gx=np.stack([o[5] for o in out]),
    gw=np.stack([o[6] for o in out]),
)
while len(T) % 8:
    T.append(T[-1] * 0)
cv2.imwrite(
    "qa/wiper2.jpg",
    cv2.resize(np.vstack([np.hstack(T[i : i + 8]) for i in range(0, len(T), 8)]), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
    [1, 90],
)
