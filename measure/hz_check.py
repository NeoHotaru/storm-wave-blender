"""Second, simpler measure of the far edge of the sea: row where brightness falls half way from the sky to the sea 45-65 px lower, 9 strips, robust line. -> ref/edge.npz (f, b, c)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import cv2, numpy as np
from multiprocessing import Pool

R = PROJ
z = np.load(R + "ref/horizon.npz")
H = {int(f): (b, c) for f, b, c in zip(z["f"], z["b"], z["c"])}


def one(f):
    b, c = H.get(f, (0, 30))
    g = cv2.cvtColor(cv2.imread(R + f"ref/f/{f + 1:04d}.png"), cv2.COLOR_BGR2GRAY).astype(np.float32)
    X, Y = [], []
    for x0 in range(6, 560, 60):
        p = np.median(g[:, x0 : x0 + 60], 1)
        p = (
            cv2.GaussianBlur(p[:, None], (1, 0), 0, sigmaX=1, sigmaY=2.0)[:, 0]
            if False
            else np.convolve(np.pad(p, 4, mode="edge"), np.ones(9) / 9, "valid")
        )
        s = p[: max(6, int(np.argmax(p[:120]) + 1))].max()
        below = None
        for y in range(int(np.argmax(p[:120])), 200):
            lo = p[y + 25 : y + 45].mean() if y + 45 < 360 else 0
            if s - lo > 35 and p[y] < (s + lo) / 2 and p[y] < s - 14:
                X.append(x0 + 30)
                Y.append(y)
                break
    X, Y = np.array(X, float), np.array(Y, float)
    if len(X) < 4:
        return f, np.nan, np.nan, len(X)
    best = (0, 0, 0)
    for i in range(len(X)):
        for j in range(i + 2, len(X)):
            k = (Y[j] - Y[i]) / (X[j] - X[i])
            m = Y[i] - k * X[i]
            n = (np.abs(Y - k * X - m) < 5).sum()
            best = max(best, (n, k, m))
    s = np.abs(Y - best[1] * X - best[2]) < 5
    if s.sum() < 4:
        return f, np.nan, np.nan, s.sum()
    k, m = np.polyfit(X[s], Y[s], 1)
    return f, k, m + k * 313, s.sum()


if __name__ == "__main__":
    F = [f for f in list(range(0, 530, 1)) + list(range(790, 1301))]
    with Pool(8) as p:
        r = np.array(p.map(one, F, 8))
    np.savez(R + "ref/edge.npz", f=r[:, 0], b=r[:, 1], c=r[:, 2], n=r[:, 3])
    h = np.array([H.get(int(f), (np.nan, np.nan)) for f in r[:, 0]])
    d = r[:, 2] - h[:, 1] - 13
    ds = np.degrees(np.arctan(r[:, 1]) - np.arctan(h[:, 0]))
    for a, b in (
        (0, 100),
        (100, 200),
        (200, 300),
        (300, 400),
        (400, 480),
        (1000, 1030),
        (1031, 1060),
        (1060, 1100),
        (1100, 1130),
        (1130, 1160),
        (1160, 1200),
        (1200, 1250),
        (1250, 1300),
    ):
        s = (r[:, 0] >= a) & (r[:, 0] < b)
        print(
            a,
            b,
            "edge minus (c+13): median",
            np.nanmedian(d[s]).round(1),
            "spread",
            (np.nanpercentile(d[s], 80) - np.nanpercentile(d[s], 20)).round(1),
            "slope diff deg",
            np.nanmedian(ds[s]).round(2),
            "edge row",
            np.nanmedian(r[s, 2]).round(0),
            "n",
            np.isfinite(d[s]).sum(),
        )
