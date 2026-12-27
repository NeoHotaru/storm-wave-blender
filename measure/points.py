"""Points on the ship followed through all frames: found on the sharp stacked picture, looked up in every frame (frame laid on the picture by its homography, then Lucas-Kanade for the rest, forward and back). -> ref/pts.npz (P0 j 2: place in key 0; X f j 2: place in the frame, nan = not seen)
python points.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, cv2, numpy as np, time

sys.path.insert(0, (PROJ + "src"))
from track import im, R, N
from concurrent.futures import ThreadPoolExecutor

z = np.load(R + "ref/allH.npz")
H, n = z["H"], z["n"]
sr = cv2.imread(R + "ref/ship_sr_soft.png")
S = 2
X0, Y0, W, HH = -160, -60, 1010, 600
ref = cv2.resize(sr, (W * S, HH * S), interpolation=cv2.INTER_AREA)
cl = cv2.createCLAHE(3.0, (10, 6))
G0 = cl.apply(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
T = np.array([[S, 0, -X0 * S + (S - 1) / 2], [0, S, -Y0 * S + (S - 1) / 2], [0, 0, 1.0]])
k = lambda *p: np.array(p, float) - [X0, Y0]  # key-0 pixels -> picture
poly = (
    np.array(
        [
            k(286, 238),
            k(326, 184),
            k(372, 180),
            k(425, 196),
            k(545, 256),
            k(560, 235),
            k(640, 250),
            k(700, 275),
            k(725, 330),
            k(735, 410),
            k(560, 440),
            k(240, 430),
            k(262, 345),
            k(284, 275),
        ]
    )
    * S
)
m = np.zeros(G0.shape, np.uint8)
cv2.fillPoly(m, [poly.astype(np.int32)], 255)
m[cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY)[::3, ::3].shape[0] * S - 1 :] = 0
valid = cv2.erode((cv2.resize(cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY), (W * S, HH * S)) > 12).astype(np.uint8), np.ones((31, 31)))
p = cv2.goodFeaturesToTrack(G0, 900, 0.004, 7, mask=m * valid, blockSize=7)[:, 0]
print("points", len(p))
P0 = (p - T[:2, 2]) / S
LK = dict(winSize=(23, 23), maxLevel=3, criteria=(3, 40, 0.005), minEigThreshold=1e-4)


def one(f):
    o = np.full((len(p), 2), np.nan, np.float32)
    if not np.isfinite(H[f, 0, 0]) or n[f] < 18:
        return o
    M = T @ H[f]
    a = cv2.warpPerspective(im(f), M, (W * S, HH * S), flags=cv2.INTER_CUBIC)
    mk = cv2.warpPerspective(np.full((348, 614), 255, np.uint8), M @ np.array([[1, 0, 6], [0, 1, 6], [0, 0, 1.0]]), (W * S, HH * S))
    g = cl.apply(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY))
    q, s, e = cv2.calcOpticalFlowPyrLK(G0, g, p[:, None], None, **LK)
    b, s2, _ = cv2.calcOpticalFlowPyrLK(g, G0, q, None, **LK)
    fb = np.linalg.norm(b[:, 0] - p, axis=1)
    q = q[:, 0]
    i = q.round().astype(int)
    ins = (i[:, 0] > 14) & (i[:, 1] > 14) & (i[:, 0] < W * S - 14) & (i[:, 1] < HH * S - 14)
    ins &= mk[i[:, 1].clip(0, HH * S - 1), i[:, 0].clip(0, W * S - 1)] > 250
    ok = (s[:, 0] > 0) & (s2[:, 0] > 0) & (fb < 0.8) & (e[:, 0] < 22) & ins & (np.linalg.norm(q - p, axis=1) < 60)
    h = np.linalg.inv(M)
    v = np.c_[q, np.ones(len(q))] @ h.T
    v = v[:, :2] / v[:, 2:]
    o[ok] = v[ok]
    return o


if __name__ == "__main__":
    t0 = time.time()
    cv2.setNumThreads(2)
    with ThreadPoolExecutor(5) as ex:
        X = np.stack(list(ex.map(one, range(N))))
    np.savez(R + "ref/pts.npz", P0=P0, X=X)
    c = np.isfinite(X[..., 0])
    print(
        round(time.time() - t0),
        "s; seen per frame",
        c.sum(1)[::60],
        "| frames per point: median",
        np.median(c.sum(0)),
        "points in > 200 frames",
        (c.sum(0) > 200).sum(),
    )
