"""Movement of the ship in the picture: features on the bow, matched to a few key frames, homography per frame. -> ref/track.npz (H: frame -> key 0, n inliers, rms)
python track.py"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import cv2, numpy as np, sys, time

R = PROJ
im = lambda f: cv2.imread(R + f"ref/f/{f + 1:04d}.png")
N = 1301
gray = lambda f: cv2.createCLAHE(3.0, (6, 6)).apply(cv2.cvtColor(im(f), cv2.COLOR_BGR2GRAY))
S = cv2.SIFT_create(4000, contrastThreshold=0.006, edgeThreshold=20)
up = lambda g: cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
# region of the ship in key frame 0 (picture pixels): bulwark, deck, windlass, platform; not the sea, not the gun cover (it bends)
SHIP = np.array(
    [[262, 345], [286, 272], [285, 238], [330, 182], [372, 182], [420, 196], [540, 255], [548, 305], [556, 318], [470, 330], [470, 359], [250, 359]]
)
m0 = np.zeros((360, 626), np.uint8)
cv2.fillPoly(m0, [SHIP], 255)


def feats(f, mask=None):
    k, d = S.detectAndCompute(up(gray(f)), None if mask is None else up(mask))
    return np.array([q.pt for q in k], np.float32) / 2, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6) if d is not None else None


if __name__ == "__main__":
    t0 = time.time()
    B = cv2.BFMatcher(cv2.NORM_L2)
    K = [(0, np.eye(3), *feats(0, m0))]
    H = np.full((N, 3, 3), np.nan)
    H[0] = np.eye(3)
    n = np.zeros(N, int)
    e = np.full(N, np.nan)
    last = np.eye(3)
    for f in range(1, N):
        if 560 <= f < 800:
            continue
        p, d = feats(f)
        best = (0, None, None)
        for kf, Hk, pk, dk in K[-1:] + K[:1] + K[-4:-1]:
            if dk is None or d is None or len(d) < 8:
                continue
            q = B.knnMatch(d.astype(np.float32), dk.astype(np.float32), k=2)
            g = [(a.queryIdx, a.trainIdx) for a, b in q if a.distance < 0.8 * b.distance]
            if len(g) < 12:
                continue
            i, j = np.array(g).T
            A = cv2.perspectiveTransform(pk[j][None], Hk.astype(np.float64))[0]
            h, ok = cv2.findHomography(p[i], A, cv2.USAC_MAGSAC, 1.6, maxIters=6000, confidence=0.9999)
            if h is None:
                continue
            c = int(ok.sum())
            if c > best[0] and 0.5 < np.linalg.det(h[:2, :2]) < 2:
                r = cv2.perspectiveTransform(p[i][None], h)[0] - A
                best = (c, h, float(np.sqrt((r[ok[:, 0] > 0] ** 2).sum(1).mean())))
            if best[0] > 120:
                break
        if best[1] is None or best[0] < 14:
            continue
        H[f], n[f], e[f] = best[1], best[0], best[2]
        if f - K[-1][0] >= 25 and best[0] > 45:
            w = cv2.warpPerspective(m0, np.linalg.inv(best[1]), (626, 360))
            K.append((f, best[1], *feats(f, w)))
        if f % 100 == 0:
            print(f, "inliers", n[f], "rms", round(e[f], 2), "keys", len(K), round(time.time() - t0), "s", flush=True)
    np.savez(R + "ref/track.npz", H=H, n=n, e=e, keys=[k[0] for k in K])
    ok = np.isfinite(H[:, 0, 0])
    print("solved", ok.sum(), "of", N, "median inliers", np.median(n[ok]), "rms", np.nanmedian(e))
    b = np.where(~ok)[0]
    print("gaps", [(int(q[0]), int(q[-1])) for q in np.split(b, np.where(np.diff(b) > 1)[0] + 1)])
