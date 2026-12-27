"""Second half (wet window): dense learned matches (LoFTR) to clear key frames of the first half. Adds to ref/track.npz -> ref/track2.npz
python track2.py first last step"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, cv2, numpy as np, torch, kornia.feature as KF
from track import im, m0, R, N

a, b, s = [int(x) for x in sys.argv[1:4]]
D = "cuda"
L = KF.LoFTR(pretrained="outdoor").to(D).eval()
z = np.load(R + "ref/track.npz")
H0 = z["H"]
g = (
    lambda f: torch.tensor(
        cv2.createCLAHE(2.0, (6, 6)).apply(cv2.cvtColor(cv2.resize(im(f), (1000, 576), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)), device=D
    )[None, None].half()
    / 255.0
)
L = L.half()
k = np.array([626 / 1000, 360 / 576])
KEYS = [k_ for k_ in (0, 160, 300, 460, 500) if np.isfinite(H0[k_, 0, 0])]
G = {q: g(q) for q in KEYS}
mask = {q: cv2.warpPerspective(m0, np.linalg.inv(H0[q]), (626, 360)) for q in KEYS}
out = {}
t0 = time.time()
with torch.inference_mode():
    for f in range(a, b, s):
        x = g(f)
        P, Q = [], []
        for q in KEYS:
            r = L({"image0": x, "image1": G[q]})
            p, t, c = [r[n].float().cpu().numpy() for n in ("keypoints0", "keypoints1", "confidence")]
            p, t = p * k, t * k
            i = t.astype(int)
            ok = (c > 0.5) & (mask[q][i[:, 1].clip(0, 359), i[:, 0].clip(0, 625)] > 0)
            P.append(p[ok])
            Q.append(cv2.perspectiveTransform(t[ok][None].astype(np.float64), H0[q])[0] if ok.any() else np.zeros((0, 2)))
        P, Q = np.concatenate(P), np.concatenate(Q)
        if len(P) < 12:
            out[f] = (np.full((3, 3), np.nan), 0, np.nan)
            continue
        h, ok = cv2.findHomography(P, Q, cv2.USAC_MAGSAC, 2.0, maxIters=8000, confidence=0.9999)
        n = 0 if ok is None else int(ok.sum())
        e = np.nan
        if n >= 12:
            e = float(np.sqrt(((cv2.perspectiveTransform(P[None].astype(np.float64), h)[0] - Q)[ok[:, 0] > 0] ** 2).sum(1).mean()))
        out[f] = (h if n >= 12 else np.full((3, 3), np.nan), n, e)
F = sorted(out)
np.savez(R + f"ref/track2_{a}_{b}_{s}.npz", f=F, H=np.stack([out[f][0] for f in F]), n=[out[f][1] for f in F], e=[out[f][2] for f in F])
n = np.array([out[f][1] for f in F])
print(
    round(time.time() - t0), "s;", {f: (out[f][1], None if not np.isfinite(out[f][2]) else round(out[f][2], 2)) for f in F[:: max(1, len(F) // 26)]}
)
