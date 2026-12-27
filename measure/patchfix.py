"""Tones of the patches: cells where one of the two tones was never seen came out black -> taken from their surroundings. patchfix.py file.npz"""

import sys, numpy as np, cv2
from scipy.ndimage import median_filter

z = dict(np.load(sys.argv[1]))
for n in "nf":
    T, K = z["T" + n].astype(np.float32), z["K" + n]
    bad_ = []
    for j in range(len(T)):
        k = cv2.resize(K[j].astype(np.float32) / 255, T.shape[:1:-1], interpolation=cv2.INTER_AREA)
        L0, L1 = T[j, :3].mean(0), T[j, 3:].mean(0)
        g = lambda a, m, s: cv2.GaussianBlur(a * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-6)
        m = (k > 0.3).astype(np.float32)
        r0, r1 = median_filter(np.where(m > 0, L0, np.median(L0[m > 0]) if m.any() else 0), 21), median_filter(
            np.where(m > 0, L1, np.median(L1[m > 0]) if m.any() else 0), 21
        )
        b = (L0 < 0.25 * r0) | (L1 < 0.3 * r1) | (L0 < 0.008) | (L1 > 4.5 * r1) | (L1 < L0 * 0.98)
        b = cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ok = (~b).astype(np.float32)
        bad_.append(float((b & (m > 0)).sum() / max(m.sum(), 1)))
        for c in range(6):
            f = np.zeros_like(L0)
            w = np.zeros_like(L0)
            for s in (1.5, 4.0, 12.0, 40.0):
                q = cv2.GaussianBlur(ok, (0, 0), s)
                u = np.clip(q / 0.15, 0, 1) * (1 - w)
                f += u * g(T[j, c], ok, s)
                w += u
            T[j, c] = np.where(b, f / np.maximum(w, 1e-3), T[j, c])
    z["T" + n] = T.astype(np.float16)
    print(n, "repaired share per key", np.round(bad_, 3)[:80])
np.savez_compressed(sys.argv[1], **z)
