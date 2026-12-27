"""Outline of the dark wiper and of the window post in every frame of the original where they are seen -> ref/wiper.npz (rows of left and right edges), qa/wiper.jpg"""

import cv2, numpy as np

F = [f for a, b in ((68, 73), (88, 93), (218, 223), (238, 243), (343, 348), (361, 366), (460, 494)) for f in range(a, b + 1)]
O = {}
R = []
for f in F:
    im = cv2.imread(f"ref/f/{f+1:04d}.png").astype(np.float32)
    m = (im.max(2) < 52).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    rows = np.full((360, 2), np.nan)
    best = 0
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 500 and h > 40 and not (x > 585 and f >= 470) and a > best:
            best = a
            q = lab == i
            rows[:] = np.nan
            ys = np.where(q.any(1))[0]
            rows[ys, 0] = [np.where(q[t])[0][0] for t in ys]
            rows[ys, 1] = [np.where(q[t])[0][-1] for t in ys]
    post = np.full(360, np.nan)
    if f >= 470:
        d = im.max(2) < 60
        t = d[:, 560:]
        e = np.array([626 - (np.argmin(r[::-1]) if not r.all() else 66) if r[-3:].all() else np.nan for r in t])
        post = e
    if best:
        O[f] = rows
        ok = np.isfinite(rows[:, 0])
        print(
            f,
            "area",
            best,
            "rows",
            ok.sum(),
            "top",
            rows[ok][0],
            "bottom",
            rows[ok][-1],
            np.where(ok)[0][[0, -1]],
            "post",
            np.nanmedian(post) if np.isfinite(post).any() else None,
        )
    else:
        print(f, "none", "post", np.nanmedian(post) if np.isfinite(post).any() else None)
np.savez("ref/wiper.npz", f=np.array(list(O)), e=np.stack(list(O.values())))
