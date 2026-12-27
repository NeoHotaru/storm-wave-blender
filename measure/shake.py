"""Does the ship of the render stand where it stands in the clip? For every frame shift and turn (points of 626 x 360, degrees) that lay the render over the clip, from the edges of the ship alone
shake.py measure [f0 f1] -> ref/shake.npz  f, dx, dy, ro (clip = render moved by dx, dy and turned by ro round the middle of the picture), cc (agreement 0..1); with NOSHAKE=1, that is against the first solve
shake.py fix             -> ref/shakefix.npz  f, v (turn of the phone for ship and sea, 0-571), w (the same for the window)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, numpy as np, cv2

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
R_ = PROJ
B = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def edges(g):
    g = B(g, 1.0)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0, scale=0.125), cv2.Sobel(g, cv2.CV_32F, 0, 1, scale=0.125)
    m = np.sqrt(x * x + y * y)
    return m / (B(m, 14.0) + 1.2)


def pair(mine, mask, clip, M=26):  # -> dx, dy, ro, cc
    a, b = edges(mine), edges(clip)
    w = cv2.erode(mask, np.ones((3, 3), np.uint8))
    w[:4] = 0
    w[-4:] = 0
    w[:, :4] = 0
    w[:, -4:] = 0
    m0 = float((a * w).sum() / max(w.sum(), 1))
    a = a - m0
    p = cv2.copyMakeBorder(b - B(b, 20.0) * 0 - m0, M, M, M, M, cv2.BORDER_CONSTANT, value=0)
    r = cv2.matchTemplate(p, a.astype(np.float32), cv2.TM_CCORR_NORMED, mask=w.astype(np.float32))
    r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, v, _, (i, j) = cv2.minMaxLoc(r)
    q = lambda c: 0.0 if not np.isfinite(c).all() else float(np.clip(0.5 * (c[0] - c[2]) / min(c[0] - 2 * c[1] + c[2], -1e-6), -0.6, 0.6))
    dx = i - M + (q(r[j, i - 1 : i + 2]) if 0 < i < 2 * M else 0)
    dy = j - M + (q(r[j - 1 : j + 2, i]) if 0 < j < 2 * M else 0)
    ro, cc = 0.0, v
    W = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    try:
        c, W2 = cv2.findTransformECC(
            a.astype(np.float32), (b - m0).astype(np.float32), W.copy(), cv2.MOTION_EUCLIDEAN, (3, 60, 1e-5), w.astype(np.uint8), 5
        )
        X = W2 @ np.array([313.0, 180.0, 1.0])
        d = X - [313.0, 180.0]
        t = np.degrees(np.arctan2(W2[1, 0], W2[0, 0]))
        ok = abs(d[0] - dx) < 5 and abs(d[1] - dy) < 5 and abs(t) < 3
        return (float(d[0]), float(d[1]), float(t), float(c)) if ok else (dx, dy, 0.0, -v)
    except cv2.error:
        return dx, dy, 0.0, -v


def fix():
    z = np.load(R_ + "ref/shake.npz")
    f = z["f"]
    q = np.stack([z["dx"], z["dy"], z["ro"]], 1)
    k = (f >= 60) & (f <= 420)
    bias = np.median(q[k], 0)
    print("bias", bias.round(2))
    F = np.arange(0, 1302)
    V = np.zeros((len(F), 3))
    s = f <= 566
    c = q[s] - bias
    F0 = f[s]
    n = np.hypot(c[:, 0], c[:, 1])
    c[:, :2] *= np.clip(1 - 0.25 / np.maximum(n, 1e-6), 0, 1)[:, None]
    c[:, 2] *= np.clip(1 - 0.06 / np.maximum(np.abs(c[:, 2]), 1e-6), 0, 1)
    u = np.stack([np.interp(np.arange(0, 567), F0, c[:, j]) for j in range(3)], 1)
    u = np.concatenate([u, np.repeat(u[563:567].mean(0)[None], 5, 0)])
    V[:572] = np.stack([-u[:, 1] / 506.6, u[:, 0] / 506.6, np.radians(u[:, 2])], 1)
    W = V * np.interp(F, [498, 512], [1.0, 0.0])[:, None]
    np.savez(R_ + "ref/shakefix.npz", f=F.astype(float), v=V, w=W)
    print("largest", np.abs(u).max(0).round(1))


def fix2():  # 830-1300: only the quick part (the slow one belongs to the solve of the second half); needs a measurement made while the correction was still zero there: qa/shake_second.npz
    from scipy.ndimage import gaussian_filter1d as gf, median_filter as mf

    z = np.load(R_ + "qa/shake_second.npz")
    d = {k: v for k, v in np.load(R_ + "ref/shakefix.npz").items()}
    F = np.arange(830, 1301)
    q = np.full((len(F), 3), np.nan)
    c = np.zeros(len(F))
    s = z["f"] >= 830
    i = z["f"][s] - 830
    q[i] = np.stack([z["dx"][s], z["dy"][s], z["ro"][s]], 1)
    c[i] = z["cc"][s]
    bad = (c < 0.28) | (np.hypot(q[:, 0], q[:, 1]) > 12) | ~np.isfinite(q[:, 0])
    q = np.stack([np.interp(F, F[~bad], q[~bad, j]) for j in range(3)], 1)
    h = q - np.stack([gf(mf(q[:, j], 9, mode="nearest"), 4.0, mode="nearest") for j in range(3)], 1)
    n = np.hypot(h[:, 0], h[:, 1])
    h[:, :2] *= np.clip(1 - 0.35 / np.maximum(n, 1e-6), 0, 1)[:, None]
    h[:, 2] *= np.clip(1 - 0.12 / np.maximum(np.abs(h[:, 2]), 1e-6), 0, 1)
    w = np.clip((gf(np.where(bad, 0, c), 1.0) - 0.30) / 0.14, 0, 1) * ~bad * np.clip((F - 830) / 12.0, 0, 1)
    h *= w[:, None]
    v = np.stack([-h[:, 1] / 506.6, h[:, 0] / 506.6, np.radians(h[:, 2])], 1)
    d["v"][830:1301] = v
    d["w"][830:1301] = v
    np.savez(R_ + "ref/shakefix.npz", **d)
    print("second half: rms points", np.sqrt((h**2).mean(0)).round(2), "largest", np.abs(h).max(0).round(1))


if __name__ == "__main__" and sys.argv[1] == "fix":
    fix()
elif __name__ == "__main__" and sys.argv[1] == "fix2":
    fix2()
elif __name__ == "__main__":
    import torch, comp, final, yuv, seacam
    from glass import POST

    f0, f1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1300)
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    O = []
    for f in range(f0, f1 + 1):
        if 566 < f < 740:
            continue
        n = final.runs(f)[-1 if f < 446 else 0][0]
        C, Z, I = comp.load(f"{HEAVY}r1920/{n}/{f:04d}.exr")
        H, W = Z.shape
        kk = W / 626
        c = C[..., :3].clamp(min=0)
        g = c @ torch.tensor([0.2126, 0.7152, 0.0722], device=c.device)
        g = (g / (g + 0.30) * 330.0).cpu().numpy()
        m = (((I - 2).abs() < 0.5) & (Z > 0.1)).float().cpu().numpy()
        h = int(round(H / kk))
        g, m = [cv2.resize(q, (626, h), interpolation=cv2.INTER_AREA)[:360] for q in (g, m)]
        v = rd(f)[:360, :626].astype(np.float32).mean(2)
        w = (m > 0.98).astype(np.float32)
        x = np.arange(626)[None]
        w = w * (x < float(np.interp(f, *POST[0])) - 10) if f < 570 else w
        dark = cv2.dilate((cv2.erode((v < 34).astype(np.uint8), np.ones((9, 9), np.uint8))), np.ones((45, 45), np.uint8))
        w = w * (dark == 0)
        r = pair(g, w, v) if w.sum() > 6000 else (np.nan,) * 3 + (0.0,)
        O.append((f, *r))
        if f % 50 == 0:
            print(f, np.round(r, 2), flush=True)
    O = np.array(O, float)
    np.savez(R_ + ("ref/shake.npz" if len(sys.argv) < 4 else "qa/shake_t.npz"), f=O[:, 0].astype(int), dx=O[:, 1], dy=O[:, 2], ro=O[:, 3], cc=O[:, 4])
    if len(O) < 40:
        [print(int(o[0]), "dx %.1f dy %.1f ro %.2f cc %.2f" % tuple(o[1:])) for o in O]
