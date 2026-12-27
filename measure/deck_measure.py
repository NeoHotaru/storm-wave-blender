"""White water on the foredeck, 784-1140: where it lies in the original, as maps in ship axes. -> ref/deckfoam.npz: C[t, x, y] cover 0-1, f, level (m above deck)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, numpy as np, cv2

sys.path.insert(0, (PROJ + "src"))
import seacam
from concurrent.futures import ThreadPoolExecutor

R = PROJ
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
GAIN = np.array(
    [
        (0, 1, 1, 1),
        (560, 1, 1, 1),
        (725, 0.50, 0.61, 0.71),
        (930, 0.53, 0.63, 0.72),
        (975, 0.60, 0.69, 0.76),
        (1030, 0.72, 0.78, 0.83),
        (1100, 0.82, 0.85, 0.88),
        (1301, 0.84, 0.87, 0.89),
    ],
    float,
)
LV = np.array(
    [
        (780, 1.45),
        (800, 1.30),
        (815, 1.02),
        (830, 0.74),
        (845, 0.55),
        (860, 0.42),
        (875, 0.34),
        (890, 0.28),
        (920, 0.20),
        (950, 0.15),
        (985, 0.10),
        (1031, 0.05),
        (1060, 0.03),
        (1140, 0.015),
    ],
    float,
)
X = np.arange(10.6, 24.6, 0.1)
Y = np.arange(-4.8, 4.85, 0.1)
XX, YY = np.meshgrid(X, Y, indexing="ij")
z = np.load((HEAVY + "ship/collision.npz"), allow_pickle=True)
NM = [str(n) for n in z["names"]]
B = [(z[f"v{i}"].astype(float), z[f"f{i}"]) for i, n in enumerate(NM) if not any(k in n.lower() for k in ("hull", "bulkhead"))]


def one(f):
    eye, A, S, M = seacam.cam(f)
    lv = np.interp(f, LV[:, 0], LV[:, 1])
    pr = lambda p: (lambda q: (506.6 * q[..., 0] / q[..., 2] + 312.5, 506.6 * q[..., 1] / q[..., 2] + 179.5, q[..., 2]))(
        ((p - seacam.G) @ M.T + S - eye) @ A.T
    )
    u, v, w = pr(np.stack([XX, YY, 0 * XX + lv], -1))
    im = cv2.imread(R + f"ref/f/{f+1:04d}.png")[..., ::-1] / 255.0
    c = (lin(im) / np.array([np.interp(f, GAIN[:, 0], GAIN[:, i]) for i in (1, 2, 3)])).astype(np.float32)
    m = np.zeros((360, 626), np.uint8)
    for vv, ff in B:
        k = vv[:, 2] > lv - 0.05
        if not k.any():
            continue
        a, b, d = pr(vv)
        T = np.stack([a, b], 1)[ff]
        ok = (d[ff] > 0.3).all(1) & (vv[ff][:, :, 2].max(1) > lv)
        [cv2.fillConvexPoly(m, t, 255) for t in np.round(T[ok]).astype(np.int32)]
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    sm = lambda a: cv2.remap(a, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    g = sm(c[..., 0] * 0.3 + c[..., 1] * 0.7)
    vis = (sm(m.astype(np.float32)) < 20) & (u > 3) & (u < 622) & (v > 3) & (v < 356) & (w > 0.5)
    return g, vis


def width(x, lv):
    return np.interp(
        x, [10.6, 12, 13, 14, 15, 16, 18, 20, 21, 22, 23, 23.7, 24.3], [4.75, 4.5, 4.25, 4.0, 3.74, 3.44, 2.82, 2.22, 1.88, 1.45, 0.85, 0.3, 0.0]
    ) + np.where(
        x > 14.6, 0.38 * lv, 0
    )  # half width inside the bulwark at height lv


ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
if __name__ == "__main__":
    F = [f for f in range(784, 1141) if not 926 < f < 968]
    J = np.arange(780, 1144, 3)
    with ThreadPoolExecutor(6) as ex:
        Q = list(ex.map(one, F))
    FA = np.array(F)
    G = np.stack([np.where(v, g, np.nan) for g, v in Q])
    C = []
    for j in J:
        k = np.where(np.abs(FA - j) <= 5)[0]
        if len(k) < 3:
            k = np.argsort(np.abs(FA - j))[:5]
        with np.errstate(all="ignore"):
            h = np.nanmedian(G[k], 0)
        lv = np.interp(j, LV[:, 0], LV[:, 1])
        dk = np.interp(j, [784, 860, 900, 985, 1031, 1140], [0.30, 0.30, 0.33, 0.26, 0.20, 0.20])
        wh = np.interp(j, [784, 860, 900, 985, 1031, 1140], [0.62, 0.66, 0.62, 0.60, 0.60, 0.58])
        c = np.clip((h - dk) / (wh - dk), 0, 1)
        ins = np.abs(YY) < width(XX, lv) - 0.05
        c[~ins] = np.nan
        bad = ~np.isfinite(c)
        w = cv2.GaussianBlur((~bad).astype(np.float32), (0, 0), 5) + 1e-4
        fill = cv2.GaussianBlur(np.nan_to_num(c).astype(np.float32), (0, 0), 5) / w
        c = np.where(bad, fill, c).astype(np.float32)
        c = cv2.medianBlur((np.clip(c, 0, 1) * 255).astype(np.uint8), 5) / 255.0
        full = np.maximum(ss(13.4, 14.8, XX + 0.25 * YY), ss(1.2, -0.6, YY))
        full = np.where(j < 806, 1.0, full)
        full = full + (1 - full) * ss(842, 806, j)  # the solid white slab of the first seconds: everything before the step in front of the gun deck
        a = float(ss(968, 912, j))
        c = np.maximum(c, full * a) if j < 912 else np.maximum(c, full * a * (0.35 + 0.65 * c))
        C.append(cv2.GaussianBlur(c, (0, 0), 0.7))
    C = np.stack(C).astype(np.float32)
    C = (np.concatenate([C[:1], C[:-1]]) + 2 * C + np.concatenate([C[1:], C[-1:]])) / 4
    np.savez_compressed(R + "ref/deckfoam.npz", C=(C * 255).astype(np.uint8), f=J, level=np.interp(J, LV[:, 0], LV[:, 1]), x=X, y=Y)
    print("slices", len(J), "mean cover", {int(a): round(float(b), 2) for a, b in zip(J[::8], C.mean((1, 2))[::8])})
    pic = [np.pad(cv2.resize((c[::-1, ::-1] * 255).astype(np.uint8), None, fx=1.5, fy=1.5), 3, constant_values=90) for c in C[2::6]]
    [cv2.putText(p, str(int(j)), (6, 16), 0, 0.45, 160, 1) for p, j in zip(pic, J[2::6])]
    n = 10
    pic += [pic[0] * 0] * (-len(pic) % n)
    cv2.imwrite(R + "qa/deckfoam.jpg", np.vstack([np.hstack(pic[i : i + n]) for i in range(0, len(pic), n)]))
