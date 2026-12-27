"""Thin white water and wet sheen on the foredeck in the last eight seconds: where the deck of the clip is lighter than my deck without it, as a map of cover in ship axes (10 cm, every 3 frames, drops on the window removed by a median over time).
live pictures of my film without it first:  LOOK=dcls live.py 1040 1300 3 ds0   ->  decksheen.py ds0  -> ref/decksheen.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys

sys.path.insert(0, (PROJ + "src"))
from deck_measure import *
import glob, os

t = sys.argv[1]
P = {int(os.path.basename(p)[:4]): p for p in glob.glob(f"{HEAVY}look/{t}/*.npy")}
W3 = np.array([0.3, 0.59, 0.11], np.float32)


def grid(f, im):
    """picture (626 x 360, BGR 0-255) -> linear light on the deck in ship axes, visible or not"""
    eye, A, S, M = seacam.cam(f)
    pr = lambda p: (lambda q: (506.6 * q[..., 0] / q[..., 2] + 312.5, 506.6 * q[..., 1] / q[..., 2] + 179.5, q[..., 2]))(
        ((p - seacam.G) @ M.T + S - eye) @ A.T
    )
    u, v, w = pr(np.stack([XX, YY, 0 * XX + 0.02], -1))
    m = np.zeros((360, 626), np.uint8)
    for vv, ff in B:
        if not (vv[:, 2] > 0.06).any():
            continue
        a, b, d = pr(vv)
        T = np.stack([a, b], 1)[ff]
        ok = (d[ff] > 0.3).all(1) & (vv[ff][:, :, 2].max(1) > 0.06)
        [cv2.fillConvexPoly(m, q, 255) for q in np.round(T[ok]).astype(np.int32)]
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    s = lambda a: cv2.remap(a, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    g = s((lin(im[..., ::-1] / 255.0) @ W3).astype(np.float32))
    vis = (s(m.astype(np.float32)) < 20) & (u > 3) & (u < 622) & (v > 3) & (v < 356) & (w > 0.5)
    return np.where(vis, g, np.nan)


if __name__ == "__main__":
    eye, A, S, M = seacam.cam(1240)
    d = np.array([(402.0 - 312.5) / 506.6, (241.0 - 179.5) / 506.6, 1.0]) @ A @ M
    e = (eye - S) @ M + seacam.G
    k = -e[2] / d[2]
    mk = e + k * d
    ring = np.hypot(XX - mk[0], YY - mk[1]) < 0.95
    ins = np.abs(YY) < width(XX, 0.02) - 0.10
    F = [f for f in range(1036, 1301)]
    with ThreadPoolExecutor(6) as ex:
        C_ = np.stack(list(ex.map(lambda f: grid(f, cv2.imread(R + f"ref/f/{f+1:04d}.png")[:360, :626]), F)))
        J = sorted(P)
        M_ = np.stack(list(ex.map(lambda f: grid(f, np.load(P[f])), J)))
    FA = np.array(F)
    JA = np.array(J)
    T_ = np.arange(1041, 1301, 3)
    out = []
    for j in T_:
        with np.errstate(all="ignore"):
            h = np.nanmedian(C_[np.abs(FA - j) <= 3], 0)
            m = np.nanmedian(M_[np.abs(JA - j) <= 5], 0)
        c = (h - m - 0.010) / np.maximum(0.72 - m, 0.15)
        c[~ins | ring] = np.nan
        bad = ~np.isfinite(c)
        w = cv2.GaussianBlur((~bad).astype(np.float32), (0, 0), 3) + 1e-4
        fill = cv2.GaussianBlur(np.nan_to_num(c).astype(np.float32), (0, 0), 3) / w
        c = np.where(bad, fill, c).astype(np.float32)
        c[~ins] = 0
        c = np.clip(c, 0, 1)
        c = cv2.medianBlur((c * 255).astype(np.uint8), 3) / 255.0
        out.append(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 2.0))
    C = np.stack(out)
    C = (np.concatenate([C[:1], C[:-1]]) + 2 * C + np.concatenate([C[1:], C[-1:]])) / 4
    C *= np.interp(T_, [1041, 1056], [0, 1])[:, None, None]
    np.savez_compressed(R + "ref/decksheen.npz", C=(np.clip(C, 0, 1) * 255).astype(np.uint8), f=T_, x=X, y=Y)
    print("slices", len(T_), "mean cover", {int(a): round(float(b), 3) for a, b in zip(T_[::6], C.mean((1, 2))[::6])})
    pic = [np.pad(cv2.resize((c[::-1, ::-1] * 255).astype(np.uint8), None, fx=1.5, fy=1.5), 3, constant_values=90) for c in C[2::5]]
    [cv2.putText(p, str(int(j)), (6, 16), 0, 0.45, 160, 1) for p, j in zip(pic, T_[2::5])]
    n = 9
    pic += [pic[0] * 0] * (-len(pic) % n)
    cv2.imwrite(R + "qa/decksheen.jpg", np.vstack([np.hstack(pic[i : i + n]) for i in range(0, len(pic), n)]))
