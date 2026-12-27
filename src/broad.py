"""Broad light, clip against film: 12 x 7 fields over the picture, ship and everything else kept apart, every third frame of 0-563 and 744-1300, calm over time.
Only how light a field of some 50 points of the clip is on the whole goes into the film (at most a third lighter or darker), nothing smaller.
 python broad.py measure [again]   -> ref/broad.npz (again: on top of what is there)"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ
NX, NY = 12, 7
FR = list(range(0, 564, 3)) + list(range(744, 1301, 3))
WIPE = ((67, 74), (87, 93), (217, 224), (237, 244), (341, 348), (360, 367), (460, 492))
_c = {}


def fields(p, m):  # mean of picture p inside mask m around the middle of every field
    G = lambda a: cv2.GaussianBlur(cv2.copyMakeBorder(a, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=0), (0, 0), 30.0)[60:-60, 60:-60]
    ys, xs = [((np.arange(n) + 0.5) * L / n).astype(int) for n, L in ((NY, 360), (NX, 626))]
    c = G(m.astype(np.float32))
    q = np.dstack([G(p[..., i] * m) for i in range(3)]) / np.maximum(c, 1e-4)[..., None]
    return q[np.ix_(ys, xs)], c[np.ix_(ys, xs)]


def measure(again=None, skip="0,0"):
    os.environ["DOWN"] = "3"
    os.environ["NOBROAD"] = "0" if again else "1"
    import yuv, torch, comp, final, seamask
    from glass import Glass, POST
    from scipy.ndimage import gaussian_filter1d as gf

    rd = yuv.Reader(R_ + "ref/orig.mp4")
    G = Glass(640)
    F, L = [], []
    x = np.arange(626)[None]
    s0, s1 = [int(v) for v in skip.split(",")]
    for f in FR:
        if any(a <= f <= b for a, b in WIPE) or s0 < f < s1:
            continue
        v = rd(f)[:360, :626].astype(np.float32)
        with torch.no_grad():
            m = np.clip((G.shoot(f, final.scene((HEAVY + "r1920"), f), grain=0.0) * 255).cpu().numpy()[..., ::-1], 0, 255).astype(np.float32)
        m = cv2.resize(m, (626, 360), interpolation=cv2.INTER_AREA)
        sh = seamask.mask(f, 0).astype(np.uint8)
        post = (x > float(np.interp(f, *POST[0])) - 7) & (478 < f < 570)
        k = np.ones((5, 5), np.uint8)
        o = []
        for w in (cv2.erode(sh, k) > 0, cv2.dilate(sh, k) == 0):
            w = (w & ~post).astype(np.float32)
            (a, c), (b, _) = fields(v, w), fields(m, w)
            g = 2.2 * np.log((a + 6.0) / (b + 6.0))
            gl = g @ np.array([0.114, 0.587, 0.299])
            o.append((gl[..., None] + 0.5 * (g - gl[..., None])) * (c / (c + 0.04))[..., None])
        F.append(f)
        L.append(np.stack(o))
        (print(f, "mean |log| ship %.3f water %.3f" % tuple(np.abs(q).mean() for q in o), flush=True) if len(F) % 20 == 1 else None)
    F = np.array(F)
    L = np.stack(L).astype(np.float32)
    fn = R_ + "ref/broad.npz"
    g = np.stack([np.stack([np.interp(FR, F, L[:, s, y, x_, c]) for s in range(2) for y in range(NY) for x_ in range(NX) for c in range(3)], -1)])[
        0
    ].reshape(len(FR), 2, NY, NX, 3)
    FRa = np.array(FR)
    for w in (FRa < 600, FRa > 600):
        g[w] = gf(g[w], 2.2, axis=0, mode="nearest")
    if again:
        g[(FRa > s0) & (FRa < s1)] = 0
        g = np.load(fn)["g"] + 0.9 * g
    np.savez_compressed(fn, f=FRa, g=np.clip(g, -0.72, 0.72).astype(np.float32))
    print("written; mean |log| ship %.3f water %.3f" % (np.abs(L[:, 0]).mean(), np.abs(L[:, 1]).mean()))


def seg(a, b, n="2"):
    """frames a..b alone, measured again from nothing in n rounds (the white water after the hit, after.py): ship = what stands in front of the white water. Only these rows of the table change."""
    os.environ["DOWN"] = "3"
    os.environ["NOBROAD"] = "0"
    import yuv, torch, comp, final, seamask, broad as B_
    from glass import Glass
    from scipy.ndimage import gaussian_filter1d as gf

    a, b = int(a), int(b)
    G = Glass(640)
    fn = R_ + "ref/broad.npz"
    T = dict(np.load(fn))
    fr = [int(v) for v in T["f"] if a <= v <= b]
    i0 = int(np.searchsorted(T["f"], fr[0]))
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    V = {f: rd(f)[:360, :626].astype(np.float32) for f in fr}
    g0 = T["g"].astype(np.float32).copy()
    g = g0.copy()
    g[i0 : i0 + len(fr)] = 0
    k = np.ones((5, 5), np.uint8)
    for r in range(int(n)):
        B_._c["z"] = dict(f=T["f"], g=g.copy())
        L = []
        for f in fr:
            with torch.no_grad():
                m = np.clip((G.shoot(f, final.scene((HEAVY + "r1920"), f), grain=0.0) * 255).cpu().numpy()[..., ::-1], 0, 255).astype(np.float32)
            m = cv2.resize(m, (626, 360), interpolation=cv2.INTER_AREA)
            sh = seamask.mask(f, 0).astype(np.uint8)
            h = comp._g.get("hard")
            if h is not None and h[0] == f and f < 820:
                sh = (cv2.resize(h[1].float().cpu().numpy()[:368], (626, 360), interpolation=cv2.INTER_AREA) > 0.4).astype(np.uint8)
            o = []
            for w in (cv2.erode(sh, k) > 0, cv2.dilate(sh, k) == 0):
                w = w.astype(np.float32)
                (p, c), (q, _) = fields(V[f], w), fields(m, w)
                u = 2.2 * np.log((p + 6.0) / (q + 6.0))
                ul = u @ np.array([0.114, 0.587, 0.299])
                o.append((ul[..., None] + 0.8 * (u - ul[..., None])) * (c / (c + 0.04))[..., None])
            L.append(np.stack(o))
        L = np.stack(L)
        print("round", r, "mean |log| ship %.3f water %.3f" % (np.abs(L[:, 0]).mean(), np.abs(L[:, 1]).mean()), flush=True)
        g[i0 : i0 + len(fr)] = np.clip(g[i0 : i0 + len(fr)] + (1.0 if r == 0 else 0.9) * gf(L, 1.5, axis=0, mode="nearest"), -0.72, 0.72)
    e = (np.array(fr) < b).astype(float)[:, None, None, None, None] if b in T["f"] else 1.0
    g[i0 : i0 + len(fr)] = g[i0 : i0 + len(fr)] * e + g0[i0 : i0 + len(fr)] * (1 - e)
    np.savez_compressed(R_ + "ref/broad_tmp.npz", f=T["f"], g=g.astype(np.float32))
    os.replace(R_ + "ref/broad_tmp.npz", fn)
    print("written")


ON = ([-1, 0, 560, 564, 746, 756, 1300, 1301], [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0])


def paint(out, ship, f, kk):
    """out: linear picture; ship: 1 on the ship and the water on its decks"""
    en = float(np.interp(f, *ON))
    if en <= 0 or os.environ.get("NOBROAD") == "1" or not os.path.exists(R_ + "ref/broad.npz"):
        return out
    import torch, wsplat

    TF = torch.nn.functional
    H, W = ship.shape
    if "z" not in _c:
        _c["z"] = dict(np.load(R_ + "ref/broad.npz"))
    z = _c["z"]
    j = z["f"].astype(float)
    i = int(np.clip(np.searchsorted(j, f, "right") - 1, 0, len(j) - 2))
    u = float(np.clip((f - j[i]) / (j[i + 1] - j[i]), 0, 1))
    g = torch.tensor(np.ascontiguousarray((z["g"][i] * (1 - u) + z["g"][i + 1] * u)[..., ::-1]), device=out.device).permute(0, 3, 1, 2)
    h = int(round(360 * kk))
    w = int(round(626 * kk))
    q = TF.interpolate(
        TF.pad(g, (1, 1, 1, 1), mode="replicate"), size=(int(h * (NY + 2) / NY), int(w * (NX + 2) / NX)), mode="bicubic", align_corners=False
    )
    y0, x0 = (q.shape[2] - h) // 2, (q.shape[3] - w) // 2
    q = q[:, :, y0 : y0 + h, x0 : x0 + w]
    q = TF.pad(q, (0, max(0, W - w), 0, max(0, H - h)), mode="replicate")[:, :, :H, :W]
    s = wsplat.blurk(ship.float()[None, None], 0.6 * kk)[0]
    return out * torch.exp((q[0] * s + q[1] * (1 - s)) * en).permute(1, 2, 0)


if __name__ == "__main__":
    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    dict(measure=measure, seg=seg)[sys.argv[1]](*sys.argv[2:])
