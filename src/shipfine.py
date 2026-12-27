"""Small corrections on the ship in the compositing, measured beside the clip (qa/coverdist.py, qa/covermeas.py): light over the gun cover from top to bottom, the barrel, the black rubber edge of the gun deck,
dark rails and wires, and the thin white water that runs over the foredeck in the last eight seconds (decksheen.py -> ref/decksheen.npz, a map of cover in ship axes).
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, json, numpy as np, torch, torch.nn.functional as TF

D = "cuda"
R = PROJ
sm = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
_c = {}
REG = (
    json.load(open(R + "ref/shipreg.json")) if os.path.exists(R + "ref/shipreg.json") else {}
)  # factor by region and frame: top / low = gun cover above / below, box = lid of the locker, side = its sides, deck = gun deck
BAR = [0.76, 0.74, 0.69]
EDGE = 0.06
WIRE = 0.46
t3 = lambda v: torch.tensor(v, device=D, dtype=torch.float32)
tab = lambda f, n: t3([float(np.interp(f, [q[0] for q in REG[n]], [q[1][i] for q in REG[n]])) for i in range(3)]) if n in REG else t3([1.0, 1.0, 1.0])
mx = lambda a, r: TF.max_pool2d(a[None, None], 2 * r + 1, 1, r)[0, 0]


def noise():
    if "n" not in _c:
        g = torch.Generator(device=D).manual_seed(33)
        q = torch.fft.fftfreq(256, 1 / 256, device=D)
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        n = torch.fft.ifft2(
            torch.fft.fft2(torch.randn(256, 256, generator=g, device=D)) * torch.where((r >= 1) & (r < 14), r.clamp(min=1) ** -1.3, 0 * r)
        ).real
        _c["n"] = TF.pad((n / n.std())[None, None], (1, 1, 1, 1), mode="circular")
    return _c["n"]


def tx(u, v):
    return TF.grid_sample(
        noise(),
        torch.stack([((u - torch.floor(u)) * 256 + 1.5) / 258 * 2 - 1, ((v - torch.floor(v)) * 256 + 1.5) / 258 * 2 - 1], -1)[None],
        align_corners=False,
    )[0, 0]


def ship(rw, Z, eye, S, M, G):
    return (rw * Z[..., None] + t3(np.asarray(eye - S, np.float32))) @ t3(np.asarray(M, np.float32)) + t3(np.asarray(G, np.float32))


def apply(out, shp, Q, Zs, f, kk, col):
    """Q: place of every picture point in ship axes, col: light of white water here"""
    x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
    s = shp[..., 0]
    on = s > 0.3
    c = (on & (y < 1.35) & (x > 4.2) & (x < 9.6) & (z > 2.62) & (z < 6.5)).float() * sm((z - 2.62) / 0.25)
    bar = (on & (y < 1.0) & (x > 7.25) & (x < 13.5) & (z > 3.55) & (z < 5.2)).float() * sm((x - 7.25) / 0.5)
    c = c * (1 - bar)
    u = sm((z - 3.05) / 1.05)[..., None]
    k = tab(f, "low") * (1 - u) + tab(f, "top") * u
    out = out * (1 + (c * s)[..., None] * (k - 1)) * (1 + (bar * s)[..., None] * (t3(BAR) - 1))
    lk = on & (x > 4) & (x < 8.3) & (y > 0.5) & (y < 2.7)
    b = lk & ((z - 2.84).abs() < 0.07)
    d_ = lk & (z > 2.36) & (z <= 2.77)
    g_ = on & ((z - 2.32).abs() < 0.09) & (x < 10.3) & ~b & ~d_
    for n, m in (("box", b), ("side", d_), ("deck", g_)):
        out = out * (1 + (m.float() * s)[..., None] * (tab(f, n) - 1))
    yl = (g_ & (x < 8.6) & (out[..., 0] > 1.38 * out[..., 2])).float()
    r = max(2, int(round((12.5 if f > 726 else 6.5) * kk)))  # the warning arc on the gun deck: yellow stronger, black paint between the yellow fields
    if float(yl.sum()) > 40 * kk:
        cl = -mx(-mx(yl, r), r) * g_
        q_ = lambda m, w_: TF.avg_pool2d(m[None, None], 2 * w_ + 1, 1, w_)[0, 0] if w_ > 0 else m
        bk = q_(cl * (1 - mx(yl, max(1, int(round(0.3 * kk))))), int(round(kk * 0.4)))
        out = out * (1 - 0.80 * (bk * s)[..., None])
        out = out * (1 + (q_(yl, int(round(kk * 0.3))) * s)[..., None] * (t3([0.94, 1.05, 0.60]) - 1))
    Zf = torch.where(Zs > 0.05, Zs, 0 * Zs + 1e4)
    r = max(1, int(round(1.6 * kk)))
    e = (on & (z > 2.22) & (z < 2.52) & (Zs > 3.0) & (mx(Zf, r) > Zf + 1.4)).float()  # near side of the step down to the foredeck
    iv = 1.0 / Zf.clamp(min=0.5)
    q = max(1, int(round(2.3 * kk)))
    op = mx(-mx(-iv, q), q)
    th = (on & (iv > op * 1.10) & (Zs < 24) & (Zs > 3.0)).float() * (1 - c.sign()) * (1 - e)
    a = 1 - (1 - (1 - EDGE) * e) * (1 - (1 - WIRE) * th)
    g = max(1, int(round(kk * 0.5)))
    a = TF.avg_pool2d(a[None, None], 2 * g + 1, 1, g)[0, 0] if kk > 1.5 else a
    out = out * (1 - a[..., None])
    if f > 1036:
        if "w" not in _c:
            fn = R + "ref/decksheen.npz"
            _c["w"] = dict(np.load(fn)) if os.path.exists(fn) else None
        w = _c["w"]
        if w is not None and w["f"][0] <= f <= w["f"][-1]:
            i = int(np.clip(np.searchsorted(w["f"], f) - 1, 0, len(w["f"]) - 2))
            v = (f - w["f"][i]) / (w["f"][i + 1] - w["f"][i])
            C = t3(w["C"][i].astype(np.float32) * (1 - v) + w["C"][i + 1].astype(np.float32) * v)[None, None] / 255
            n, m = C.shape[2:]
            u_, v_ = (x - float(w["x"][0])) / float(w["x"][1] - w["x"][0]), (y - float(w["y"][0])) / float(w["y"][1] - w["y"][0])
            C = TF.grid_sample(C, torch.stack([(v_ + 0.5) / m * 2 - 1, (u_ + 0.5) / n * 2 - 1], -1)[None], align_corners=False)[0, 0]
            t = f / 29.921
            n_ = (
                0.80 * tx((x + 2.2 * t) / 11.0 + 0.1, y / 5.5 + 0.05 * torch.sin(x * 0.7)) + 0.50 * tx((x + 3.0 * t) / 6.0 + 0.6, y / 2.8 + 0.2)
            ) / 0.94
            p = (C / 0.32).clamp(1e-4, 0.97)
            q = 2**0.5 * torch.erfinv(1 - 2 * p)
            lt_ = float(np.interp(f, [1236, 1262], [0, 1]))
            c = (
                (0.60 + 0.32 * lt_) * sm((n_ + 0.55 * lt_ - q) / (2.0 + 1.1 * lt_) + 0.5) * sm(C / 0.030)
            )  # the map says how much white lies where, the streaks running aft are my own
            d = (c * (on & (z > -0.12) & (z < 0.10) & (x > 10.5) & (x < 24.6)) * s)[..., None]
            co = col.mean() * t3([0.93, 1.0, 1.07])
            out = out + (co - out).clamp(min=0) * d
    return out
