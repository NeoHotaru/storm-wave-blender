"""The look of the water as this phone shows it, for all frames. Three things, all on my own rendered sea:
detail()  the phone smooths low contrast: small ripples nearby are half as strong as in the render, far waves a little stronger (measured by distance with ripple.py)
crests()  thin white lines where a wave top stands in front of the water behind it: found in the depth of my own surface, broken up by noise that belongs to the place on the water
light()   broad light of water and sky, very coarse (about 14 x 8 patches), measured beside the clip with seamap.py -> ref/seamap.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os, numpy as np, torch, torch.nn.functional as TF, wsplat

D = "cuda"
R = PROJ
LOOK = os.environ.get("LOOK", "dclswpti")
sm = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
_c = {}


def ip(x, xs, ys):  # np.interp on the graphics card
    xs, ys = (torch.tensor(q, device=D, dtype=torch.float32) for q in (xs, ys))
    i = torch.searchsorted(xs, x.contiguous().clamp(xs[0], xs[-1])).clamp(1, len(xs) - 1)
    u = (x.clamp(xs[0], xs[-1]) - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + u * (ys[i] - ys[i - 1])


def noise():  # smooth random field, repeats after 1
    if "n" not in _c:
        g = torch.Generator(device=D).manual_seed(21)
        q = torch.fft.fftfreq(512, 1 / 512, device=D)
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        n = torch.fft.ifft2(
            torch.fft.fft2(torch.randn(512, 512, generator=g, device=D)) * torch.where((r >= 1) & (r < 60), r.clamp(min=1) ** -1.1, 0 * r)
        ).real
        _c["n"] = TF.pad((n / n.std())[None, None], (1, 1, 1, 1), mode="circular")
    return _c["n"]


def tx(u, v):
    return TF.grid_sample(
        noise(),
        torch.stack([((u - torch.floor(u)) * 512 + 1.5) / 514 * 2 - 1, ((v - torch.floor(v)) * 512 + 1.5) / 514 * 2 - 1], -1)[None],
        align_corners=False,
    )[0, 0]


def mblur(x, m, s):
    q = wsplat.blurk(torch.cat([x * m, m], -1).permute(2, 0, 1)[None], s)[0].permute(1, 2, 0)
    return q[..., :-1] / q[..., -1:].clamp(min=1e-3)


LZ = [30, 60, 110, 160, 260]
LATE = {
    802: ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
    813: ([1.0, 0.88, 0.68, 0.70, 0.80], [0.95, 0.80, 0.62, 0.62, 0.66]),
    831: ([1.0, 0.76, 0.62, 0.65, 0.74], [0.90, 0.72, 0.62, 0.62, 0.66]),
    849: ([1.1, 0.68, 0.62, 0.72, 0.90], [1.0, 0.70, 0.63, 0.72, 0.90]),
    867: ([0.88, 0.52, 0.66, 0.75, 0.85], [0.78, 0.50, 0.66, 0.74, 0.84]),
    885: ([0.55, 0.58, 0.80, 0.95, 1.1], [0.56, 0.50, 0.85, 0.95, 1.1]),
    903: ([0.85, 0.78, 0.95, 0.95, 1.0], [0.75, 0.56, 0.90, 0.90, 1.0]),
    930: ([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
    960: ([1.05, 0.74, 0.33, 0.38, 0.50], [1.05, 0.80, 0.50, 0.60, 0.72]),
    1085: ([1.0, 0.70, 0.28, 0.36, 0.45], [1.0, 0.80, 0.45, 0.55, 0.65]),
    1115: ([0.80, 0.63, 0.22, 0.30, 0.38], [0.95, 0.78, 0.40, 0.45, 0.50]),
    1165: ([0.42, 0.28, 0.28, 0.28, 0.32], [0.64, 0.42, 0.42, 0.42, 0.45]),
    1215: ([0.45, 0.48, 0.33, 0.38, 0.45], [0.68, 0.64, 0.52, 0.58, 0.62]),
    1265: ([0.15, 0.12, 0.28, 0.36, 0.48], [0.25, 0.26, 0.50, 0.52, 0.58]),
}  # after the great wave the phone shows the water still smoother (more haze, wet window): frame: factor below 2 px, 2-6 px at these distances (m)
STK = [float(q) for q in os.environ.get("STK", "105,95,1.45").split(",")]  # streaks: from this distance on, over so many metres, strength


def along(x, m, sg, f):  # blur along the horizon of the picture, only over the water
    import seacam

    A = seacam.cam(f)[1]
    dy = -float(A[0, 2]) / float(A[1, 2])
    n = 15
    H, W = x.shape[:2]
    v = torch.cat([x * m, m], -1).permute(2, 0, 1)[None]
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    o = 0.0
    c = 1 / (1 + dy * dy) ** 0.5
    for t in np.linspace(-2.3, 2.3, n):
        o = o + float(np.exp(-0.5 * t * t)) * TF.grid_sample(
            v, torch.stack([(xx + t * sg * c + 0.5) / W * 2 - 1, (yy + t * sg * c * dy + 0.5) / H * 2 - 1], -1)[None], align_corners=False
        )
    o = o[0].permute(1, 2, 0)
    return o[..., :3] / o[..., 3:].clamp(min=1e-3)


def detail(out, sea, w, Zs, kk, f=0, less=None):
    lf = sorted(LATE)
    lt = lambda n: ip(Zs, LZ, [float(np.interp(f, lf, [LATE[k][n][j] for k in lf])) for j in range(len(LZ))])
    s = sea.float()[..., None]
    b1 = mblur(out, s, 1.0 * kk)
    b3 = mblur(out, s, 3.0 * kk)
    b12 = mblur(out, s, 11.0 * kk)
    f3 = ip(Zs, [30, 60, 110, 160, 230, 320, 420], [1.0, 1.0, 1.30, 1.70, 1.80, 1.2, 1.0])[..., None]
    base = (b12 + (b3 - b12) * f3).clamp(min=0)
    f1, f2 = ip(Zs, [30, 60, 110, 160, 260], [0.45, 0.45, 0.70, 1.05, 1.35]), ip(Zs, [30, 60, 110, 160, 260], [0.62, 0.60, 0.95, 1.25, 1.45])
    fo = sm((w - 0.45) / 0.4)
    f1, f2 = f1 + (f1.clamp(min=0.75) - f1) * fo, f2 + (f2.clamp(min=0.85) - f2) * fo
    f1, f2 = f1 * lt(0), f2 * lt(1)
    fine = (b1 - b3) * f2[..., None] + (out - b1) * f1[..., None]
    wf = (sm((Zs - STK[0]) / STK[1]) * sea)[..., None]
    if STK[2] > 0:
        a1 = along(out, s, 3.4 * kk, f)
        hs = (a1 - mblur(a1, s, 3.0 * kk)) * (0.55 * f1 + 0.45 * f2)[..., None]
        detail.rms = [float((q.mean(-1) ** 2 * wf[..., 0]).sum().sqrt()) for q in (fine, hs)]
        fine = fine * (1 - wf) + hs * STK[2] * wf  # far out the foam lies in streaks along the horizon, not in dots
    if less is not None:
        fine = fine * (1 - less)[..., None]  # where the measured threads lie the loose dots step back
    hz = float(np.interp(f, HIT[0], HIT[1]))
    if (
        hz > 0
    ):  # seconds after the hit, wet window: no lace of foam on the open water, only soft long streaks along the horizon; closed white water stays as it is
        w3 = mblur(w[..., None].expand(*w.shape, 3), s, 3.0 * kk)[..., 0]
        so = sm((w3 - 0.46) / 0.22) * (1 - sm((Zs - 45.0) / 25.0))
        mo = s * (1 - so)[..., None]
        q = along(along(out, mo, 3.0 * kk, f), s, 8.0 * kk, f)
        st = q - mblur(q, s, 8.0 * kk)
        lo = mblur(out, mo, 11.0 * kk)
        detail.st = float((st.mean(-1) ** 2 * mo[..., 0]).sum().sqrt())
        u = (hz * (1 - so) * s[..., 0])[..., None]
        return torch.where(
            sea[..., None],
            (base + fine) * (1 - u) + (lo + st * HGN * float(np.interp(f, [800, 850, 868, 900], [1.0, 0.85, 0.50, 0.45])) + fine * 0.12) * u,
            out,
        ).clamp(min=0)
    return torch.where(sea[..., None], base + fine, out).clamp(min=0)


HIT = ([808, 824, 928, 948], [0.0, 1.0, 1.0, 0.0])
HGN = float(os.environ.get("HGN", "1.0"))
CRT = (
    [930, 965, 1085, 1130, 1170, 1195],
    [1.0, 0.22, 0.20, 0.20, 0.28, 0.60],
)  # strength of the lines over the film: behind the second wave the clip shows hardly any


def crests(out, sea, w, Zs, P, eye, f, kk, col, known=None):
    """P: place on the water of every picture point (world)"""
    H, W = Zs.shape
    lz = torch.log(Zs.clamp(min=1.0))
    n = max(1, int(round(kk * 0.7)))
    J = torch.zeros_like(lz)
    J[n:] = lz[:-n] - lz[n:]
    ok = sea.clone()
    ok[n:] &= sea[:-n]
    ok[:n] = False
    flat = n * Zs / (float(eye[2]) * 506.6 * kk)
    S = (J - 2.5 * flat) * ok
    c = (
        sm((S / flat.clamp(min=1e-4) - 0.6) / 3.0)
        * ip(S * 1.0, [0.0, 0.003, 0.012, 0.05], [0.0, 0.12, 0.7, 1.0])
        * ip(Zs, [30, 50, 80, 200, 300, 480], [0.0, 0.5, 0.9, 0.85, 0.5, 0.0])
    )
    x, y = P[..., 0], P[..., 1]
    a = tx(x / 230.0 + 0.1, y / 130.0) * 0.75 + tx(x / 70.0 + 0.4, y / 40.0 + 0.3) * 0.60
    b = tx(x / 34.0, y / 19.0 + 0.7)
    e = tx(x / 26.0 + 0.2, y / 22.0)
    k = sm((a + 0.45 * b + 0.55 * e - 0.05) / 1.1)
    wd = (0.30 * 506.6 / Zs.clamp(min=8.0) * kk).clamp(0.50 * kk, 2.2 * kk) * (0.15 + 1.0 * k + 0.45 * e * k).clamp(0.15, 1.7)
    m = int(3.6 * kk) + 1
    q0 = c * k
    L = q0.clone()  # about .3 m of white water, thicker where the crest breaks, thin towards the ends
    for q in range(1, m):
        L[q:] = torch.maximum(L[q:], q0[:-q] * ((wd[:-q] - q) / (0.35 * kk) + 0.8).clamp(0, 1))
    L = L * sea * (0.85 + 0.30 * e).clamp(0.35, 1.2)
    r_ = max(1, int(3.2 * kk))
    g_ = torch.exp(-0.5 * (torch.arange(-r_, r_ + 1, device=D).float() / (1.5 * kk)) ** 2)
    g_ = g_ / g_.sum()
    L = (TF.conv2d(TF.pad(L[None, None], (r_, r_, 0, 0), mode="replicate"), g_[None, None, None])[0, 0] * 1.25).clamp(0, 1.2)
    L = wsplat.blurk(L[None, None], 0.32 * kk)[0, 0] * sea
    tail = q0.clone()
    m2 = int(9 * kk)  # foam left behind on the slope below the line
    dn = torch.exp(-torch.arange(m2, device=D).float() / (2.6 * kk))
    tail = TF.conv2d(TF.pad(q0[None, None], (0, 0, m2 - 1, 0)), dn.flip(0)[None, None, :, None])[0, 0] / kk
    tail = wsplat.blurk(tail[None, None], 0.8 * kk)[0, 0] * sea * (0.55 + 0.5 * b + 0.35 * e).clamp(0, 1.4)
    wq = w * 1.0
    if STK[2] > 0:
        wq = w + (along(w[..., None].expand(H, W, 3), sea.float()[..., None], 3.4 * kk, f)[..., 0] - w) * sm(
            (Zs - STK[0]) / STK[1]
        )  # no single dots far out
    far = sm((wq - 0.10) / 0.40) * ip(Zs, [110, 190, 420, 560], [0.0, 0.62, 0.55, 0.0])  # closed white water on the far waves
    wc_ = mblur(w[..., None].expand(H, W, 3), sea.float()[..., None], 2.6 * kk)[..., 0]
    op_ = 1 - 0.97 * sm((wc_ - 0.34) / 0.26)
    L, tail = L * op_, tail * op_  # inside closed white water there is no line along the crest
    gn = float(np.interp(f, CRT[0], CRT[1]))
    t = torch.maximum(L * float(os.environ.get("CRG", "1.15")) + tail * 0.20, far * (0.4 + 0.6 * gn)).clamp(0, 0.97)[..., None] * gn
    t = t * (1 - 0.9 * known * (1 - sm((Zs - 120.0) / 60.0)))[..., None] if known is not None else t
    crests.last = t[..., 0]
    return out + (col - out).clamp(min=0) * t


crests.last = None


def light(out, sea, w, a, f, kk, d):
    """d: how far a point lies below the horizon, in pixels of the clip"""
    if "m" not in _c:
        fn = os.environ.get("SEAMAP", R + "ref/seamap.npz")
        _c["m"] = dict(np.load(fn)) if os.path.exists(fn) else None
    m = _c["m"]
    if m is None:
        return out
    i = np.searchsorted(m["f"], f)
    fr = m["f"]
    if f < fr[0] or f > fr[-1]:
        return out
    j = max(i - 1, 0)
    i = min(i, len(fr) - 1)
    u = 0.0 if i == j else (f - fr[j]) / (fr[i] - fr[j])
    u = u if fr[i] - fr[j] < 60 else (0.0 if u < 0.5 else 1.0)
    H, W = sea.shape
    g = [torch.tensor(m[n][j] * (1 - u) + m[n][i] * u, device=D, dtype=torch.float32).permute(2, 0, 1)[None] for n in ("sea", "sky")]
    from seamap import OFS

    r = ip(d, list(OFS), list(range(len(OFS))))
    c = (torch.arange(W, device=D).float() + 0.5).expand(H, W) / W
    g = [
        TF.grid_sample(
            g[0], torch.stack([c * 2 - 1, (r + 0.5) / len(OFS) * 2 - 1], -1)[None], mode="bicubic", align_corners=False, padding_mode="border"
        )[0].permute(1, 2, 0),
        TF.interpolate(g[1], (H, W), mode="bicubic", align_corners=False)[0].permute(1, 2, 0),
    ]
    s = (
        wsplat.blurk(sea.float()[None, None], 0.7 * kk)[0, 0][..., None]
        * (1 - 0.85 * sm((torch.maximum(w, crests.last if crests.last is not None and crests.last.shape == w.shape else 0 * w) - 0.3) / 0.45))[
            ..., None
        ]
    )
    k = (1 - a).clamp(0, 1)
    return out * (1 + (g[0] - 1) * s * (1 - k) + (g[1] - 1) * k)
