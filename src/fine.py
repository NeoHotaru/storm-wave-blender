"""Fine structure of closed white water lying on the sea, for the clean 1080p version: rounded lumps with sharp creases, 60 cm ... 3 cm, lit from the sky, fixed to the water, coarser with distance.
Nothing here comes from the clip: it is smaller than what the small clip can show. foam(out, mask, P, Z, eye, f, kk) -> picture"""

import numpy as np

_c = {}
LAYERS = ((7.3, 0.062, 0.035, True), (31.0, 0.070, 0.17, False))  # tile (m), strength, step towards the eye (m), only in the churned places


def height(N=1024):
    import torch

    TF = torch.nn.functional
    g = torch.Generator(device="cuda").manual_seed(133)
    q = torch.fft.fftfreq(N, 1 / N, device="cuda")
    r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
    h = 0.0
    for lo, hi, am in ((9, 20, 0.8), (20, 42, 1.0), (42, 90, 0.55), (90, 180, 0.30), (180, 360, 0.17)):
        b = torch.fft.ifft2(
            torch.fft.fft2(torch.randn(N, N, generator=g, device="cuda")) * torch.where((r >= lo) & (r < hi), r.clamp(min=1) ** -0.5, 0 * r)
        ).real
        h = h + am * (b / b.std()).abs()
    return (h - h.mean()) / h.std()


def tex(u, v, lv):  # height at u, v (parts of a tile), level lv = blur in doublings
    import torch

    TF = torch.nn.functional
    if "m" not in _c:
        h = height()[None, None]
        _c["m"] = []
        for i in range(6):
            _c["m"].append(TF.pad(h, (2, 2, 2, 2), mode="circular"))
            h = TF.avg_pool2d(h, 2)
    o = 0.0
    uu, vv = u - torch.floor(u), v - torch.floor(v)
    for i, m in enumerate(_c["m"]):
        N = m.shape[-1] - 4
        w = (1 - (lv - i).abs()).clamp(0, 1)
        if float(w.max()) <= 0:
            continue
        o = (
            o
            + w
            * TF.grid_sample(
                m, torch.stack([(uu * N + 2.0) / (N + 4) * 2 - 1, (vv * N + 2.0) / (N + 4) * 2 - 1], -1)[None], align_corners=False, mode="bilinear"
            )[0, 0]
        )
    return o


def foam(out, mask, P, Z, eye, f, kk, amp=None):
    """out linear picture (H, W, 3); mask 0 ... 1 closed white water; P world position of every point, Z distance along the view"""
    import torch

    if float(mask.max()) <= 0.01:
        return out
    amp = 1.0 if amp is None else amp
    e = torch.tensor(np.asarray(eye, np.float32), device=out.device)
    d = e - P
    r = torch.sqrt((d * d).sum(-1)).clamp(min=1.0)
    gr = (d[..., 2].abs() / r).clamp(0.12, 1.0)
    foot = Z.clamp(min=1.0) / (506.6 * kk) / torch.sqrt(gr)
    dx, dy = d[..., 0] / r, d[..., 1] / r
    n = torch.sqrt(dx**2 + dy**2).clamp(min=1e-3)
    dx, dy = dx / n, dy / n
    S = 0.0
    PER = 46.0
    x, y = P[..., 0], P[..., 1]
    wx, wy = tex(x / 71.0 + 0.13, y / 71.0 + 0.41, 0 * x + 3.0) * 0.13, tex(x / 71.0 + 0.57, y / 71.0 + 0.19, 0 * x + 3.0) * 0.13
    rough = tex(x / 58.0 + 0.3, y / 41.0 + 0.7, 0 * x + 3.4)
    rough = 0.22 + 1.35 * (lambda q: q * q * (3 - 2 * q))(((rough + 0.35) / 1.3).clamp(0, 1))  # some places churned, some smooth
    for T, am, dl, md in LAYERS:
        lv = torch.log2((foot / (T / 1024)).clamp(min=1.0)).clamp(0, 5)
        s = 0.0
        w2 = 0.0
        for o in (0.0, 0.5):
            t = f / PER + o
            ph = t % 1.0
            j = int(np.floor(t)) * 0.377 + o * 0.23
            w = 1 - abs(2 * ph - 1)
            u, v = (x + wx) / T + j, (y + wy) / T + 1.7 * j
            h = tex(u, v, lv)
            s = s + w * ((h - tex(u - dx * dl / T, v - dy * dl / T, lv)) * 0.9 + 0.22 * h)
            w2 = w2 + w * w
        S = S + am * (s / np.sqrt(w2)).clamp(-3.0, 3.0) * (1 - ((lv - 2.8) / 2.0).clamp(0, 1)) * (rough if md else 1.0)
    return out * (1 + amp * S * mask)[..., None]
