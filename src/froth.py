"""Window under water, frames 564-744: the water and foam that lie on the glass.
Measured from the clip (frothfit.py): light of 14 x 8 fields a frame, strength of the texture in three size bands, place of the black wiper arm (read off by eye, ARM), places of the mirrored lamps.
Computed here: everything finer than a field - puffs of foam pressed on the glass, creases, long streaks, cracks, drops, the ragged rim of water in front of the arm.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import numpy as np, torch, torch.nn.functional as TF, cv2, sys

D = "cuda"
R = PROJ
# black arm: frame -> rows, middle, half width (points of 626 x 360), softness of its edge, strength; rim: right border of the dark water in front of it
ARM = {
    585: ([150, 240, 280, 320, 360], [-60, -24, -8, 8, 21], [22, 23, 24, 24, 25], 2.2, 1.0),
    586: ([-10, 30, 105, 180, 255, 330, 365], [28, 45, 83, 113, 146, 169, 180], [18, 18, 19, 19, 19, 19, 19], 2.2, 1.0),
    587: ([-10, 5, 55, 105, 155, 205, 255, 305, 355], [140, 143, 152, 158, 168, 170, 173, 174, 170], [19] * 9, 2.2, 1.0),
    588: ([-10, 180, 370], [10, 8, 12], [32, 30, 30], 11.0, 1.0),
    590: ([150, 200, 250, 300, 360], [100, 90, 80, 76, 66], [18, 20, 20, 19, 19], 11.0, 0.75),
    591: (
        [-10, 5, 55, 105, 130, 155, 180, 205, 230, 255, 280, 305, 330, 360],
        [34, 36, 37, 48, 58, 65, 74, 90, 103, 119, 130, 138, 145, 154],
        [38, 39, 38, 40, 42, 40, 34, 32, 31, 28, 22, 20, 18, 17],
        7.0,
        1.0,
    ),
    592: ([-10, 5, 55, 105, 155, 205, 255, 305, 360], [126, 127, 130, 138, 143, 138, 131, 121, 114], [28, 28, 22, 21, 22, 18, 15, 18, 18], 5.0, 1.0),
}
RIM = {
    585: ([150, 166, 182, 200, 222, 242, 260, 282, 300, 322, 340, 360], [-20, 4, 30, 43, 51, 52, 58, 75, 86, 98, 108, 112]),
    586: ([0, 30, 60, 100, 130, 180, 200, 225, 245, 265, 290, 310, 330, 360], [108, 100, 110, 124, 142, 160, 182, 205, 194, 200, 200, 206, 232, 238]),
    587: ([0, 30, 55, 80, 100, 115, 130, 160, 185, 200, 215, 235, 360], [180, 178, 194, 205, 200, 232, 248, 248, 243, 236, 194, 190, 188]),
}


def arm_edges(f):
    Y, c, w = [np.array(v, float) for v in ARM[f][:3]]
    y = np.arange(360) + 0.0
    m, h = np.interp(y, Y, c), np.interp(y, Y, w)
    r = m + h
    r = np.maximum(r, np.interp(y, *RIM[f]) * (np.interp(y, *RIM[f]) > r)) if f in RIM else r
    s = (y < Y[0]) & (f in (585, 590))
    return np.where(s, -99.0, m - h), np.where(s, -99.0, r)


from wsplat import blurk

tt = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
ss = lambda x: x * x * (3 - 2 * x)
lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((np.maximum(v, 0) + 0.055) / 1.055) ** 2.4)


def fields(N, g):  # periodic noise maker
    q = torch.fft.fftfreq(N, 1 / N, device=D)
    rr = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)

    def noise(l0, p):
        a = torch.where(rr >= l0, rr.clamp(min=1) ** -p, 0 * rr)
        t = torch.fft.ifft2(torch.fft.fft2(torch.randn(N, N, generator=g, device=D)) * a).real
        return t / t.std()

    return noise


circ = lambda a, s: blurk(TF.pad(a[None, None], (96,) * 4, mode="circular"), s)[0, 0, 96:-96, 96:-96]
wrap = lambda s: TF.pad(((s - s.mean()) / s.std())[None, None], (1, 1, 1, 1), mode="circular")


def plates(
    N, n, r0, r1, seed, warp=8.0, pw=1.7, own=0.55, slope=0.30, shade=1.0, seam=0.8, rough=0.0
):  # periodic tile: flat lumps of foam pressed on the glass, one over the other; each has its own lightness, the upper ones throw a narrow shadow to the lower right, dark seams where they meet
    g = torch.Generator(device=D).manual_seed(seed)
    u = torch.rand(n, 5, generator=g, device=D)
    r = r0 * (r1 / r0) ** (u[:, 0] ** pw)
    cx, cy, z = u[:, 1] * N, u[:, 2] * N, (u[:, 3] - 0.5) * 1.1
    noise = fields(N, g)
    yy, xx = torch.meshgrid(torch.arange(N, device=D).float(), torch.arange(N, device=D).float(), indexing="ij")
    xx, yy = xx + warp * noise(9, 2.3) + 0.45 * warp * noise(36, 1.9), yy + warp * noise(9, 2.3) + 0.45 * warp * noise(36, 1.9)
    h = torch.full((N, N), -0.9 * r0, device=D)
    id_ = torch.zeros((N, N), dtype=torch.long, device=D)
    for i in range(0, n, 20):
        R_ = r[i : i + 20, None, None]
        dx, dy = (xx - cx[i : i + 20, None, None] + N / 2) % N - N / 2, (yy - cy[i : i + 20, None, None] + N / 2) % N - N / 2
        d = (dx * dx + (dy * 1.18) ** 2) / R_**2
        q, j = torch.where(d < 1, R_**0.7 * r0**0.3 * (0.9 * (1 - d) ** 0.35 + z[i : i + 20, None, None]), torch.full_like(d, -99.0)).max(0)
        m = q > h
        h = torch.where(m, q, h)
        id_ = torch.where(m, j + i, id_)
    if rough:
        h = h + rough * noise(26, 1.8)
    h1 = circ(h, 1.2)
    sh = 0
    for k in (3, 6, 10):
        sh = sh + torch.relu(torch.roll(h1, (int(0.8 * k), int(0.6 * k)), (0, 1)) - h1) / r0 / 3
    gx, gy = (torch.roll(h1, -1, 1) - torch.roll(h1, 1, 1)) / 2, (torch.roll(h1, -1, 0) - torch.roll(h1, 1, 0)) / 2
    li = (0.42 * gx + 0.52 * gy) / torch.sqrt(1 + gx * gx + gy * gy)
    return wrap(circ(own * (u[:, 4] * 2 - 1)[id_] + slope * li - shade * sh.clamp(max=1.2) - seam * torch.relu(circ(h, 5.0) - h) / r0, 0.9))


def spots(N, n, r0, r1, seed):  # periodic tile: scattered soft light lumps on an even ground
    g = torch.Generator(device=D).manual_seed(seed)
    u = torch.rand(n, 5, generator=g, device=D)
    r = r0 * (r1 / r0) ** (u[:, 0] ** 1.5)
    noise = fields(N, g)
    yy, xx = torch.meshgrid(torch.arange(N, device=D).float(), torch.arange(N, device=D).float(), indexing="ij")
    xx, yy = xx + 9 * noise(12, 2.2), yy + 9 * noise(12, 2.2)
    e = torch.zeros(N, N, device=D)
    for i in range(0, n, 20):
        R_ = r[i : i + 20, None, None]
        dx, dy = (xx - u[i : i + 20, 1, None, None] * N + N / 2) % N - N / 2, (yy - u[i : i + 20, 2, None, None] * N + N / 2) % N - N / 2
        e = torch.maximum(e, ((0.35 + 0.65 * u[i : i + 20, 3, None, None]) * torch.exp(-(((dx * dx + (1.5 * dy) ** 2) / R_**2) ** 1.1))).amax(0))
    return wrap(circ(e, 4.0))


W_ = lambda f, *p: float(np.interp(f, [a for a, _ in p], [b for _, b in p]))
LA = {
    f: v
    for f, v in (
        (590, (517, 222, 552, 205, 0, 0)),
        (592, (514, 222, 545, 203, 0, 0)),
        (594, (516, 225, 549, 210, 584, 208)),
        (597, (512, 220, 543.5, 205, 584, 206)),
        (600, (517, 208.5, 552, 192.7, 586, 196)),
        (604, (511, 224, 543.5, 208.5, 578, 204)),
        (608, (517, 238.6, 548, 224, 579, 218.7)),
        (612, (531.6, 239.7, 563.3, 224.4, 598, 220)),
        (616, (535, 256.7, 566, 241.4, 597.3, 235.7)),
        (620, (534.4, 260.7, 564, 245.4, 590.5, 241.4)),
        (624, (538, 267.5, 566, 251, 590.5, 236.3)),
        (628, (535, 297.5, 562, 277.7, 592, 262)),
        (632, (542.3, 311.7, 569.5, 291.8, 594, 286.2)),
        (636, (537.2, 306.6, 565, 286.2, 589.4, 283.3)),
        (639, (537, 311, 565, 291, 589, 288)),
    )
}  # places of the three mirrored lamps
LB = {
    590: [(-8.5, -11), (10, -12.5), (10.8, -5.7), (5.7, 4.5), (2.3, 15.9), (-2.3, 13.6), (-6.8, 0), (-8.5, -6.8)],
    608: [(-9.6, -13), (8, -14), (9, -4), (4.5, 5), (3, 15), (-2, 15.9), (-7, 3), (-9.6, -5)],
    616: [(-9, -16), (6, -17.5), (9.5, -4), (3.5, 6), (2, 18), (-2.5, 15), (-6, 2), (-9, -7)],
    620: [(-7.5, -15), (6, -15.5), (8, -3), (3.5, 7), (2.5, 15), (-1, 14), (-5, 3), (-7.5, -6)],
    624: [(-6, -14), (5, -14), (6.5, -3), (3.5, 6), (4.5, 15), (2, 14), (-3, 2), (-6, -6)],
    628: [(-4, -14), (0, -12), (1.5, -2), (6, 3), (6.5, 12), (3, 12), (-1, 2), (-3, -5)],
    632: [(-5, -14), (0, -14), (1.5, -3), (3.5, 6), (4, 13), (1, 13), (-3, 2), (-5, -5)],
}
LC = {
    606: [(0, 0)] * 8,
    608: [(-6, -10), (3, -11), (5, -3), (5, 8), (2.5, 10), (1, 3), (1, -3), (-2, -7)],
    612: [(-9, -12.5), (2, -14), (8, -3), (9, 8), (3, 11.5), (0, 9), (0, 0), (-3, -7)],
    616: [(-7.5, -14), (4, -16), (7, -5), (7.5, 12), (0, 14), (-2, 11), (1.5, 2), (-2, -8)],
    620: [(-6, -12), (5, -13.5), (6, 0), (8, 11), (3, 14), (1, 9), (0, 0), (-2, -7)],
    624: [(-3, -3), (3, -6), (4, 2), (3, 5), (2, 5), (0, 2), (-1, 0), (-2, -1)],
    628: [(0, 0)] * 8,
    632: [(-6, -10), (4, -12), (5, 0), (3, 8), (1, 6), (0, 0), (-1, -4), (-3, -7)],
}


def poly(K, f):
    F = sorted(K)
    f = float(np.clip(f, F[0], F[-1]))
    i = min(int(np.searchsorted(F, f, "right")) - 1, len(F) - 2)
    w = (f - F[i]) / (F[i + 1] - F[i])
    return np.array(K[F[i]], float) * (1 - w) + np.array(K[F[i + 1]], float) * w


STR = (
    lambda f, j, v: v
    * 2.2
    * (
        W_(
            f,
            (571, 0.5),
            (577, 0.6),
            (579, 1.0),
            (587, 1.0),
            (587.6, 0.12),
            (593, 0.12),
            (603, 0.3),
            (606, 0.35),
            (640, 0.45),
            (645, 1.0),
            (721, 1.0),
            (728, 0.55),
        )
        if j == 0
        else (
            W_(f, (571, 0.5), (577, 0.7), (579, 1.0), (587, 1.0), (587.6, 0.48), (592, 0.55), (603, 0.45), (606, 0.55), (640, 0.6), (645, 1.0))
            if j == 1
            else W_(f, (571, 0.45), (577, 0.5), (579, 1.0))
        )
    )
)  # measured share of brightness on the screen -> light (2.2); the fine band of the dark frames is mostly blocks of the codec and is left out
# 564-571, one entry a frame, traced by eye, points of 626 x 360.  SM: (left border of the grey smear (x, y) ..., its top, its foot, grey at the foot, softness of the left border)   FO: border of the foam that comes in over the deck from the left
SM = {
    564: ([(379, 200), (379, 236), (380, 264)], 233, (258, 270), 66, 4.5),
    565: ([(388, 180), (386, 215), (386, 262)], 208, (256, 266), 70, 6.0),
    566: ([(372, 150), (384, 190), (392, 240), (386, 262)], 180, (258, 266), 66, 8.0),
    567: ([(352, 130), (372, 170), (378, 211), (396, 250), (396, 264)], 152, (256, 262), 80, 11.0),
    568: ([(318, 110), (346, 155), (376, 183), (404, 220), (404, 262)], 116, (258, 268), 80, 14.0),
    569: ([(296, 60), (322, 135), (372, 180), (396, 215), (408, 262)], 66, (262, 264), 82, 20.0),
    570: ([(330, -60), (376, 80), (424, 160), (412, 225), (350, 280), (290, 340), (280, 380)], 0, (270, 270), 80, 32.0),
    571: ([(330, -60), (420, 60), (452, 160), (404, 250), (366, 298), (320, 345), (300, 380)], -60, (284, 268), 78, 42.0),
}
FO = {
    564: None,
    565: None,
    566: ([(310, 380), (318, 330), (335, 305), (384, 268), (386, 200)], 1.6, 1.5),
    567: ([(320, 380), (325, 332), (337, 316), (362, 307), (376, 284), (397, 256), (399, 200)], 3.0, 4.0),
    568: ([(322, 380), (330, 338), (358, 330), (379, 303), (390, 282), (423, 262), (425, 200)], 4.5, 6.0),
    569: ([(330, 380), (348, 352), (367, 326), (386, 303), (418, 289), (452, 282), (458, 260), (460, 200)], 6.0, 7.0),
    570: ([(372, 380), (384, 330), (436, 317), (471, 304), (478, 268), (480, 200)], 11.0, 8.0),
    571: ([(376, 380), (386, 330), (456, 304), (494, 274), (500, 200)], 18.0, 8.0),
}
GUN = np.array(
    [(528, 172), (566, 188), (600, 184), (640, 178), (640, 345), (604, 334), (566, 322), (546, 306), (540, 278), (556, 262), (562, 232), (560, 212)],
    float,
)  # where my gun stands in 564


class Froth:
    def __init__(s, G):
        s.G = G
        z = np.load(R + "ref/froth.npz")
        s.f0, s.f1 = int(z["f"][0]), int(z["f"][-1])
        v = z["light"][..., ::-1] / 255.0
        v = np.where(v > 0.92, 0.92 + 0.08 * np.arctanh(np.minimum((np.maximum(v, 0.92) - 0.92) / 0.08, 0.985)), v)
        s.L = lin(v)
        s.bd = z["band"]
        s.lamp = z["lamp"] if "lamp" in z else None
        s.tl = dict(
            big=plates(1024, 900, 15, 78, 3),
            fine=plates(1024, 2600, 8, 34, 5, 5.0),
            bub=plates(1024, 1900, 8, 24, 9, 3.0, own=0.3, slope=0.7),
            sm=plates(1024, 420, 34, 110, 17, 14.0, own=0.35, slope=0.9, shade=0.5, seam=0.4),
            spot=spots(1024, 95, 16, 52, 11),
        )
        r = np.random.default_rng(12)
        n = 44
        s.dr = dict(x=r.uniform(-120, 640, n), y=r.uniform(-10, 385, n), r=np.exp(0.35 * r.standard_normal(n)), a=r.uniform(0.45, 1.0, n))
        sh = z["shift"]
        s.path = np.array([[16, 12], [15, 3], [14, 1], [15, -4], [14, -9], [13, -9], [12, -8], [10, -6], [10, -4]], float).cumsum(0)
        r = np.random.default_rng(7)
        s.cr = [
            np.c_[r.uniform(500, 628) + np.cumsum(r.normal(0, 0.8, m)), r.uniform(-10, 330) + np.arange(m) * r.uniform(1.6, 3.0)]
            for m in r.integers(5, 17, 17)
        ]

    def up(s, a):
        a = tt(a)
        a = a[..., None] if a.ndim == 2 else a
        h, w = a.shape[:2]
        p = TF.pad(a.permute(2, 0, 1)[None], (2, 2, 2, 2), mode="replicate")
        u, v = ((s.G.x6 + 0.5) / 626 * w + 2) / (w + 4) * 2 - 1, ((s.G.y6 + 0.5) / 360 * h + 2) / (h + 4) * 2 - 1
        return TF.grid_sample(p, torch.stack([u, v], -1)[None], mode="bicubic", align_corners=False, padding_mode="border")[0]  # fields -> picture

    def at(s, n, x, y):
        q = [((a - torch.floor(a)) * 1024 + 1) / 1025 * 2 - 1 for a in (x / 512, y / 512)]
        return TF.grid_sample(s.tl[n], torch.stack([q[0], q[1]], -1)[None], mode="bilinear", align_corners=True)[0, 0]

    def relief(s, f):  # the texture of a frame before its strength is set
        x, y = s.G.x6 - 313, s.G.y6 - 180
        t = float(f)
        a = W_(
            f,
            (572, -0.45),
            (580, -0.30),
            (588, -0.16),
            (592, -0.30),
            (604, -0.42),
            (615, -0.56),
            (624, -0.78),
            (629, -0.60),
            (636, -0.42),
            (646, -0.55),
            (664, -0.58),
            (690, -0.72),
            (706, -0.90),
            (716, -0.86),
            (721, -0.95),
            (728, -1.38),
            (744, -1.52),
        )
        p, q = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        wv = lambda k, m: m * s.G.tex("cloud", x / 700 + 0.13 * k, y / 700 - 0.2 * k + 0.01 * t)
        wm = W_(f, (600, 7.0), (604, 4.0), (637, 4.0), (641, 7.0), (704, 7.0), (707, 2.0), (716, 2.0), (719, 6.0))
        q = q + wv(1, wm)
        p = p + wv(2, wm)
        go = lambda v, c: (v * t, c * t)
        w = []

        def add(k, n, sc, st, v, c, sd=0.0):
            if k > 0.01:
                dp, dq = go(v, c)
                w.append(k * s.at(n, (p - dp) / (sc * st) + 131.7 * sd, (q - dq) / sc + 77.1 * sd))

        tri = lambda a0, a1, b0, b1: W_(f, (a0, 0.0), (a1, 1.0), (b0, 1.0), (b1, 0.0))
        m3 = W_(f, (571, 1.0), (577, 1.0), (579, 0.0))
        if m3 > 0:
            w.append(m3 * s.G.tex("cloud", x / 520 - 0.03 * t, y / 520 - 0.02 * t))
        if f < 573:
            m4 = W_(f, (570, 1.0), (573, 0.0))
            w.append(
                m4
                * (0.55 * s.at("sm", (p - 9.0 * t) / 1.9, (q + 14.0 * t) / 1.9) + 0.55 * s.at("big", (x - 6.0 * t) / 2.4 + 60, (y + 13.0 * t) / 2.4))
            )
        add(tri(577, 579, 580.5, 582.5), "fine", 0.50, 1.2, 62.0, 21.0)
        add(0.5 * tri(577, 579, 580.5, 582.5), "sm", 0.55, 1.7, 62.0, 21.0, 3.0)
        add(tri(580.5, 582, 587, 588), "big", W_(f, (582, 1.35), (583, 0.95), (585, 1.2), (587, 1.3)), 1.1, 67.0, 19.0, 1.0)
        add(0.26 * tri(580.5, 582.5, 587, 588), "fine", 0.85, 1.15, 67.0, 19.0, 2.0)
        if 587 < f < 593.5:  # long exposure: light lumps drawn out sideways
            if f == 591:
                w.append(
                    s.at("big", (x * 0.36 + y * 0.93) / (1.15 * 3.2) + 31, (-x * 0.93 + y * 0.36) / 1.15)
                    + 0.5 * s.at("spot", (x * 0.36 + y * 0.93) / 3.6 + 90, (-x * 0.93 + y * 0.36) / 1.6 + 7)
                )
            else:
                b, sc_ = [W_(f, *zip((588, 589, 590, 592, 593), v)) for v in ((24.0, 56.0, 44.0, 10.0, 10.0), (1.45, 1.9, 1.7, 2.1, 2.4))]
                e = 0
                p0, q0 = x * np.cos(-0.2) + y * np.sin(-0.2), -x * np.sin(-0.2) + y * np.cos(-0.2)
                for i in range(9):
                    e = e + s.at("spot", (p0 + b * (i / 8 - 0.5) - 70.0 * t) / sc_ + 40, (q0 - 23.0 * t) / sc_)
                w.append(e / e.std() + 0.35 * s.G.tex("cloud", x / 420 + 0.3 * t, y / 420))
        if 592.5 < f < 606:
            w.append(tri(592.5, 594, 602, 606) * s.G.tex("cloud", x / 560 - 0.05 * t, y / 560 + 0.03 * t))
        add(tri(601, 604.5, 637, 640), "spot", 1.5, 7.0, 9.0, 1.6)
        add(0.7 * tri(601, 604.5, 637, 640), "sm", 3.0, 6.0, 9.0, 1.6, 1.0)
        add(0.22 * tri(601, 604.5, 637, 640), "big", 1.5, 11.0, 13.0, 0.7, 2.0)
        add(0.7 * tri(636, 639, 660, 668), "sm", 1.35, 2.0, 52.0, 9.0)
        add(0.85 * tri(640, 648, 662, 668), "big", 1.5, 2.1, 52.0, 9.0, 1.0)
        add(0.8 * tri(660, 668, 703, 707), "sm", 0.75, 1.3, W_(f, (668, 34.0), (690, 6.0)), 2.0)
        add(0.6 * tri(660, 668, 703, 707), "big", 1.1, 1.4, W_(f, (668, 34.0), (690, 6.0)), 2.0, 1.0)
        add(tri(705.5, 706.5, 707.2, 708.2), "big", 0.95, 1.6, 60.0, 9.0)
        add(0.5 * tri(705.5, 706.5, 707.2, 708.2), "fine", 1.1, 1.6, 60.0, 9.0)
        add(1.1 * tri(707, 708.2, 710.2, 711.2), "big", 0.95, 16.0, 160.0, 2.0)
        add(0.35 * tri(707, 708.2, 710.2, 711.2), "fine", 1.1, 18.0, 170.0, 2.0, 1.0)
        add(tri(710, 711, 714, 716), "fine", 1.25, 3.4, 88.0, 5.0)
        add(0.5 * tri(710, 711, 714, 716), "big", 0.75, 5.0, 88.0, 5.0, 1.0)
        add(0.5 * tri(710, 711, 714, 716), "bub", 1.0, 2.2, 88.0, 5.0, 2.0)
        add(tri(714, 716, 721, 727), "bub", 1.25, 1.25, 13.0, 8.0)
        add(0.6 * tri(714, 716, 722, 728), "big", 0.95, 1.6, 13.0, 8.0, 1.0)
        add(tri(720, 727, 760, 761), "sm", 1.7, 2.6, 7.0, 0.4, 2.0)
        add(0.35 * tri(720, 727, 760, 761), "big", 1.6, 3.4, 9.0, 0.3, 3.0)
        return sum(w) if w else 0 * x

    def lamps(s, f, o):  # lights of the bridge mirrored in the glass
        if not 589 <= f < 640 or s.lamp is None:
            return o
        F = sorted(LA)
        P = [float(np.interp(f, F, [LA[k][i] for k in F])) for i in range(6)]
        C = s.lamp[f - s.f0]
        k = s.G.k
        z = 16

        def mask(p):
            m = np.zeros((s.G.H, s.G.W), np.uint8)
            cv2.fillPoly(m, [np.round((np.asarray(p, float) * k + (k - 1) / 2) * z).astype(np.int32)], 255, cv2.LINE_AA, 4)
            return blurk(tt(m / 255.0)[None, None], 0.7 * k)[0, 0]

        def put(o, m, c):
            return o * (1 - m[None]) + tt(lin(c[::-1] / 255.0))[:, None, None] * m[None]

        if 603 < f < 640:  # faint panel above them, with a lighter strip
            g = W_(f, (603, 0.0), (604, 0.7), (612, 1.0), (634, 1.0), (640, 0.0))
            X, Y = P[2] + 7, P[3] - 37
            m = mask([(X - 21, Y - 15), (X + 21, Y - 16), (X + 22, Y + 15), (X - 20, Y + 15)])
            m = blurk(m[None, None], 1.6 * k)[0, 0]
            o = o * (1 - 0.12 * g * m[None]) + tt([0.12, 0.30, 0.32])[:, None, None] * (0.10 * g * m[None])
            n = W_(f, (606, 0.0), (608, 8.0), (612, 12.0), (616, 4.0), (620, 6.0), (624, 0.0), (629, 0.0), (632, 9.0), (636, 0.0))
            if n > 1:
                X2 = P[2] + W_(f, (608, 22.0), (612, 16.0), (616, 27.0), (620, 24.0), (632, 18.0))
                Y2 = P[3] - W_(f, (608, 31.0), (612, 30.0), (616, 34.0), (632, 27.0))
                o = o + tt([0.10, 0.16, 0.17])[:, None, None] * mask([(X2 - n, Y2 - 4), (X2 + n, Y2 - 4), (X2 + n, Y2 + 4), (X2 - n, Y2 + 4)])[None]
        e = W_(f, (588.5, 0.0), (589.5, 1.0), (638, 1.0), (640, 0.0))
        o = put(
            o,
            e
            * W_(f, (589, 0.3), (593, 0.5), (597, 1.0))
            * mask([(P[0] - 7.6, P[1] - 7.6), (P[0] + 7.4, P[1] - 7.0), (P[0] + 8.4, P[1] + 7.0), (P[0] - 6.6, P[1] + 7.8)]),
            C[0],
        )
        b = poly(LB, f)
        mb = mask(b + [P[2], P[3]])
        sl = W_(f, (597, 0.0), (599, 0.55), (604, 0.4), (607, 0.0))
        o = put(o, e * mb, C[1])
        if sl > 0:
            o = put(
                o, e * sl * mask([(P[2] - 1.6, P[3] - 14), (P[2] + 1.2, P[3] - 14), (P[2] + 3, P[3] + 16), (P[2] + 0.6, P[3] + 16)]) * mb, C[1] * 0.35
            )
        c = poly(LC, f)
        return put(o, e * mask(c + [P[4], P[5]]), C[2]) if np.abs(c).max() > 1 else o

    def drops(s, f, o):  # small drops drifting by before the foam comes
        g = W_(f, (571, 1.0), (577, 0.9), (580, 0.35), (582, 0.0))
        if g <= 0:
            return o
        G = s.G
        dk = torch.zeros(G.H, G.W, device=D)
        br = dk.clone()
        i = int(np.clip(f - 573, -1, len(s.path) - 1))
        dx, dy = s.path[i] if i >= 0 else (0, 0)

        def spot(m, cx, cy, sx, sy, a):
            x0, x1, y0, y1 = [
                int(v)
                for v in (
                    max((cx - 4 * sx) * G.k, 0),
                    min((cx + 4 * sx) * G.k + 2, G.W),
                    max((cy - 4 * sy) * G.k, 0),
                    min((cy + 4 * sy) * G.k + 2, G.H),
                )
            ]
            if x1 > x0 and y1 > y0:
                X, Y = G.x6[y0:y1, x0:x1], G.y6[y0:y1, x0:x1]
                m[y0:y1, x0:x1] = torch.maximum(
                    m[y0:y1, x0:x1], a * torch.exp(-0.5 * (((X - cx) / sx) ** 2) ** 1.4 - 0.5 * (((Y - cy) / sy) ** 2) ** 1.4)
                )

        for x, y, r, a in zip(*[s.dr[k] for k in "xyra"]):
            x, y = x + dx * (0.8 + 0.3 * a), y + dy * (0.8 + 0.3 * a)
            spot(dk, x, y, 1.15 * r, 1.9 * r, a)
            spot(br, x + 2.3 * r, y + 1.4 * r, 1.2 * r, 1.6 * r, a)
        for x, y, r in ((604, 226, 11.0), (577, 251, 8.0), (590, 279, 13.0), (548, 262, 7.0)):
            spot(br, x + dx - 16, y + dy - 12, r, r, 0.34)
        return o * (1 - 0.34 * g * dk[None]) + (0.030 * g * br[None]) * tt([0.85, 1.0, 1.02])[:, None, None]

    def cracks(s, f, o):
        g = W_(f, (676, 0.0), (682, 0.35), (688, 1.0), (703, 1.0), (706, 0.0))
        if g <= 0:
            return o
        k = s.G.k
        m = np.zeros((s.G.H, s.G.W), np.uint8)
        r = np.random.default_rng(3)
        for j, c in enumerate(s.cr):
            p0 = r.uniform(676, 700)
            a = np.clip((f - p0) / 3, 0, 1) * np.clip((p0 + r.uniform(8, 24) - f) / 3, 0, 1)
            q = c + [0, (f - 688) * r.uniform(0.3, 1.6)]
            a > 0 and cv2.polylines(
                m, [np.round((q * k) * 16).astype(np.int32)], False, float(255 * a * r.uniform(0.4, 1.0)), max(1, round(0.8 * k)), cv2.LINE_AA, 4
            )
        return o * (1 - 0.40 * g * blurk(tt(m / 255.0)[None, None], 0.5 * k)[0])

    def arm(s, f, o):  # wiper arm crossing in front of the foam, dark water piled up on its right
        if f not in ARM:
            return o
        G = s.G
        y = G.y6[:, 0].cpu().numpy()
        Y, c, w, so, a = ARM[f]
        c, w = [tt(np.interp(y, Y, v))[:, None] for v in (c, w)]
        top = torch.sigmoid((G.y6 - Y[0] - 8) / 6.0) if f in (585, 590) else 1.0
        if f in RIM:
            n = G.tex("blob", G.x6 / 300 + 0.31 * (f - 585), G.y6 / 300)
            n2 = G.tex("blob", G.x6 / 125 + 0.2, G.y6 / 125 + 0.37 * (f - 585))
            e = tt(np.interp(y, *RIM[f]))[:, None] + 6.0 * n + 3.2 * n2
            h = torch.sigmoid((e - G.x6) / 2.6) * torch.sigmoid((G.x6 - c) / 4.0)
            u = ((e - G.x6) / 40.0).clamp(0, 1)
            h = h * (0.80 + 0.17 * u)
            o = o * (1 - h[None]) + tt([0.0060, 0.0125, 0.0142])[:, None, None] * (1 + 0.35 * n.clamp(-1, 1)) * h[None]
        m = torch.sigmoid((w - (G.x6 - c).abs()) / so * 1.7) * top * a
        return o * (1 - m[None]) + tt([0.0016, 0.0020, 0.0022])[:, None, None] * m[None]

    def tone(s, f, i, sc=(1.0, 1.0, 1.0)):  # the texture with its measured strength, as exponent of the light
        k = s.G.k
        r = s.relief(f)[None, None]
        b = [blurk(r, v * k) for v in (0.8, 3.0, 8.0, 20.0)]
        e = 0
        for j in range(3):
            d = (b[j] - b[j + 1])[0, 0]
            e = e + d / d.std().clamp(min=1e-6) * sc[j] * STR(f, j, s.up(s.bd[i][j])[0].clamp(min=0, max=0.007 if f < 572 else 1.0))
        return e.clamp(-1.6, 1.2)

    def coarse(s, v):
        return TF.adaptive_avg_pool2d(v[None], (8, 14))[0]  # picture -> fields

    def close(
        s, f, im, sh
    ):  # 564-571 the water closes over the window. im: my render of these frames, sh: mask of deck and gun in it. The water in front of them is computed: outlines traced (SM, FO), broad light of the same fields as in every other frame
        if sh is None:
            return s.picture(f)
        G = s.G
        k = G.k
        X, Y = G.x6, G.y6
        i = f - s.f0
        Lm = s.L[i]
        t = f - 564.0
        n1 = G.tex("blob", X / 640 - 0.011 * t, Y / 640 - 0.013 * t)
        n2 = G.tex("blob", X / 640 + 0.43 - 0.012 * t, Y / 640 + 0.71 - 0.012 * t)
        n3 = G.tex("blob", X / 270 + 0.2 - 0.02 * t, Y / 270 - 0.025 * t)
        n4 = G.tex("blob", X / 270 + 0.6 - 0.02 * t, Y / 270 + 0.3 - 0.025 * t)

        def left(P, b, a):
            P = np.array(P, float)
            o = np.argsort(P[:, 1])
            y = Y + a * (n2 + 0.14 * n4)
            x = X + a * (n1 + 0.14 * n3)
            q = np.linspace(-120, 480, 1201)
            e = tt(np.interp(q, P[o, 1], P[o, 0]))
            j = ((y + 120) * 2).clamp(0, 1199.0)
            j0 = j.long()
            return torch.sigmoid((x - (e[j0] * (1 - j + j0) + e[(j0 + 1).clamp(max=1200)] * (j - j0))) / b * 1.7)

        g = lambda v: v.clamp(min=0) ** (1 / 2.2)
        ug = lambda v: v.clamp(min=0) ** 2.2
        P, y0, yb, foot, b = SM[f]
        q = left(P, b, W_(f, (564, 1.5), (567, 5.0), (569, 6.0), (571, 7.0)))
        ybx = yb[0] + (yb[1] - yb[0]) * ((X - 385) / 240).clamp(0, 1)
        u = ((Y + W_(f, (564, 0.8), (567, 3.0), (571, 7.0)) * n1 - y0) / (ybx - y0)).clamp(0, 1)
        pts = lambda P_: [np.round((np.asarray(P_, float) * k + (k - 1) / 2) * 16).astype(np.int32)]
        m = np.zeros((G.H, G.W), np.uint8)
        cv2.fillPoly(m, pts(GUN + [3.0 * t, 0.4 * t]), 255, cv2.LINE_AA, 4)
        gu = blurk(tt(m / 255.0)[None, None], 1.2 * k)[0, 0]
        # 1 white water on the glass: broad light of the fields the deck does not reach
        dark = torch.maximum(q * (u > 0.02), sh)
        c = s.coarse(dark[None])[0]
        w = (1 - c / 0.22).clamp(min=0) + 1e-3
        L0 = tt(Lm).permute(2, 0, 1)
        a, z = L0 * w, w[None]
        for _ in range(3):
            a, z = a + 0.6 * TF.avg_pool2d(TF.pad(a[None], (1, 1, 1, 1), mode="replicate"), 3, 1)[0] * (w < 0.3), z + 0.6 * TF.avg_pool2d(
                TF.pad(z[None], (1, 1, 1, 1), mode="replicate"), 3, 1
            )[0] * (w < 0.3)
        Wh = s.up((a / z).permute(1, 2, 0).cpu().numpy()).clamp(min=1e-3)
        ke, km = getattr(G, "last", (None, None))
        if km is not None:  # its lumps go on from the last picture of the flying water
            r = W_(f, (563, 1.0), (567, 0.55), (571, 0.0))
            v = blurk(ke[None], (1.2 + 1.3 * t) * k)[0]
            d = (v.clamp(min=1e-3) / blurk(ke[None], 30.0 * k)[0].clamp(min=1e-3)).log().mean(0, keepdim=True)
            r_ = int(9 * k)
            mk = blurk(TF.max_pool2d(TF.max_pool2d(km[None, None], (1, 2 * r_ + 1), 1, (0, r_)), (2 * r_ + 1, 1), 1, (r_, 0)), 9 * k)[0]
            d = G.look(d * (1 - mk * 1.1).clamp(0, 1), -7.0 * (t + 1) * k, -3.0 * (t + 1) * k)
            Wh = Wh * torch.exp(d.clamp(-0.5, 0.35) * r)
        # 2 the film of water rises over the upper edge of the deck: grey smear, drawn out upwards
        st = 1 + W_(f, (564, 0.03), (567, 0.07), (571, 0.04)) * G.tex("blob", X / 760 + 0.1, Y / 5200 + 0.4 + 0.02 * t)
        e = u ** W_(f, (564, 1.5), (566, 1.25), (569, 1.05), (571, 1.1)) * st
        e = e.clamp(0, 1)
        e = e * e * (3 - 2 * e) * 0.35 + e * 0.65
        e = blurk(e[None, None], W_(f, (564, 1.2), (566, 3.0), (569, 7.0), (571, 11.0)) * k)[0, 0]
        ft = tt(np.array([0.86, 1.02, 1.05]))[:, None, None] * (foot / 255.0) ** (2.2 / 2.2)
        sm = g(Wh) * (1 - e) + ft * e
        o = g(Wh) * (1 - q) + sm * q
        # 3 deck and gun out of my own render; what is light on them loses against the dark water
        base = tt(np.array([0.0255, 0.0375, 0.0395]))[:, None, None]
        c_ = W_(f, (564, 1.0), (565, 0.95), (566, 0.76), (567, 0.52), (568, 0.40), (569, 0.30), (570, 0.18), (571, 0.08))
        dk = (
            base
            * (torch.maximum(im, base * W_(f, (564, 0.06), (566, 0.5))) / base)
            ** (c_ * (1 - gu * W_(f, (564, 0.0), (565, 0.15), (566, 0.45), (568, 0.5))))[None]
        )
        dk = dk * W_(f, (564, 1.0), (566, 0.92), (568, 0.82), (571, 0.85))
        fl = (1 - ss(((Y - ybx - 5.0) / 13.0).clamp(0, 1))) * W_(f, (564, 0.25), (565, 0.7), (566, 1.0)) * (1 - gu * W_(f, (565, 1.0), (566, 0.0)))
        dk = dk * (1 - fl) + base * 0.85 * fl
        et = torch.sigmoid(
            (
                Y
                - W_(f, (564, 9.0), (566, 9.0), (567, 8.0), (569, 6.0), (571, 6.0))
                + W_(f, (564, 0.8), (567, 2.5), (569, 5.0), (571, 9.0)) * (n2 + 0.3 * n3)
                - ybx
            )
            / W_(f, (564, 5.0), (565, 5.5), (567, 6.0), (569, 4.5), (570, 6.0), (571, 14.0))
            * 1.7
        )
        fo = left(*FO[f]) if FO[f] else torch.ones_like(X)
        rv = int(15 * k)
        se = sh if f < 566 else TF.max_pool2d(sh[None, None], (2 * rv + 1, 1), 1, (rv, 0))[0, 0]
        d = et * fo * se  # the water, not the outline of the deck, draws the upper edge
        gs = gu * sh * W_(f, (563, 1.0), (564, 0.70), (565, 0.52), (566, 0.0)) * (ss(((X - 576.0) / 26.0).clamp(0, 1)) if f > 564 else 1.0)
        d = torch.maximum(d * (1 - gu * W_(f, (564, 0.0), (566, 0.35), (568, 0.2))), gs)
        o = o * (1 - d) + g(dk) * d
        if f > 566:
            near = blurk((fo * et)[None, None], 13.0 * k)[0, 0] * (1 - fo) * (Y > 200)
            o = o * (1 - near * W_(f, (566, 0.0), (568, 0.30), (571, 0.34)))[None]
        o = ug(o)
        lit = 0
        for x0, y0_, y1, w0, a0 in (
            (402, 266, 296, 0.75, 1.0),
            (413, 262, 283, 0.6, 0.7),
            (369, 306, 372, 0.8, 0.9),
            (437, 271, 290, 0.5, 0.5),
            (520, 268, 279, 0.7, 0.5),
        ):
            xs = x0 + 0.5 * t + 0.012 * (Y - y0_) + 0.25 * n3
            ya = y0_ + 1.5 * t
            lit = lit + a0 * torch.exp(-(((X - xs) / w0) ** 2)) * ((Y - ya) / 5.0).clamp(0, 1) * ((y1 + 2.0 * t - Y) / 7.0).clamp(0, 1)
        o = o + tt([0.028, 0.036, 0.038])[:, None, None] * lit * d * W_(f, (564, 0.6), (566, 1.0), (569, 0.8), (571, 0.2))
        # 4 broad light as in every other picture: fields of 45 points
        r = (L0 / s.coarse(o).clamp(min=1e-3)).clamp(0.6, 1.6)
        o = o * s.up((r**0.85).permute(1, 2, 0).cpu().numpy()).clamp(0.5, 1.8)
        q_ = W_(f, (569, 0.0), (572, 1.0))
        o = o * (1 - q_) + s.up(Lm).clamp(min=1e-4) * q_
        tn = s.tone(f, i, (1.0, 0.5, 0.12))
        return (o * torch.exp(tn * (1 - 0.8 * d))[None]).clamp(0, 1.4)

    def late(s, f):  # 726-744 the window opens: the light of the last covered frame, carried on
        v = s.L[725 - s.f0]
        c = s.G.cover
        return v * W_(f, (725, 1.0), (735, 0.97), (744, 0.92))

    def picture(s, f, light=None):
        i = int(np.clip(f - s.f0, 0, len(s.L) - 1))
        L = s.up(s.L[i] if light is None else light).clamp(min=0)
        e = s.tone(f, i)
        o = L * torch.exp(e)[None]
        if 587 < f < 591:
            o = (
                o + (o.mean(0, keepdim=True) * tt([0.84, 1.03, 1.10])[:, None, None] - o) * (e * 1.3).clamp(0, 0.55)[None]
            )  # the lumps are whiter than the water around them
        o = s.cracks(f, s.drops(f, o))
        return s.lamps(f, s.arm(f, o)).clamp(0, 2.0)
