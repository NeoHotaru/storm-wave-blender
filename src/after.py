"""738-826, the second after the giant wave: the white water that lies over the foredeck and the sea around it when the window runs clear.
Traced from the clip: only the upper edge of the white field (a few points for every fifth frame, read off with qa/grid.py) and where dark hollows stand in it. Fringes, inside and light are computed here.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, torch

sys.path[:0] = [PROJ + "src"]
sys.path.append((PROJ + "src"))
import sealook as SL, wsplat

R_ = PROJ
_c = {}
D = "cuda"
# frame: upper edge of the white water, x y in points of the clip
EDGE = {
    738: [(0, -40), (626, -40)],
    741: [(0, 40), (60, -10), (130, -25), (626, -40)],
    746: [(0, 85), (30, 58), (80, 35), (130, 22), (200, 20), (240, 35), (270, 45), (330, 48), (360, 30), (376, 8), (392, -20), (626, -40)],
    752: [
        (0, 150),
        (30, 110),
        (60, 80),
        (100, 62),
        (150, 55),
        (210, 55),
        (250, 68),
        (270, 75),
        (300, 72),
        (340, 80),
        (360, 75),
        (380, 50),
        (392, 20),
        (404, -8),
        (430, -30),
        (626, -40),
    ],
    758: [
        (0, 135),
        (20, 110),
        (60, 88),
        (110, 84),
        (180, 88),
        (250, 98),
        (280, 110),
        (330, 108),
        (355, 90),
        (380, 50),
        (410, 15),
        (430, -2),
        (470, -15),
        (626, -20),
    ],
    764: [(0, 145), (60, 118), (120, 112), (200, 112), (280, 122), (340, 118), (380, 80), (410, 48), (440, 30), (500, 22), (626, 20)],
    770: [(0, 165), (100, 150), (200, 146), (260, 145), (340, 132), (400, 100), (440, 72), (500, 60), (626, 58)],
    776: [(0, 176), (100, 158), (200, 156), (270, 150), (350, 134), (420, 112), (480, 92), (626, 90)],
    782: [
        (0, 185),
        (40, 165),
        (100, 146),
        (150, 150),
        (195, 165),
        (230, 160),
        (300, 140),
        (380, 132),
        (430, 118),
        (480, 105),
        (560, 105),
        (626, 110),
    ],
    788: [
        (0, 195),
        (20, 175),
        (60, 155),
        (110, 143),
        (150, 165),
        (200, 170),
        (240, 178),
        (280, 170),
        (320, 145),
        (370, 128),
        (420, 113),
        (480, 108),
        (560, 110),
        (626, 112),
    ],
    794: [
        (0, 190),
        (30, 165),
        (60, 155),
        (100, 160),
        (150, 165),
        (200, 180),
        (250, 178),
        (280, 155),
        (330, 135),
        (380, 115),
        (430, 108),
        (530, 108),
        (626, 114),
    ],
    799: [
        (0, 195),
        (30, 170),
        (60, 160),
        (110, 158),
        (150, 175),
        (200, 185),
        (240, 185),
        (280, 160),
        (320, 142),
        (370, 128),
        (420, 118),
        (480, 118),
        (626, 124),
    ],
    804: [
        (0, 174),
        (40, 165),
        (100, 165),
        (150, 180),
        (200, 190),
        (240, 188),
        (270, 176),
        (310, 155),
        (340, 135),
        (390, 122),
        (430, 122),
        (470, 130),
        (540, 130),
        (626, 134),
    ],
    809: [
        (0, 180),
        (60, 175),
        (100, 180),
        (150, 200),
        (200, 208),
        (250, 200),
        (290, 190),
        (310, 165),
        (330, 145),
        (370, 130),
        (410, 125),
        (440, 130),
        (470, 142),
        (560, 148),
        (626, 152),
    ],
    814: [
        (0, 185),
        (60, 182),
        (110, 195),
        (160, 215),
        (200, 226),
        (250, 226),
        (300, 206),
        (320, 170),
        (334, 146),
        (370, 138),
        (430, 140),
        (480, 158),
        (570, 165),
        (626, 170),
    ],
    819: [
        (0, 190),
        (60, 190),
        (110, 205),
        (160, 225),
        (200, 238),
        (260, 240),
        (310, 215),
        (330, 190),
        (342, 150),
        (380, 145),
        (440, 148),
        (480, 162),
        (540, 168),
        (626, 178),
    ],
    826: [
        (0, 197),
        (55, 197),
        (105, 213),
        (145, 234),
        (200, 246),
        (260, 246),
        (306, 216),
        (326, 180),
        (340, 150),
        (384, 145),
        (425, 156),
        (480, 185),
        (540, 200),
        (626, 214),
    ],
}
# darker, greener hollows in it: frame -> x, y, half width, half height, depth
HOLE = (
    {
        738: (350, 112, 84, 48, 0.75),
        741: (345, 130, 88, 62, 0.80),
        746: (318, 160, 84, 74, 0.85),
        752: (292, 208, 66, 62, 0.75),
        758: (300, 258, 80, 66, 0.50),
        764: (300, 300, 80, 60, 0.20),
    },
    {
        741: (440, 262, 40, 24, 0.0),
        746: (420, 250, 46, 22, 0.55),
        752: (412, 246, 40, 22, 0.65),
        758: (414, 226, 32, 34, 0.80),
        764: (396, 236, 40, 40, 0.75),
        770: (392, 262, 40, 40, 0.3),
    },
)
XG = np.arange(-20, 660, 8.0)


def key(T, f):
    k = sorted(T)
    i = int(np.clip(np.searchsorted(k, f, "right") - 1, 0, len(k) - 2))
    u = float(np.clip((f - k[i]) / (k[i + 1] - k[i]), 0, 1))
    return T[k[i]], T[k[i + 1]], u


def edge(f):
    a, b, u = key(EDGE, f)
    g = lambda p: np.interp(XG, [q[0] for q in p], [q[1] for q in p])
    return g(a) * (1 - u) + g(b) * u


sm = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))
t3 = lambda v: torch.tensor(v, device=D, dtype=torch.float32)
AZ = np.arange(-44, 44.1, 0.5)
EL = np.arange(-24, 1.6, 0.3)
GRP = (list(range(744, 763, 2)), list(range(780, 835, 2)))


def rays(f, H, W, kk):  # compass bearing and height of every ray, degrees
    import seacam

    A = seacam.cam(f)[1]
    B = seacam.cam(800)[1]
    a0 = float(np.arctan2(B[2][1], B[2][0]))
    vy, vx = torch.meshgrid(
        ((torch.arange(H, device=D) + 0.5) / kk - 0.5 - 179.5) / 506.6, ((torch.arange(W, device=D) + 0.5) / kk - 0.5 - 312.5) / 506.6, indexing="ij"
    )
    d = vx[..., None] * t3(np.asarray(A[0], np.float32)) + vy[..., None] * t3(np.asarray(A[1], np.float32)) + t3(np.asarray(A[2], np.float32))
    d = d / d.norm(dim=-1, keepdim=True)
    a = torch.atan2(d[..., 1], d[..., 0]) - a0
    a = torch.atan2(torch.sin(a), torch.cos(a))
    return a * 57.29578, torch.asin(d[..., 2].clamp(-1, 1)) * 57.29578


def tone(out, sea, f, kk):
    """light of the open water between horizon and white field in fields of some 9 points, traced from the clip beside the streams on the window (after.py measure)"""
    import os

    en = float(np.interp(f, [742, 746, 759, 764, 779, 784, 826, 834], [0, 1, 1, 0, 0, 1, 1, 0]))
    if en <= 0 or os.environ.get("NOTONE") == "1" or ("t" not in _c and not os.path.exists(R_ + "ref/after_tone.npz")):
        return out
    if "t" not in _c:
        _c["t"] = dict(np.load(R_ + "ref/after_tone.npz"))
    z = _c["t"]
    j = z["f"].astype(float)
    i = int(np.clip(np.searchsorted(j, f, "right") - 1, 0, len(j) - 2))
    u = float(np.clip((f - j[i]) / (j[i + 1] - j[i]), 0, 1))
    g = t3(z["g"][i] * (1 - u) + z["g"][i + 1] * u).permute(2, 0, 1)[None]
    H, W = sea.shape
    a, e = rays(f, H, W, kk)
    q = torch.stack([(a - AZ[0]) / (AZ[-1] - AZ[0]) * 2 - 1, (e - EL[0]) / (EL[-1] - EL[0]) * 2 - 1], -1)[None]
    g = torch.nn.functional.grid_sample(g, q, mode="bicubic", align_corners=True, padding_mode="border")[0].permute(1, 2, 0)
    r = out * torch.exp(g * (sea.float() * sm((-e - 2.1) / 0.5) * en)[..., None])
    return torch.minimum(
        r, torch.maximum(out, out + (r - out) * (1 - sm((out.mean(-1, keepdim=True) - 0.32) / 0.25)))
    )  # what is white already does not get lighter


def steep(out, sea, w, P, f, kk):
    """778-830: on the steep faces of the waves the foam map is stretched to white columns; there the water takes the light of the dark water around it. Closed white spots on the open water as well."""
    en = float(np.interp(f, [738, 742, 824, 832], [0, 1, 1, 0]))
    if en <= 0:
        return out
    H, W = sea.shape
    n = max(1, int(round(kk * 0.8)))
    y = (torch.arange(H, device=D)[:, None] + 0.5) / kk - 0.5
    e = t3(np.interp((np.arange(W) + 0.5) / kk - 0.5, XG, edge(f)).astype(np.float32))[None]
    q = wsplat.blurk(P.permute(2, 0, 1)[None], 0.8 * kk)[0].permute(1, 2, 0)
    dx, dy = torch.zeros_like(q), torch.zeros_like(q)
    dx[:, n:-n] = q[:, 2 * n :] - q[:, : -2 * n]
    dy[n:-n] = q[2 * n :] - q[: -2 * n]
    c = torch.cross(dx, dy, dim=-1)
    nz = (c[..., 2] / c.norm(dim=-1).clamp(min=1e-9)).abs()
    far = (P - P[H // 2, W // 2]).norm(dim=-1)
    jump = dy.norm(dim=-1) > 25.0
    st = sm((0.66 - nz) / 0.22) * (~jump) * sm((w - 0.12) / 0.20)
    st = wsplat.blurk((st * sea)[None, None], 1.2 * kk)[0, 0]
    wb = wsplat.blurk((w * sea)[None, None], 2.4 * kk)[0, 0]
    m = torch.maximum(st * 1.4, sm((wb - 0.42) / 0.20)).clamp(0, 1) * sm((e - y + 2.0) / 8.0) * sm((y - 66.0) / 12.0) * sea * en
    k = (sea & (w < 0.25)).float()[..., None] * (1 - sm(st * 2.0))[..., None] + 1e-5
    b = wsplat.blurk(torch.cat([out * k, k], -1).permute(2, 0, 1)[None], 8.0 * kk)[0].permute(1, 2, 0)
    b = b[..., :3] / b[..., 3:].clamp(min=1e-5)
    m = wsplat.blurk(m[None, None], 2.2 * kk)[0, 0][..., None]
    hp = out - wsplat.blurk(out.permute(2, 0, 1)[None], 3.0 * kk)[0].permute(1, 2, 0)
    hp = hp * (1 - m) * sea[..., None]
    o1, o2 = int(46 * kk), int(83 * kk)
    hp = torch.roll(hp, o1, 1) + 0.7 * torch.roll(hp, -o2, 1)
    hp = hp.clamp(-0.05, 0.07)
    return out * (1 - m) + (b * 0.97 + hp).clamp(min=0) * m  # with small ripples and threads of the water beside it


def veil(out, wall, f, kk):
    """799-826: spray still hangs before the bulwark at port of the bow, its frames show through as darker bars"""
    en = float(np.interp(f, [780, 790, 806, 812, 818, 829], [0, 0.96, 0.95, 0.84, 0.62, 0]))
    if en <= 0:
        return out
    H, W = wall.shape
    y, x = torch.meshgrid((torch.arange(H, device=D) + 0.5) / kk - 0.5, (torch.arange(W, device=D) + 0.5) / kk - 0.5, indexing="ij")
    t = f / 29.921
    n = SL.tx(x / 420.0 - 0.04 * t, y / 420.0 + 0.06 * t) * 0.7 + SL.tx(x / 150.0 + 0.3, y / 170.0 + 0.15 * t) * 0.5
    sp = float(np.interp(f, [804, 816], [11.0, 6.5]))
    m = wsplat.blurk((wall * sm((410.0 - x) / 60.0))[None, None], sp * kk)[0, 0]
    m = sm(m * sp * 0.37) * (en * (1 + 0.16 * n)).clamp(0, 0.97)
    bl = wsplat.blurk(out.permute(2, 0, 1)[None], 5.0 * kk)[0].permute(1, 2, 0)
    c = 0.45 * bl + 0.55 * t3([0.47, 0.535, 0.565]) * (1 + 0.06 * n)[..., None]
    return out * (1 - m[..., None]) + c * m[..., None]


# second wave: upper edge of the closed white water to port, read off the clip in the same way
EDGE2 = {
    975: [(0, 190), (100, 187), (200, 194), (260, 208), (340, 232)],
    982: [(0, 197), (80, 200), (162, 206), (230, 213), (284, 227), (340, 240)],
    989: [(0, 185), (60, 184), (122, 187), (167, 189), (195, 199), (222, 210), (278, 227), (340, 243)],
    996: [(0, 174), (57, 168), (118, 170), (180, 174), (200, 178), (229, 199), (273, 213), (318, 232), (340, 238)],
    1003: [(0, 179), (56, 173), (111, 169), (167, 174), (214, 180), (239, 197), (278, 207), (328, 220), (345, 224)],
    1010: [(0, 190), (62, 183), (118, 180), (173, 183), (218, 193), (273, 207), (318, 218), (345, 224)],
    1017: [(0, 203), (33, 199), (111, 194), (183, 198), (244, 209), (328, 223), (345, 227)],
    1024: [(0, 203), (118, 200.5), (201, 206), (257, 214), (329, 223), (345, 227)],
    1031: [(0, 212), (83, 211), (167, 216.7), (239, 222), (328, 236), (345, 239)],
    1038: [(0, 221), (79, 216.7), (201, 223), (284, 232), (323, 239), (345, 243)],
    1046: [(0, 230), (90, 226), (201, 231), (284, 240), (345, 250)],
}


def second(out, sea, ship, w, f, kk):
    """974-1044: the white water to port of the bow is closed and smooth, with one clean upper edge; the foam map had a bay of dark water in it"""
    en = float(np.interp(f, [973, 980, 1035, 1044], [0, 1, 1, 0]))
    if en <= 0:
        return out
    H, W = sea.shape
    y, x = torch.meshgrid((torch.arange(H, device=D) + 0.5) / kk - 0.5, (torch.arange(W, device=D) + 0.5) / kk - 0.5, indexing="ij")
    t = f / 29.921
    a, b, u_ = key(EDGE2, f)
    gg = lambda p: np.interp(XG, [q[0] for q in p], [q[1] for q in p])
    e = t3((gg(a) * (1 - u_) + gg(b) * u_).astype(np.float32))
    u = ((x + 20.0) / 8.0).clamp(0, len(XG) - 1.001)
    i = u.long()
    v = u - i
    v = v * v * (3 - 2 * v)
    e_ = e[i] * (1 - v) + e[i + 1] * v
    n1 = SL.tx(x / 1000.0 + 0.015 * t, 0.2 + 0 * y + 0.05 * t)
    n2 = SL.tx(x / 330.0 + 0.3 - 0.02 * t, y / 700.0 + 0.06 * t)
    n3 = SL.tx(x / 130.0 + 0.7, y / 220.0 + 0.12 * t)
    soft = float(np.interp(f, [980, 996], [13.0, 5.0]))
    d = y - e_ + 1.4 * n1 + 1.5 * n2 + 1.1 * n3
    port = (1 - ship) * sm((352.0 - x) / 12.0) * sea
    cov = sm((d + 0.5 * soft) / soft)
    wb = wsplat.blurk((w * sea)[None, None], 3.0 * kk)[0, 0]
    k = (port * sm((wb - 0.62) / 0.2) * sm(d / 12.0))[..., None] + 1e-5
    q = wsplat.blurk(torch.cat([out * k, k], -1).permute(2, 0, 1)[None], 34.0 * kk)[0].permute(1, 2, 0)
    base = q[..., :3] / q[..., 3:].clamp(min=1e-5)
    base = base * (0.35 + 0.65 * sm(q[..., 3:] / 0.02)) + t3([0.66, 0.72, 0.765]) * (0.65 * (1 - sm(q[..., 3:] / 0.02)))
    m1 = SL.tx(x / 1500.0 + 0.2 - 0.02 * t, y / 700.0 + 0.02 * t)
    m2 = SL.tx(x / 700.0 + 0.6 - 0.03 * t, y / 300.0 + 0.04 * t)
    m3 = wsplat.blurk(SL.tx(x / 320.0 - 0.04 * t, y / 130.0 + 0.06 * t)[None, None], 1.3 * kk)[0, 0]
    c = base * (1 + 0.030 * m1 + 0.034 * m2 + 0.016 * m3)[..., None]
    sp = port * (1 - cov) * sm((d + 70.0) / 30.0) * float(np.interp(f, [973, 980, 1000, 1010], [0, 0.85, 0.85, 0])) * sm((x - 120.0) / 50.0)
    lo = wsplat.blurk(torch.cat([out * port[..., None], port[..., None]], -1).permute(2, 0, 1)[None], 5.0 * kk)[0].permute(1, 2, 0)
    out = out + (lo[..., :3] / lo[..., 3:].clamp(min=0.02) - out) * (sp * en)[..., None]  # what stands above it at first is spray, not specks
    A = (cov * port * en * sm((d + 2.0) / 4.0).clamp(min=0))[..., None]
    return out * (1 - A) + c * A


def puff(out, ship, wall, f, kk):
    """814-872: spray hangs along the port side of the bow, some 80 points wide, and veils the frames of the bulwark a little"""
    en = float(np.interp(f, [812, 819, 838, 850, 862, 876], [0, 0.92, 0.92, 0.80, 0.55, 0]))
    if en <= 0:
        return out
    H, W = ship.shape
    m = ship[:, : int(430 * kk)] > 0.5
    g = m.any(1).cpu().numpy()
    i = m.float().argmax(1).cpu().numpy()
    r = np.where(g)[0]
    r = r[(r > 60 * kk) & (r < 330 * kk)]
    if len(r) < 9:
        return out
    top = r[0]
    yy = np.arange(H)
    xl = np.interp(yy, r, i[r])
    k = int(9 * kk) * 2 + 1
    xl = np.convolve(np.pad(xl, k // 2, mode="edge"), np.ones(k) / k, "valid")
    xl = np.minimum(xl, np.interp(yy, [top, top + 34 * kk], [xl[min(top + int(34 * kk), H - 1)] + 34 * kk, xl[min(top + int(34 * kk), H - 1)]]))
    xl = t3((xl / kk).astype(np.float32))[:, None]
    y, x = torch.meshgrid((torch.arange(H, device=D) + 0.5) / kk - 0.5, (torch.arange(W, device=D) + 0.5) / kk - 0.5, indexing="ij")
    t = f / 29.921
    d = xl - x
    n1, n2 = wsplat.blurk(
        torch.stack([SL.tx(x / 900.0 - 0.03 * t, y / 1000.0 + 0.04 * t), SL.tx(x / 420.0 + 0.4 - 0.05 * t, y / 460.0 + 0.08 * t)])[:, None], 3.4 * kk
    )[:, 0]
    a = (
        sm((96.0 + 20.0 * n1 + 14.0 * n2 - d) / 62.0)
        * sm((y - top / kk + 2.0 + 9.0 * n1 + 5.0 * n2) / 34.0)
        * (0.88 + 0.15 * n1 + 0.12 * n2).clamp(0.3, 1.15)
        * en
    )
    a = a * (1 - ship) + a * 0.52 * wall * sm((d + 34.0) / 30.0)
    a = wsplat.blurk(a.clamp(0, 0.92)[None, None], 1.3 * kk)[0, 0][..., None]
    c = t3([0.425, 0.474, 0.490]) * (1 + 0.10 * n1 + 0.09 * n2)[..., None]
    o_ = (1 - ship)[..., None]
    q = wsplat.blurk(torch.cat([out * o_, o_], -1).permute(2, 0, 1)[None], 6.0 * kk)[0].permute(1, 2, 0)
    ab = (a * 1.35).clamp(0, 1) * o_
    out = out * (1 - ab) + q[..., :3] / q[..., 3:].clamp(min=0.02) * ab
    return out * (1 - a) + c * a  # no streaks of the sea show through


def flat(out, sheet, f, kk):
    """808-842: the white water on the foredeck lies smooth, the clip shows no lumps in it"""
    en = float(np.interp(f, [806, 812, 830, 842], [0, 0.9, 0.8, 0]))
    if en <= 0:
        return out
    m = sheet.float()[..., None]
    q = wsplat.blurk(torch.cat([out * m, m], -1).permute(2, 0, 1)[None], 5.5 * kk)[0].permute(1, 2, 0)
    lo = q[..., :3] / q[..., 3:].clamp(min=0.02)
    d = out - lo
    d = d * (1 - 0.85 * sm((lo.mean(-1, keepdim=True) * 0.30 - d.mean(-1, keepdim=True).abs()) / (lo.mean(-1, keepdim=True) * 0.12)))
    return out * (1 - m * en) + (lo + d) * m * en


def measure(n="3"):
    """clip and film on the same grid of compass bearing and height; every value is the median over some 45 points along the horizon and 13 frames, so what hangs on the window (streams, drops) falls out"""
    os.environ["DOWN"] = "2"
    os.environ["NOBROAD"] = "1"
    import yuv, cv2, seacam, comp, final, after as B_
    from glass import Glass
    from scipy.ndimage import gaussian_filter as gn, gaussian_filter1d as g1
    from numpy.lib.stride_tricks import sliding_window_view as sw
    import warnings

    warnings.simplefilter("ignore")
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    G = Glass(960)
    F = GRP[0] + GRP[1]
    fa = np.array(F)
    V = {f: rd(f)[:360, :626].astype(np.float32) for f in F}
    g = np.zeros((len(F), len(EL), len(AZ), 3), np.float32)
    B0 = seacam.cam(800)[1]
    a0 = float(np.arctan2(B0[2][1], B0[2][0]))
    a_, e_ = np.meshgrid(np.radians(AZ), np.radians(EL))
    d3 = np.stack([np.cos(e_) * np.cos(a_ + a0), np.cos(e_) * np.sin(a_ + a0), np.sin(e_)], -1)
    hw = 5
    lw = np.array([0.114, 0.587, 0.299])

    def rows(v, ok, mx, my):  # on the grid, median along the horizon
        q = cv2.remap(v, mx, my, cv2.INTER_LINEAR, borderValue=(np.nan,) * 3)
        q[~ok] = np.nan
        p = np.pad(q, ((0, 0), (hw, hw), (0, 0)), constant_values=np.nan)
        w = sw(p, 2 * hw + 1, axis=1)
        m = np.nanmedian(w, -1)
        m[np.isfinite(w[:, :, 0]).sum(-1) < 6] = np.nan
        return m

    for r in range(int(n)):
        B_._c["t"] = dict(f=fa, g=g.copy())
        U = np.full(g.shape, np.nan, np.float32)
        for q, f in enumerate(F):
            with torch.no_grad():
                sc_ = final.scene((HEAVY + "r1920"), f)
                S, T = G.window(f)
                gs, gt, m = G.streams(f, S, T)
                al = m if G.rib is None else torch.maximum(m, G.rib[0])
                G.bare = True
                im = (G.shoot(f, sc_, grain=0.0) * 255).cpu().numpy()[..., ::-1]
                G.bare = False
                hd = comp._g["hard"][1] if comp._g.get("hard", (0,))[0] == f else torch.zeros_like(al)
            im, al, hd = [
                cv2.resize(np.ascontiguousarray(v), (626, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
                for v in (im[:552], al.float().cpu().numpy()[:552], hd.float().cpu().numpy()[:552])
            ]
            ed = np.interp(np.arange(626), XG, edge(f))
            y = np.arange(360)[:, None]
            k5 = np.ones((9, 9), np.uint8)
            ok = (
                (y < ed[None] - 6) & (cv2.dilate((al > 0.04).astype(np.uint8), k5) == 0) & (cv2.dilate((hd > 0.05).astype(np.uint8), k5) == 0)
            ).astype(np.float32)
            A = np.asarray(seacam.cam(f)[1])
            c = d3 @ A.T
            mx, my = (506.6 * c[..., 0] / c[..., 2] + 312.5).astype(np.float32), (506.6 * c[..., 1] / c[..., 2] + 179.5).astype(np.float32)
            ins = (c[..., 2] > 0.2) & (mx > 2) & (mx < 623) & (my > 2) & (my < 357)
            og = (cv2.remap(ok, mx, my, cv2.INTER_LINEAR, borderValue=0) > 0.99) & ins & (EL[:, None] < -2.2)
            a, b = rows(V[f], og, mx, my), rows(im, og, mx, my)
            U[q] = 2.2 * np.log((a + 6.0) / (b + 6.0))
        d = np.zeros_like(g)
        for grp in GRP:
            ix = [F.index(f) for f in grp]
            W_ = U[ix]
            Q = np.pad(W_, ((3, 3), (0, 0), (0, 0), (0, 0)), constant_values=np.nan)
            M = np.nanmedian(sw(Q, 7, axis=0), -1)
            L = M @ lw
            ch = M - L[..., None]
            k_ = np.isfinite(L).astype(np.float32)
            z = lambda v, s_: gn(np.nan_to_num(v) * k_, s_) / np.maximum(gn(k_, s_), 1e-3)
            near = np.clip(gn(k_, (1.2, 2.5, 5.0)) / 0.12, 0, 1)
            l1 = np.where(k_ > 0, z(L, (0.8, 0.5, 0.6)), z(L, (1.2, 2.5, 5.0))) * near
            c1 = np.clip(np.stack([z(ch[..., i], (1.5, 5.0, 12.0)) for i in range(3)], -1), -0.10, 0.10) * near[..., None]
            d[ix] = (l1[..., None] + c1)[..., ::-1]
        print("round", r, "mean |log| %.3f" % np.nanmean(np.abs(U)), flush=True)
        g = np.clip(g + (1.0 if r == 0 else 0.85) * d, -1.3, 1.0).astype(np.float32)
    np.savez_compressed(R_ + "ref/after_tone.npz", f=fa, g=g)
    print("written")


def paint(out, hard, f, kk):
    """out: linear picture; hard: what stands in front of the white water (gun deck, rails, gun)"""
    if not 738 <= f <= 826:
        return out
    H, W = hard.shape
    y, x = torch.meshgrid((torch.arange(H, device=D) + 0.5) / kk - 0.5, (torch.arange(W, device=D) + 0.5) / kk - 0.5, indexing="ij")
    t = f / 29.921
    iv = lambda *v: float(np.interp(f, v[0::2], v[1::2]))
    e = edge(f).astype(np.float32)
    u = ((x + 20.0) / 8.0).clamp(0, len(XG) - 1.001)
    i = u.long()
    w = u - i
    w = w * w * (3 - 2 * w)
    E = t3(e)
    e_ = E[i] * (1 - w) + E[i + 1] * w
    n1 = SL.tx(x / 900.0 + 0.02 * t, y / 1100.0 + 0.03 * t)
    n2 = SL.tx(x / 330.0 + 0.3 - 0.03 * t, y / 400.0 + 0.05 * t)
    n3 = SL.tx(x / 120.0 + 0.7, y / 170.0 + 0.10 * t)
    d = y - e_ + 5.0 * n1 + 4.0 * n2 + 2.4 * n3
    on = iv(738, 0, 742, 1, 812, 1, 826, 0)
    cov = sm((d + 4.0) / iv(738, 14.0, 752, 9.0, 782, 8.0, 826, 10.0))
    mist = 0.34 * torch.exp(-(-d).clamp(min=0) / 13.0)  # a little spray hangs over the edge
    A = (cov + (1 - cov) * mist) * (1 - hard) * on
    free = (1 - hard) * cov + 1e-4
    q = wsplat.blurk(torch.cat([out * free[..., None], free[..., None]], -1).permute(2, 0, 1)[None], 26.0 * kk)[0].permute(1, 2, 0)
    base = q[..., :3] / q[..., 3:].clamp(min=1e-4)
    lum = base.mean(-1, keepdim=True)
    ref = t3([0.655, 0.715, 0.765])
    base = base * 0.35 + ref * 0.65
    m1 = SL.tx(x / 1500.0 + 0.2 - 0.02 * t, y / 1000.0 + 0.02 * t)
    m2 = SL.tx(x / 620.0 + 0.6 - 0.03 * t, y / 420.0 + 0.04 * t)
    m3 = wsplat.blurk(SL.tx(x / 260.0 - 0.04 * t, y / 200.0 + 0.06 * t)[None, None], 1.2 * kk)[0, 0]
    st = 0.050 * m1 + 0.045 * m2 + 0.022 * m3
    c = base * (1 + st)[..., None] * (1 + 0.05 * torch.exp(-d.clamp(min=0) / 16.0))[..., None]  # broad soft light and shade, brighter along the edge
    h = 0 * x
    for T in HOLE:
        if not min(T) <= f <= max(T):
            continue
        a, b, u_ = key(T, f)
        cx, cy, rx, ry, dp = [p * (1 - u_) + q_ * u_ for p, q_ in zip(a, b)]
        r = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        h = torch.maximum(h, dp * sm((1.75 - r + 0.60 * n1 + 0.40 * n2 + 0.07 * n3) / 2.0))
    c = c * (1 - h[..., None] * t3([0.44, 0.33, 0.30]))
    return out * (1 - A[..., None]) + c * A[..., None]


if __name__ == "__main__":
    import sys

    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    dict(measure=measure)[sys.argv[1]](*sys.argv[2:])
