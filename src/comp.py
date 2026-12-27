"""Compositing: haze, mist, sky ... on the GPU (torch). comp.py exrdir simdir out.jpg frames [x0 y0 x1 y1]  -> pairs with the original"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2, torch, torch.nn.functional as TF, OpenEXR

sys.path.insert(0, (PROJ + "src"))
import seacam

D = "cuda"
R = PROJ
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
T3 = lambda q: torch.tensor(lin(np.array(q) / 255.0).astype(np.float32), device=D)
srgb = lambda l: torch.where(l <= 0.0031308, l * 12.92, 1.055 * l.clamp(min=1e-9) ** (1 / 2.4) - 0.055)
SKYT, SKYB = T3([212, 214, 217]), T3([199, 202, 206])
HAZE = T3([196, 199, 203])


def turn(
    fn, A_
):  # pictures rendered before the shake of the phone was known: a turn of the camera needs no depth, only another sampling; pictures rendered with it have a file .new beside them
    f = int(os.path.basename(fn)[:4])
    J = seacam.jolt(f)
    if np.abs(J - np.eye(3)).max() < 1e-6 or os.path.exists(fn[:-4] + ".new"):
        return A_
    H, W = A_[1].shape
    F_ = 506.6 * W / 626
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    o = torch.stack([(xx + 0.5 - W / 2) / F_, (yy + 0.5 - H / 2) / F_, torch.ones_like(xx)], -1) @ torch.tensor(J.astype(np.float32), device=D)
    g = torch.stack([o[..., 0] / o[..., 2] * F_ / (W / 2), o[..., 1] / o[..., 2] * F_ / (H / 2)], -1)[None]
    c = lambda a: (
        None
        if a is None
        else (lambda q: q[0].permute(1, 2, 0) if a.ndim == 3 else q[0, 0])(
            TF.grid_sample(
                (a if a.ndim == 3 else a[..., None]).permute(2, 0, 1)[None], g, mode="bicubic", padding_mode="reflection", align_corners=False
            )
        )
    )
    n = lambda a: TF.grid_sample(a[None, None], g, mode="nearest", padding_mode="reflection", align_corners=False)[0, 0]
    load.E, load.w, load.wa = c(load.E).clamp(min=0), c(load.w).clamp(min=0), c(load.wa)
    return [c(A_[0]).clamp(min=0), n(A_[1]) / o[..., 2], n(A_[2])]


def load(fn):
    f = OpenEXR.File(fn)
    g = {}
    [g.update({k: v.pixels for k, v in p.channels.items()}) for p in f.parts]
    t = lambda k: torch.tensor(g[k].astype(np.float32), device=D)
    load.E, load.w, load.wa = t("ViewLayer.Emission"), t("ViewLayer.fo.X"), t("ViewLayer.wa.X") if "ViewLayer.wa.X" in g else None
    A_ = turn(fn, [t("ViewLayer.Combined"), t("ViewLayer.Depth.Z"), t("ViewLayer.Object Index.X")])
    return A_ if DOWN < 2 else small(A_)


DOWN = int(os.environ.get("DOWN", "1"))
NOWHITE = os.environ.get("NOWHITE") == "1"
LOOK = os.environ.get("LOOK", "dclswpti" if os.path.exists((PROJ + "ref/flines_a.npz")) else "dclspti")  # quick looks: half the size, without spray


def mend(
    C, Z, I
):  # in frames 201-205 and 426-431 the mesh of the sea ends a few lines above the lower edge of the picture: the water goes on there, turned over at the edge
    H, W = Z.shape
    h0 = int(H * 0.9)
    gap = C[h0:, :, 3] < 0.99
    if not bool(gap.any()):
        return C, Z, I
    y0 = torch.where(gap.any(0), gap.float().argmax(0) + h0, torch.full((W,), H, device=D))
    r = torch.arange(H, device=D)[:, None].expand(H, W)
    r = torch.where(r >= y0[None], (2 * y0[None] - 1 - r).clamp(min=0), r)
    t = lambda a: None if a is None else (a.gather(0, r) if a.dim() == 2 else a.gather(0, r[..., None].expand(-1, -1, a.shape[2])))
    load.E, load.w, load.wa = t(load.E), t(load.w), t(load.wa)
    return t(C), t(Z), t(I)


def small(A_):
    d = DOWN
    H, W = A_[1].shape
    H2, W2 = H // d, W // d
    ar = lambda a: TF.avg_pool2d((a if a.ndim == 3 else a[..., None])[: H2 * d, : W2 * d].permute(2, 0, 1)[None], d)[0].permute(1, 2, 0)
    ne = lambda a: a[: H2 * d : d, : W2 * d : d].contiguous()
    load.E, load.w = ar(load.E), ar(load.w)[..., 0]
    load.wa = ar(load.wa)[..., 0] if load.wa is not None else None
    return [ar(A_[0]), ne(A_[1]), ne(A_[2])]


GS = float(os.environ.get("GS", ".12"))
_g = {}
HERO = os.environ.get("HERO", "1") == "1"
import wsplat


def white(sim, f, W, H, Z, **k):
    fn = f"{sim}/w_{f:04d}.npz"
    if not os.path.exists(fn) or NOWHITE or 563 <= f < 572:
        return []  # from 563 the water lies on the window itself: glass.closing()
    z = np.load(fn)
    eye, A, S, M = seacam.cam(f)
    e1, e0 = seacam.cam(f + 0.5)[0], seacam.cam(f - 0.5)[0]
    hv = float(np.interp(f, [519.4, 520.6], [0, 1])) if HERO and f < 572 else 0.0
    g0 = (
        float(np.interp(f, [447, 456, 498, 505], [0, 0.12, 0.12, 0.03])) if 446 <= f < 572 else 1.0
    )  # the crest carries its own white water now; what is left of the bow splash of the run before is no part of this run
    if hv <= 0 and not 446 <= f < 572:  # the smaller splashes: clouds at their measured places, the simulated drops only as single drops around them
        import plume

        zp = k.pop("Zs", Z)
        a = wsplat.layers(
            z,
            eye,
            A,
            W,
            H,
            Z,
            vship=(e1 - e0) * 29.921,
            **{
                **k,
                "gain": k.get("gain", 1.0) * GS * float(np.interp(f, [338, 348, 398, 406, 1244, 1262], [1, 0, 0, 1, 1, 0.30])),
                "mist": k.get("mist", 1.0) * (float(np.interp(f, [838, 880], [1, 0])) if f > 600 else 0.0),
            },
        )
        a = (
            [
                (
                    t
                    * (zp <= 0.1)
                    * float(np.interp(f, [221, 230, 250, 262, 430, 438], [0.7, 0.12, 0.12, 0.7, 0.7, 0.3]))
                    * (1 - 0.7 * __import__("splash").on(f)),
                    *r,
                )
                for t, *r in a
            ]
            if f < 446
            else a
        )
        return sorted(a + plume.layers(f, eye, A, W, H, zp), key=lambda q: -q[3])
    side = []
    if 512 < f < 554:
        import plume

        g_ = float(np.interp(f, [532, 538, 541, 548], [1.0, 1.16, 1.24, 1.22]))
        side = [(t, c * g_, g, z) for t, c, g, z in plume.layers(f, eye, A, W, H, k.get("Zs", Z))]
        g0 *= float(np.interp(f, [510, 513], [1.0, 0.02]))  # thrown out to port by the flare of the bow: outline measured on the original
    if hv <= 0:
        k.pop("Zs", None)
        return sorted(
            side
            + wsplat.layers(
                z,
                eye,
                A,
                W,
                H,
                Z,
                vship=(e1 - e0) * 29.921,
                **({**k, "gain": k.get("gain", 1.0) * g0, **({"mist": 0.0} if f > 512 else {})} if g0 < 1 else k),
            ),
            key=lambda q: -q[3],
        )
    import vol

    Zs = k.pop("Zs", Z)
    a = vol.layers(z, f, eye, A, W, H, Zs)
    fz = vol.fringe(f)
    a = a + (
        wsplat.layers(
            fz,
            eye,
            A,
            W,
            H,
            Zs,
            vship=(e1 - e0) * 29.921,
            soft=0.0,
            budget=5e6,
            gain=float(np.interp(f, [520, 523, 527, 531, 535, 536], [0.05, 0.12, 0.16, 0.06, 0.01, 0.0])),
        )
        if fz is not None
        else []
    )
    b = (
        wsplat.layers(z, eye, A, W, H, Z, vship=(e1 - e0) * 29.921, gain=0.004, mist=0.0)
        if hv >= 1
        else [(t * (1 - hv) * g0, *r) for t, *r in wsplat.layers(z, eye, A, W, H, Z, vship=(e1 - e0) * 29.921)]
    )
    a = [(t * hv, *r) for t, *r in a]
    return sorted(a + b + side, key=lambda q: -q[3])  # the great wave: white water as a lit volume, single drops on top


WHITE, SHN, SHG = [
    torch.tensor(q, device=D) for q in ([0.90, 0.935, 0.95], [0.50, 0.535, 0.555], [0.38, 0.66, 0.69])
]  # lit foam, its shade in spray, its shade in green water
SEA = dict(
    L=222.0, d0=64.4, gE=(0.583, 0.675, 0.662), gG=(1.409, 1.724, 1.863), hz=(0.599, 0.674, 0.736), off=(-0.0052, -0.0064, 0.0008), gF=1.38
)  # light from inside / mirrored light, fitted to the original at 12-200 m (gradefit2.py)
SHIP = (1.36, 1.33, 1.36)  # light on the ship against the render, measured (shipcol.py)
FOG = (
    [
        599,
        600,
        735,
        752,
        775,
        800,
        838,
        850,
        864,
        876,
        888,
        893,
        896,
        898,
        900,
        905,
        920,
        929,
        936,
        942,
        948,
        952,
        956,
        960,
        964,
        968,
        972,
        980,
        986,
        1195,
        1201,
        1210,
        1222,
        1232,
        1246,
        1255,
        1264,
        1273,
        1282,
        1291,
        1300,
    ],
    [
        0,
        0.02,
        0.02,
        0.010,
        0.004,
        0,
        0.002,
        0.007,
        0.008,
        0.007,
        0.007,
        0.006,
        0.007,
        0.018,
        0.031,
        0.038,
        0.060,
        0.20,
        0.42,
        0.40,
        0.26,
        0.17,
        0.10,
        0.055,
        0.028,
        0.013,
        0.005,
        0.001,
        0,
        0,
        0.002,
        0.0035,
        0.0045,
        0.007,
        0.0115,
        0.0135,
        0.0175,
        0.0135,
        0.016,
        0.015,
        0.011,
    ],
)
KEY = np.array(
    [
        (0, 1, 1, 1, 1),
        (514, 1, 1, 1, 1),
        (518, 0.90, 0.90, 0.90, 1),
        (524, 0.88, 0.88, 0.88, 1),
        (530, 0.84, 0.845, 0.845, 0.92),
        (537, 0.775, 0.81, 0.83, 0.78),
        (545, 0.735, 0.795, 0.84, 0.64),
        (556, 0.64, 0.69, 0.74, 0.50),
        (563, 0.62, 0.67, 0.715, 0.36),
        (570, 0.61, 0.66, 0.71, 0.26),
        (572, 0.60, 0.65, 0.69, 0.25),
        (573, 1, 1, 1, 1),
    ],
    float,
)  # light in the cloud while the wave closes over the ship: spray r g b, all solid things
DECK = (
    [735, 780, 790, 800, 812, 826, 840, 856, 870, 895, 910, 930, 965, 972, 980, 990, 1000, 1012, 1026, 1040, 1062, 1075, 1090, 1105, 1140],
    [
        1.25,
        1.25,
        1.40,
        1.38,
        1.32,
        1.35,
        1.36,
        1.25,
        1.15,
        1.14,
        1.10,
        1.10,
        1.16,
        1.16,
        1.27,
        1.48,
        1.42,
        1.60,
        1.56,
        1.50,
        1.49,
        1.40,
        1.29,
        1.14,
        1.10,
    ],
    [
        1.17,
        1.17,
        1.31,
        1.25,
        1.22,
        1.26,
        1.28,
        1.22,
        1.14,
        1.14,
        1.10,
        1.10,
        1.12,
        1.12,
        1.22,
        1.39,
        1.34,
        1.50,
        1.48,
        1.43,
        1.40,
        1.32,
        1.23,
        1.12,
        1.08,
    ],
    [
        1.10,
        1.10,
        1.22,
        1.155,
        1.08,
        1.14,
        1.17,
        1.12,
        1.05,
        1.04,
        1.00,
        1.00,
        1.05,
        1.06,
        1.15,
        1.29,
        1.27,
        1.40,
        1.38,
        1.33,
        1.33,
        1.24,
        1.16,
        1.06,
        1.04,
    ],
)  # deckcal.py
HZN = [
    float(q) for q in os.environ.get("HZN", "190,130,5.0").split(",")
]  # soft horizon: from this distance on, over so many metres, blur in points of the clip
SHC, SHG_ = float(os.environ.get("SHC", ".72")), 0.42  # contrast of details on the ship, on the covered gun close to the window
_c = {}


def tone(f):  # light on water (near, middle, far), ship and sky against the original, measured (seacal.py)
    if "t" not in _c:
        import json

        fn = R + "ref/seacol.json"
        _c["t"] = (
            {n: (np.array([q[0] for q in v], float), np.array([q[1] for q in v], float)) for n, v in json.load(open(fn)).items()}
            if os.path.exists(fn)
            else {}
        )
    return {n: torch.tensor([np.interp(f, a, b[:, i]) for i in range(3)], device=D, dtype=torch.float32) for n, (a, b) in _c["t"].items()}


sm_ = lambda x: x.clamp(0, 1) ** 2 * (3 - 2 * x.clamp(0, 1))


def SMB(x, m, sg):
    m = m.float()
    q = wsplat.blurk(torch.stack([x * m, m])[None], sg)[0]
    return q[0] / q[1].clamp(min=1e-3)  # blur that does not look over the edge of a mask


t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)


def scene(ex, sim, f, **k):  # linear picture without glass and phone
    zl = k.pop("zl", None)
    q = SEA | {a: b for a, b in k.items() if a in SEA}
    k = {a: b for a, b in k.items() if a not in SEA}
    L, d0 = q["L"] * float(np.interp(f, [488, 502, 530, 545], [1.0, 0.50, 0.50, 1.0])), q["d0"]
    C, Z, I = load(f"{ex}/{f:04d}.exr")
    C, Z, I = mend(C, Z, I) if 200 < f < 206 or 425 < f < 432 else (C, Z, I)
    H, W = Z.shape
    eye, A, S, M = seacam.cam(f)
    kk = W / 626
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    vx, vy = (xx + 0.5 - 312.5 * kk - 0.5 * kk) / (506.6 * kk), (yy + 0.5 - 179.5 * kk - 0.5 * kk) / (506.6 * kk)
    ln = torch.sqrt(1 + vx**2 + vy**2)
    el = (vx * float(A[0, 2]) + vy * float(A[1, 2]) + float(A[2, 2])) / ln  # height angle of every ray
    a = C[..., 3:].clamp(0, 1)
    Zs = torch.where(a[..., 0] > 0.02, Z * ln, 0 * Z)
    rgb = C[..., :3]
    sea = (I - 1).abs() < 0.5
    if (
        156 < f < 237 and LOOK and os.path.exists(R + "ref/patch.npz")
    ):  # thin spray blew over the white patch beside the ship and the foam map lost it there: closed white inside the measured outline (patchmask.py), none of the lace that was only spray to starboard of it
        import sealook as SL

        if "patch" not in _g:
            _g["patch"] = dict(np.load(R + "ref/patch.npz"))
        z_ = _g["patch"]
        i_ = int(np.searchsorted(z_["f"], f))
        on_ = float(np.interp(f, [156, 160, 230, 237], [0, 1, 1, 0]))
        m_ = TF.interpolate(
            torch.tensor(z_["m"][i_].astype(np.float32) / 255, device=D)[None, None],
            (int(round(360 * kk)), int(round(626 * kk))),
            mode="bicubic",
            align_corners=False,
        )[0, 0]
        m_ = TF.pad(m_, (0, max(0, W - m_.shape[1]), 0, max(0, H - m_.shape[0])))[:H, :W]
        P_w = (vx[..., None] * t3(A[0]) + vy[..., None] * t3(A[1]) + t3(A[2])) * Z[..., None] + t3(eye)
        n_ = SL.tx(P_w[..., 0] / 11.0, P_w[..., 1] / 11.0) * 0.55 + SL.tx(P_w[..., 0] / 4.1 + 0.3, P_w[..., 1] / 4.1) * 0.45
        m_ = sm_((m_ - 0.5 + 0.13 * n_) / 0.34 + 0.5) * sea * on_
        x6_, y6_ = xx / kk, yy / kk
        bx = (
            sm_((x6_ - 168.0) / 40.0)
            * sm_((332.0 - x6_) / 30.0)
            * sm_((y6_ - 196.0) / 26.0)
            * sm_((372.0 - y6_) / 40.0)
            * sea
            * 0.88
            * float(np.interp(f, [158, 164, 186, 193], [0, 1, 1, 0]))
            * (1 - m_)
        )
        b2 = (
            sm_((x6_ - float(np.interp(f, [199, 212, 230], [205.0, 178.0, 168.0]))) / 34.0)
            * sm_((338.0 - x6_) / 24.0)
            * sm_((y6_ - 232.0) / 26.0)
            * sea
            * 0.90
            * float(np.interp(f, [199, 204, 228, 235], [0, 1, 1, 0]))
            * (1 - m_)
        )
        bx = torch.maximum(bx, b2)
        fw_ = t3([0.50, 0.53, 0.555])
        w0_ = load.w.clamp(0, 1)
        rgb = rgb - fw_ * (w0_ * bx)[..., None]
        load.w = w0_ * (1 - bx)
        load.w = load.w * (1 - m_) + m_
        load.E = load.E * (1 - m_)[..., None]
        rgb = (rgb * (1 - m_)[..., None] + t3([0.690, 0.739, 0.787]) * (0.985 + 0.03 * n_)[..., None] * m_[..., None]).clamp(min=0)
    if 41 < f < 61 and LOOK:  # the same at the left edge: a closed white oval where the clip has only lace
        x6_, y6_ = xx / kk, yy / kk
        w_ = load.w.clamp(0, 1)
        m_ = (
            sm_(
                (
                    1.25
                    - (
                        ((x6_ - float(np.interp(f, [42, 44, 48, 52, 56, 60], [46.0, 41.7, 22.5, 15.6, 8.0, 0.0]))) / 34.0) ** 2
                        + ((y6_ - 258.0) / 9.0) ** 2
                    )
                )
                / 0.5
            )
            * float(np.interp(f, [41, 43, 58, 61], [0, 1, 1, 0]))
            * sm_((w_ - 0.30) / 0.30)
            * sea
        )
        ok_ = (sea & (w_ < 0.22)).float()[None, None]
        fl_ = wsplat.blurk(torch.cat([rgb.permute(2, 0, 1)[None] * ok_, load.E.permute(2, 0, 1)[None] * ok_, ok_], 1), 7.0 * kk)[0]
        fl_ = (fl_[:6] / fl_[6:].clamp(min=0.02)).permute(1, 2, 0)
        rgb = rgb * (1 - m_)[..., None] + fl_[..., :3] * m_[..., None]
        load.w = load.w * (1 - m_) + 0.12 * m_
        load.E = load.E * (1 - m_)[..., None] + fl_[..., 3:] * m_[..., None]
    if (
        344 < f < 368 and LOOK
    ):  # two closed white ovals below the lip of a small wave at port: the foam map stretched over a steep back; the clip shows only the lip itself, a thin bright line. Taken down to what the water around them has
        x6_, y6_ = xx / kk, yy / kk
        w_ = load.w.clamp(0, 1)
        on_ = float(np.interp(f, [344, 347, 364, 368], [0, 1, 1, 0]))
        m_ = 0.0
        for cx_, cy_, rx_, ry_ in (
            (float(np.interp(f, [346, 350, 358, 364], [122, 121, 122, 124])), 181.6, 30.0, 7.5),
            (float(np.interp(f, [346, 352, 364], [186, 188, 185])), float(np.interp(f, [346, 356, 364], [180, 178.4, 180])), 32.0, 7.5),
        ):
            m_ = m_ + (1 - m_) * sm_((1.25 - (((x6_ - cx_) / rx_) ** 2 + ((y6_ - cy_) / ry_) ** 2)) / 0.5)
        ok_ = (sea & (w_ < 0.22)).float()[None, None]
        fl_ = wsplat.blurk(torch.cat([rgb.permute(2, 0, 1)[None] * ok_, load.E.permute(2, 0, 1)[None] * ok_, ok_], 1), 7.0 * kk)[0]
        fl_ = (fl_[:6] / fl_[6:].clamp(min=0.02)).permute(1, 2, 0)
        m_ = m_ * on_ * sm_((w_ - 0.16) / 0.22) * sea
        rgb = rgb * (1 - m_)[..., None] + fl_[..., :3] * m_[..., None]
        load.w = load.w * (1 - m_)
        load.E = load.E * (1 - m_)[..., None] + fl_[..., 3:] * m_[..., None]
    if (
        511 < f < 529 and LOOK
    ):  # the simulation has foam on the face of the great wave where the bow only just meets it; the clip shows dark water there until the sheet goes up (over.py)
        q_ = ((vx[..., None] * t3(A[0]) + vy[..., None] * t3(A[1]) + t3(A[2])) * Z[..., None] + t3(eye - S)) @ t3(M) + t3(seacam.G)
        nr_ = wsplat.blurk((((I - 1).abs() >= 0.5) & (Z > 0)).float()[None, None], 11.0 * kk)[0, 0]
        m_ = (
            sm_((nr_ - 0.022) / 0.10)
            * sm_((q_[..., 0] - 12.5) / 2.0)
            * sm_((10.0 - q_[..., 1].abs()) / 2.5)
            * sea
            * float(np.interp(f, [511, 514, 523, 529], [0, 1, 1, 0]))
        )
        w_ = load.w.clamp(0, 1)
        ok_ = (sea & (w_ < 0.22)).float()[None, None]
        fl_ = wsplat.blurk(torch.cat([rgb.permute(2, 0, 1)[None] * ok_, load.E.permute(2, 0, 1)[None] * ok_, ok_], 1), 13.0 * kk)[0]
        fl_ = (fl_[:6] / fl_[6:].clamp(min=0.02)).permute(1, 2, 0)
        m_ = m_ * sm_((w_ - 0.06) / 0.16)
        bc_ = float(np.interp(f, [512, 514, 526, 528], [0, 1, 1, 0]))
        m_ = torch.maximum(
            m_,
            bc_
            * sea
            * sm_((w_ - 0.30) / 0.30)
            * sm_(
                (
                    1.3
                    - (
                        (
                            (xx / kk - float(np.interp(f, [514, 516, 518, 520, 522, 524, 526], [247.0, 247.0, 250.0, 245.4, 245.0, 244.3, 244.0])))
                            / 14.0
                        )
                        ** 2
                        + (
                            (yy / kk - float(np.interp(f, [514, 516, 518, 520, 522, 524, 526], [247.0, 229.7, 211.5, 193.8, 172.6, 153.8, 135.0])))
                            / 15.0
                        )
                        ** 2
                    )
                )
                / 0.6
            ),
        )
        rgb = rgb * (1 - m_)[..., None] + fl_[..., :3] * m_[..., None]
        load.w = load.w * (1 - m_)
        load.E = load.E * (1 - m_)[..., None] + fl_[..., 3:] * m_[..., None]  # and a round ball of closed foam at port
    if 600 < f < 1140 or f > 1252:  # water on the deck is not sea: it goes with the ship, by its share
        r_ = (
            vx[..., None] * torch.tensor(A[0], device=D).float()
            + vy[..., None] * torch.tensor(A[1], device=D).float()
            + torch.tensor(A[2], device=D).float()
        )
        q_ = (r_ * Z[..., None] + torch.tensor(eye - S, device=D).float()) @ torch.tensor(M, device=D).float() + torch.tensor(
            seacam.G, device=D
        ).float()
        q_sh = q_
        dk0 = sea & (q_[..., 2] > -0.25) & (q_[..., 2] < 2.0) & (q_[..., 0] > 2.5) & (q_[..., 0] < 25.0) & (q_[..., 1].abs() < 5.8)
        sea = sea & ~dk0
    E, w = load.E, load.w[..., None].clamp(0, 1)
    G = (rgb - E - w * t3([0.50, 0.53, 0.555])).clamp(min=0) * ((1 - w) * 1.25).clamp(0, 1)
    wE = float(np.interp(f, [440, 452, 486, 499], [0, 1, 1, 0])) * sm_((w - 0.30) / 0.35)
    g = (
        rgb
        + E * (t3(q["gE"]) - 1) * (1 - wE)
        + G * (t3(q["gG"]) - 1)
        + t3(q["off"]) * (1 - w)
        + (rgb - E).clamp(min=0) * w**2 * (q["gF"] - 1) * (1.0 if f < 600 else 0.6)
    ).clamp(min=0.001)
    yg = (
        (g @ t3([0.2126, 0.7152, 0.0722]))[..., None]
        * t3([0.915, 1.012, 1.10])
        * float(np.interp(f, [452, 474, 482, 498], [0.96, 0.93, 0.835, 0.79]))
    )
    g = g * (1 - wE) + yg * wE
    rgb = torch.where(sea[..., None], g, rgb)
    ky = t3([np.interp(f, KEY[:, 0], KEY[:, i]) for i in (1, 2, 3, 4)])
    shp = (a[..., 0] - load.wa).clamp(0, 1)[..., None] if load.wa is not None else ((I - 2).abs() < 0.5).float()[..., None]
    rgb = rgb * (1 + shp * (t3(SHIP) - 1))
    rgb = rgb * ky[3]
    hz = HAZE if q["hz"] is None else torch.tensor(q["hz"], device=D)
    T = torch.exp(-(Zs - d0).clamp(min=0) / L)[..., None]
    far = ((Zs - 500) / 900).clamp(0, 1)[..., None]
    HC = hz * (1 - far) + HAZE * far
    HC = torch.where(sea[..., None], HC, HAZE)
    t = (yy / H)[..., None]
    sky = SKYT * (1 - t * 1.6).clamp(0, 1) + SKYB * (t * 1.6).clamp(0, 1)
    below = ((-el) / 0.0316).clamp(0, 1)[..., None] ** 1.9 if LOOK else ((-el - 0.0015) / 0.003).clamp(0, 1)[..., None]
    back = sky * (1 - below) + HAZE * 0.93 * below
    tn = tone(f)
    back = back * tn["sky"] if "sky" in tn else back
    out = rgb * T + HC * (1 - T) * a
    if "near" in tn:
        wn = (1 - sm_((Zs - 32) / 16))[..., None]
        wf = sm_((Zs - float(np.interp(f, [466, 482, 546, 560], [110, 62, 62, 110]))) / float(np.interp(f, [466, 482, 546, 560], [60, 22, 22, 60])))[
            ..., None
        ]
        Mt = tn["near"] * wn + (1 - wn) * (tn["mid"] * (1 - wf) + tn["far"] * wf)
        fo_ = sm_((w - 0.35) / 0.5)
        fo_ = torch.maximum(
            fo_, sm_(((rgb @ t3([0.2126, 0.7152, 0.0722]))[..., None] - 0.16) / 0.16) * float(np.interp(f, [496, 502, 552, 560], [0, 1, 1, 0]))
        )
        tf_ = tn["foam"] if "foam" in tn else torch.ones(3, device=D)
        Mt = Mt * (1 - fo_) + tf_ * fo_
        fp_ = torch.minimum(w * t3([0.50, 0.53, 0.555]) * T, out * 0.97) * (1 - fo_)
        out = torch.where(
            sea[..., None],
            (out - fp_) * Mt + fp_ * tf_,  # thin foam keeps its own light, the factor belongs to the water between it
            out * (1 + shp * (tn["ship"] - 1)),
        )
    fz = (
        0.96
        * ((Zs - 170.0) / (float(os.environ.get("FZR", "235")) if LOOK else 420.0)).clamp(0, 1)
        * float(np.interp(f, [450, 990, 1030], [1.0, 1.0, 0.55]))
    )[..., None]
    out = torch.where(
        sea[..., None], out * (1 - fz) + back * a * fz, out
    )  # far water goes into the light above the horizon sooner than one law for all distances says (hazecal.py)
    if 735 <= f < 1140 or f > 1252:
        out = out * (
            1 + (dk0.float() * w[..., 0])[..., None] * (t3([np.interp(f, DECK[0], DECK[i]) for i in (1, 2, 3)]) - 1)
        )  # white water lying on the deck: its light measured beside the original
    if (
        LOOK and f < 600
    ):  # behind a crest the surface is only a stretched strip of the mesh and catches too much light: inside white water it takes the light of what lies above and below it
        lq = torch.log(Zs.clamp(min=1.0))
        fl2 = Zs / (max(float(eye[2]), 4.0) * 506.6 * kk)
        jy, jx = torch.zeros_like(lq), torch.zeros_like(lq)
        jy[1:] = lq[:-1] - lq[1:]
        jx[:, 1:] = (lq[:, :-1] - lq[:, 1:]).abs()
        oks = sea.clone()
        oks[1:] &= sea[:-1]
        oks[:, 1:] &= sea[:, :-1]
        bm = (oks & (Zs > 26) & (Zs < 170) & ((jy > 2.3 * fl2) | (jx > 1.4 * fl2))).float()[None, None]
        n3 = max(1, int(round(0.8 * kk)))
        bm = TF.max_pool2d(-TF.max_pool2d(-TF.max_pool2d(bm, 2 * n3 + 1, 1, n3), 2 * n3 + 1, 1, n3), 3, 1, 1)[0, 0] * sea
        wb_ = SMB(w[..., 0], sea, 2.6 * kk)
        g1 = (sea.float() * (1 - bm))[..., None]
        fl_ = 0.0
        c1 = 0.0
        for sg_ in (2.2, 7.0):
            q_ = wsplat.blurk(torch.cat([out * g1, g1], -1).permute(2, 0, 1)[None], sg_ * kk)[0].permute(1, 2, 0)
            k1 = (q_[..., 3:] / 0.22).clamp(0, 1) * (1 - c1)
            fl_ = fl_ + k1 * q_[..., :3] / q_[..., 3:].clamp(min=1e-3)
            c1 = c1 + k1
        bw_ = wsplat.blurk((bm * sm_((wb_ - 0.30) / 0.25))[None, None], 0.35 * kk)[0, 0][..., None] * c1.clamp(0, 1)
        out = out * (1 - bw_) + (fl_ / c1.clamp(min=1e-3)) * bw_
    if (
        LOOK and f > 1040
    ):  # the closed white water of the second half is smooth, the stretched ripples of the simulation left dark hairs in it beside the ship
        wb5 = SMB(w[..., 0], sea, 4.0 * kk)
        wh = sm_((wb5 - 0.66) / 0.20) * sea
        q_ = wsplat.blurk(torch.cat([out * wh[..., None], wh[..., None]], -1).permute(2, 0, 1)[None], 4.5 * kk)[0].permute(1, 2, 0)
        lo5 = q_[..., :3] / q_[..., 3:].clamp(min=1e-3)
        k5 = (wh * sm_(q_[..., 3] / 0.35) * 0.64 * float(np.interp(f, [1040, 1050], [0, 1])))[..., None]
        out = out + (lo5 - out) * k5
    if (
        LOOK and f < 446
    ):  # a fold of the surface inside closed white water throws a hair of shade: white water has no dark hairs, it takes the light around it
        y3 = t3([0.2126, 0.7152, 0.0722])
        l1 = out @ y3
        wh = sm_((w[..., 0] - 0.62) / 0.22) * sea * (Zs > 14.0)
        m5 = SMB(l1, wh, 5.0 * kk)
        ok5 = wh * (1 - sm_((m5 * 0.90 - l1) / (m5 * 0.10).clamp(min=1e-4)))
        q_ = wsplat.blurk(torch.cat([out * ok5[..., None], ok5[..., None]], -1).permute(2, 0, 1)[None], 3.2 * kk)[0].permute(1, 2, 0)
        m5 = SMB(l1, ok5, 5.0 * kk)
        hr = wh * sm_((m5 * 0.87 - l1) / (m5 * 0.11).clamp(min=1e-4)) * (q_[..., 3] / 0.15).clamp(0, 1)
        hr = wsplat.blurk(TF.max_pool2d(hr[None, None], 3, 1, 1), 0.3 * kk)[0, 0] * sm_((w[..., 0] - 0.40) / 0.2) * sea
        out = out + (q_[..., :3] / q_[..., 3:].clamp(min=1e-3) - out) * hr[..., None]
    if (
        f > 1000 and LOOK
    ):  # the white water at the ship's side in the second half is closed: gaps of dark water inside it are thin places, light and a little green
        ft = float(np.interp(f, [1002, 1040], [0, 1]))
        nr_ = (sea & (Zs > 2.0) & (Zs < 30.0)).float()[None, None]
        wq = wsplat.blurk((w[..., 0] * nr_[0, 0])[None, None], 1.2 * kk)
        lo2 = TF.avg_pool2d(wq, 3, 3)
        r_ = max(2, int(round(15 * kk / 3)))
        mx_ = lambda t: -TF.max_pool2d(-TF.max_pool2d(t, 2 * r_ + 1, 1, r_), 2 * r_ + 1, 1, r_)
        cl = TF.interpolate(wsplat.blurk(mx_(lo2), 0.8 * kk), (H, W), mode="bilinear", align_corners=False)[0, 0] * nr_[0, 0]
        ww = sm_((w[..., 0] - 0.75) / 0.2) * nr_[0, 0]
        q_ = wsplat.blurk(torch.cat([out * ww[..., None], ww[..., None]], -1).permute(2, 0, 1)[None], 14.0 * kk)[0].permute(1, 2, 0)
        fc_ = q_[..., :3] / q_[..., 3:].clamp(min=0.02)
        fl_ = (sm_((cl - 0.55) / 0.35) * (1 - sm_((w[..., 0] - 0.5) / 0.4)) * sm_(q_[..., 3] / 0.25) * 0.84 * ft)[..., None]
        out = out + (fc_ * t3([0.865, 0.935, 0.912]) - out) * fl_
    if LOOK:  # thin lines on the wave tops, small ripples as weak as the phone shows them (sealook.py)
        import sealook as SL

        rw = (
            vx[..., None] * torch.tensor(A[0], device=D).float()
            + vy[..., None] * torch.tensor(A[1], device=D).float()
            + torch.tensor(A[2], device=D).float()
        )
        Pw = rw * Z[..., None] + torch.tensor(eye, device=D).float()
        fcol = t3([0.62, 0.70, 0.79]) * (tn["foam"] if "foam" in tn else 1.0)
        fcol = fcol * T + HC * (1 - T)
        fcol = fcol * (1 - fz) + back * fz
        less = None
        if "w" in LOOK:
            import flines as FL

            o0_ = out
            out, less = FL.paint(
                out, sea, w[..., 0], Zs, Pw if zl is None else rw * zl[..., None] + torch.tensor(eye, device=D).float(), eye, f, kk, fcol
            )  # white threads on the second wave
        ln_ = out - o0_ if "w" in LOOK else None
        if "d" in LOOK:
            out = SL.detail(o0_, sea, w[..., 0], Zs, kk, f, less) + (out - o0_) if less is not None else SL.detail(out, sea, w[..., 0], Zs, kk, f)
        if "c" in LOOK:
            out = SL.crests(
                out, sea, w[..., 0], Zs, Pw, eye, f, kk, fcol, FL.paint.known if less is not None else None
            )  # where the threads were measured my own guesses at crest lines step back
    if "s" in LOOK:  # cover of the gun, edge of the gun deck, rails, thin water on the foredeck (shipfine.py)
        import shipfine as SF

        rw_ = vx[..., None] * t3(list(map(float, A[0]))) + vy[..., None] * t3(list(map(float, A[1]))) + t3(list(map(float, A[2])))
        out = SF.apply(out, shp, SF.ship(rw_, Z, eye, S, M, seacam.G), Zs, f, kk, t3([0.62, 0.70, 0.79]) * (tn["foam"] if "foam" in tn else 1.0))
    out = out + back * (1 - a)
    if "l" in LOOK:
        out = SL.light(
            out,
            sea,
            w[..., 0],
            a[..., 0:1],
            f,
            kk,
            (yy + 0.5) / kk - (179.5 - 506.6 * (((xx + 0.5) / kk - 312.5) / 506.6 * float(A[0, 2]) + float(A[2, 2])) / float(A[1, 2])),
        )
    if 440 < f < 572 and LOOK:  # thin foam on green water: white with a little green, never pink (the broad light of the water multiplies it too)
        q_ = (sea.float() * float(np.interp(f, [440, 452, 560, 571], [0, 1, 1, 0])))[..., None]
        g_ = out[..., 1:2].clamp(min=1e-4)
        r_, b_ = out[..., :1] / g_, out[..., 2:] / g_
        ti = torch.cat([g_ * (r_ - 0.80 * (r_ - 0.86).clamp(min=0)), g_, g_ * (b_ + 0.80 * (1.03 - b_).clamp(min=0))], -1)
        ti = ti * (out @ t3([0.2126, 0.7152, 0.0722]) / (ti @ t3([0.2126, 0.7152, 0.0722])).clamp(min=1e-4))[..., None]
        out = out + (ti - out) * q_
    if SHC < 1:  # details of the ship: the phone and its compression leave them flatter than the render (sharp.py)
        q_ = wsplat.blurk(torch.cat([out * shp, shp], -1).permute(2, 0, 1)[None], 5.0 * kk)[0].permute(1, 2, 0)
        lo_ = q_[..., :3] / q_[..., 3:].clamp(min=0.02)
        cn_ = SHC - (SHC - SHG_) * sm_((9.6 - Zs) / 1.6)[..., None] * (Zs > 0.1)[..., None]
        out = out * (1 - shp) + (lo_ + cn_ * (out - lo_)) * shp
    lz = torch.log(Zs.clamp(min=1.0))[None, None]
    jp = (TF.max_pool2d(lz, 3, 1, 1) + TF.max_pool2d(-lz, 3, 1, 1))[0, 0]
    ej = ((jp > 0.10) & (Zs > (20 if 500 < f < 545 else 38)) & (a[..., 0] > 0.5) & sea).float()
    ej = TF.max_pool2d(ej[None, None], 3, 1, 1)[0, 0]
    if float(ej.max()) > 0:
        q_ = TF.pad(out.permute(2, 0, 1)[None], (2, 2, 2, 2), mode="replicate")
        ys_, xs_ = torch.nonzero(ej > 0, as_tuple=True)
        nb = torch.stack([q_[0][:, ys_ + dy, xs_ + dx] for dy in range(5) for dx in range(5)])
        out[ys_, xs_] = nb.median(0).values.T  # steps in depth far out: no loose dark or coloured points along the crests
    nearh = (
        torch.exp(-((el / (0.030 if LOOK else 0.012)) ** 4))[..., None]
        * (((Zs - (HZN[0] if LOOK else 180)) / (HZN[1] if LOOK else 200)).clamp(0, 1) + (a[..., 0] < 0.5)).clamp(0, 1)[..., None]
    )
    if LOOK:
        nearh = torch.where(a > 0.5, ((Zs - HZN[0]) / HZN[1]).clamp(0, 1)[..., None], nearh)
        q_ = wsplat.blurk(torch.cat([out * nearh, nearh], -1).permute(2, 0, 1)[None], HZN[2] * kk)[0].permute(1, 2, 0)
        b = q_[..., :3] / q_[..., 3:].clamp(
            min=0.02
        )  # the last water before the horizon melts into one soft step (no layers of hills), the nearer water does not run into it
    else:
        b = wsplat.blurk(out.permute(2, 0, 1)[None], 1.5 * kk)[0].permute(1, 2, 0)
    out = out * (1 - nearh) + b * nearh
    if (
        497 < f < 549
    ):  # the crest: lobes of closed white water, thin green water above them, softer than the render; the sea far behind it lies in the spray
        cz = sea & (Zs > 22) & (Zs < 88)
        y6, x6 = yy / kk, xx / kk
        top = torch.where(cz.any(0), cz.float().argmax(0).float(), torch.full((W,), H * 0.2, device=D)) / kk
        r_ = int(16 * kk)
        top = TF.avg_pool1d(TF.pad(top[None, None], (r_, r_), mode="replicate"), 2 * r_ + 1, 1)[0, 0][None]
        d_ = y6 - top
        fo2 = wsplat.blurk((cz.float() * sm_((w[..., 0] - 0.25) / 0.4))[None, None], 1.6 * kk)[0, 0]
        on_ = float(np.interp(f, [498, 508, 538, 546], [0, 1, 1, 0]))
        lp_ = lambda s_, a_=out: wsplat.blurk(a_.permute(2, 0, 1)[None], s_ * kk)[0].permute(1, 2, 0)
        out = out + (lp_(2.6) - out) * (0.75 * on_ * fo2)[..., None]
        import vol

        nz = vol.noises()
        v1 = nz["a"](((x6 - 1.2 * (f - 510)) / 210.0).flatten(), ((y6 - top - 2.2 * (f - 510)) / 700.0).flatten()).view(H, W)
        v2 = nz["a"](((x6 - 1.2 * (f - 510)) / 330.0 + 0.4).flatten(), (d_ / 300.0 + 0.2).flatten()).view(H, W)
        lob = sm_((d_ - 24.0 + 6 * v2) / 26.0) * (1 - 0.8 * sm_((x6 - 395.0) / 30.0))
        mint = torch.exp(-(((d_ - 17.0 - 5 * v2) / 12.0) ** 2)) * (0.62 + 0.45 * v1).clamp(0, 1.2) * sm_((x6 - 150.0) / 40.0)
        C_ = 1 + lob[..., None] * t3([0.17, 0.09, 0.035]) + mint[..., None] * t3([-0.24, -0.02, -0.02]) + (0.045 * v1 + 0.03 * v2)[..., None]
        out = out * (1 + (C_ - 1) * (on_ * fo2)[..., None])
        fr_ = float(np.interp(f, [508, 516, 545, 549], [0, 1, 1, 0]))
        w_ = (sm_((Zs - 80.0) / 25.0) * sea * fr_)[..., None]
        if fr_ > 0:
            big = lp_(9.0)
            out = out + (big * t3([0.93, 0.96, 0.97]) - out) * 0.85 * w_
    if 478 < f < 572:
        cv_ = (sm_((9.6 - Zs) / 1.6) * (Zs > 0.1))[..., None] * shp * float(np.interp(f, [478, 496, 518, 540, 560], [0.45, 1.0, 0.8, 0.5, 0.3]))
        out = out * (1 + cv_ * t3([-0.13, -0.055, -0.05]))  # the wet cover of the gun is greyer than the render
    if 548 < f < 572:
        r9 = vx[..., None] * t3(A[0]) + vy[..., None] * t3(A[1]) + t3(A[2])
        ps_ = (r9 * Z[..., None] + t3(eye - S)) @ t3(M) + t3(seacam.G)
        ke_ = shp[..., 0] * ((ps_[..., 0] < 10.55) & (ps_[..., 2] > 1.95) & (ps_[..., 1] < 4.42)).float()
        _g["gunm"] = ke_ * ((ps_[..., 1] < 0.0) & (ps_[..., 2] > 2.5)).float()
        _g["rail"] = (
            ke_
            * (
                (ps_[..., 0] > 6.4) & (ps_[..., 2] > 2.45) & (ps_[..., 2] < 3.45) & (xx / kk < 556.0) & (yy / kk < 267.0 + 0.07 * (xx / kk - 371.0))
            ).float()
        )
        _g["shpm"] = (f, ke_)  # the window needs it while the water closes over it (glass.closing)
    fg = float(np.interp(f, FOG[0], FOG[1]))
    if fg > 0:  # spray thrown over the ship by the next waves: a thin grey fog, thicker to port at first, with moving clouds in it
        if "fogn" not in _g:
            g_ = torch.Generator(device=D).manual_seed(8)
            q_ = torch.fft.fftfreq(512, 1 / 512, device=D)
            r_ = torch.sqrt(q_[:, None] ** 2 + q_[None] ** 2)
            n_ = torch.fft.ifft2(
                torch.fft.fft2(torch.randn(512, 512, generator=g_, device=D)) * torch.where(r_ >= 2, r_.clamp(min=1) ** -1.9, 0 * r_)
            ).real
            _g["fogn"] = TF.pad((n_ / n_.std())[None, None], (1, 1, 1, 1), mode="circular")
        tx = lambda u, v: TF.grid_sample(
            _g["fogn"],
            torch.stack([((u - torch.floor(u)) * 512 + 1.5) / 514 * 2 - 1, ((v - torch.floor(v)) * 512 + 1.5) / 514 * 2 - 1], -1)[None],
            align_corners=False,
        )[0, 0]
        t = f / 29.921
        n = 0.65 * tx(vx * 0.42 + 0.22 * t, vy * 0.42 + 0.10 * t) + 0.45 * tx(vx * 0.95 + 0.40 * t + 0.3, vy * 0.95 + 0.16 * t)
        sd = float(
            np.interp(
                f,
                [800, 836, 848, 860, 872, 892, 902, 912, 928, 940, 948, 956],
                [1.0, -0.85, -0.6, 0.1, 0.35, 0.35, 0.25, -0.1, 0.1, 0.15, 0.60, 0.95],
            )
        )
        vk = float(np.interp(f, [940, 952, 972, 980], [0.5, 1.6, 1.6, 0.5]))
        fb = float(np.interp(f, [925, 938, 950, 960], [1.0, 1.10, 1.06, 1.0]))
        dist = torch.where(a[..., 0] > 0.02, Zs, 70 + 0 * Zs).clamp(max=float(np.interp(f, [1150, 1195], [70.0, 26.0])))
        gd = (
            torch.sigmoid((vx - 0.13 - 0.35 * (vy - 0.25)) / 0.05)
            * torch.sigmoid((vy - 0.19) / 0.035)
            * float(np.interp(f, [878, 896, 966, 980], [0, 0.74, 0.80, 0]))
        )
        if f > 1188:
            lt = float(np.interp(f, [1188, 1200], [0, 1]))
            n = n * (1 - lt) + lt * (
                0.62 * tx(vx * 0.85 - 0.55 * t, vy * 1.2 + 0.06 * t) + 0.45 * tx(vx * 2.0 - 1.25 * t + 0.3, vy * 2.6 + 0.1 * t)
            ) * torch.where(sea, 0.38, 1.0)
            gd = gd * (1 - lt) + lt * (
                1 - (0.10 + 0.90 * sm_(((xx + 0.5) / kk - 235.0) / 150.0))
            )  # the last splashes: fog only over the bow and to starboard of it, driven to the right; the sea to port stays clear
        fk = float(np.interp(f, [888, 900, 922, 931, 936], [0, 0.62, 0.55, 0.25, 0]))
        gd = (
            gd + (1 - gd) * fk * wsplat.blurk((((shp[..., 0] > 0.5) | dk0) & (q_sh[..., 0] > 9.0) & (Zs > 0.1)).float()[None, None], 4.0 * kk)[0, 0]
            if fk > 0
            else gd
        )
        tau = (
            (1 - gd)
            * fg
            * dist
            * (1 - sd * 1.15 * vx * (1.0 if f < 1188 else 1 - float(np.interp(f, [1188, 1200], [0, 1]))))
            * torch.exp(0.55 * n - 0.15)
            * (1 + vk * vy)
        ).clamp(min=0)[..., None]
        out = out * torch.exp(-tau) + HAZE * fb * (1.02 + 0.05 * n[..., None]) * (1 - torch.exp(-tau))
    if (f > 960 or f < 560) and "p" in LOOK:  # sheets of foam with clear edges on the second great wave and after it (patches.py)
        import patches, splash

        o1_ = out
        out = patches.paint(
            out,
            sea,
            w[..., 0],
            Zs,
            Pw,
            eye,
            f,
            kk,
            ln_ if "w" in LOOK else None,
            (yy + 0.5) / kk - (179.5 - 506.6 * (((xx + 0.5) / kk - 312.5) / 506.6 * float(A[0, 2]) + float(A[2, 2])) / float(A[1, 2])),
        )
        if f < 72:
            k_ = (
                sm_((yy / kk - float(np.interp(f, [0, 40, 52, 64], [320.0, 320.0, 328.0, 333.0]))) / 10.0)
                * sm_((300.0 - xx / kk) / 20.0)
                * float(np.interp(f, [58, 71], [1, 0]))
            )[..., None]
            out = out * (1 - k_) + o1_ * k_  # below the lip of the wave at port the clip shows clean dark water
        if 199 < f < 243:
            k_ = splash.near(f, H, W, kk)[..., None]
            out = out * (1 - k_) + o1_ * k_  # the map of foam patches ends in a hard bow where the splash stood: it fades out on that side
    if 442 < f < 535 and "t" in LOOK:
        import crest

        out = crest.paint(out, sea, shp[..., 0], w[..., 0], f, kk)  # top of the giant wave: outlines of the white water (crest.py)
    if (
        498 < f < 538 and LOOK
    ):  # to starboard, behind the gun and at the edge of the window, the clip shows plain dark water with a few threads: the powder of foam steps back there
        x6_, y6_ = xx / kk, yy / kk
        k_ = (
            torch.maximum(
                sm_((x6_ - 570.0) / 24.0) * sm_((y6_ - 132.0) / 26.0) * 0.80 * float(np.interp(f, [498, 504, 532, 538], [0, 1, 1, 0])),
                sm_((x6_ - 432.0) / 34.0) * sm_((y6_ - 118.0) / 22.0) * 0.90 * float(np.interp(f, [518, 522, 534, 538], [0, 1, 1, 0])),
            )
            * sea
        )
        l9_ = torch.minimum(ln_.clamp(min=0), 0.6 * out) if ln_ is not None else 0 * out
        out = (out - l9_).clamp(min=1e-4)
        lu_ = out.mean(-1)
        s_ = sea.float()
        bg_ = float(np.interp(f, [514, 522], [11.0, 26.0]))
        mu_ = wsplat.blurk(torch.stack([lu_ * s_, s_])[None], bg_ * kk)[0]
        mu_ = mu_[0] / mu_[1].clamp(min=0.02)
        dk_ = s_ * sm_((mu_ * float(np.interp(f, [514, 522], [1.02, 0.93])) - lu_) / (0.10 * mu_)) + 1e-4 * s_
        q_ = wsplat.blurk(torch.cat([out * dk_[..., None], dk_[..., None]], -1).permute(2, 0, 1)[None], bg_ * 0.55 * kk)[0].permute(1, 2, 0)
        lo_ = q_[..., :3] / q_[..., 3:].clamp(min=1e-5)
        k_ = (k_ * sm_((lu_ - lo_.mean(-1)) / (0.35 * lo_.mean(-1)).clamp(min=1e-3)))[..., None]
        out = (out * (1 - k_) + lo_ * k_ + l9_).clamp(min=0)
        k_ = (
            0.7
            * sm_((x6_ - 583.0) / 18.0)
            * sm_((y6_ - 138.0) / 16.0)
            * sm_((out.mean(-1) - lo_.mean(-1)) / (0.25 * lo_.mean(-1)).clamp(min=1e-3))
            * sea
            * float(np.interp(f, [498, 504, 532, 538], [0, 1, 1, 0]))
        )[..., None]
        out = out * (1 - k_) + lo_ * k_  # the measured threads stay
    if (
        828 < f < 1034 and LOOK
    ):  # spray hangs over the foredeck itself after the hit: thicker to starboard at first, over everything when the next wave comes; the walkway beside the gun deck lies in it too
        x_, y_, z_ = q_sh[..., 0], q_sh[..., 1], q_sh[..., 2]
        bod = ((shp[..., 0] > 0.5) | dk0) & (Zs > 0.1)
        iv = lambda *v: float(np.interp(f, v[0::2], v[1::2]))
        ap = iv(
            830,
            0,
            838,
            0.06,
            862,
            0.08,
            880,
            0.10,
            896,
            0.08,
            922,
            0.12,
            934,
            0.45,
            944,
            0.78,
            962,
            0.84,
            970,
            0.82,
            978,
            0.72,
            986,
            0.55,
            994,
            0.40,
            1002,
            0.26,
            1012,
            0.12,
            1022,
            0,
        )
        as_ = iv(
            830,
            0,
            838,
            0.30,
            862,
            0.32,
            880,
            0.28,
            896,
            0.18,
            922,
            0.20,
            934,
            0.55,
            944,
            0.84,
            962,
            0.90,
            970,
            0.92,
            980,
            0.90,
            988,
            0.86,
            996,
            0.78,
            1004,
            0.62,
            1012,
            0.42,
            1022,
            0.18,
            1032,
            0,
        )
        aw = iv(830, 0, 838, 0.50, 880, 0.46, 888, 0.22, 896, 0.06, 914, 0.06, 924, 0.26, 944, 0.64, 966, 0.60, 978, 0.42, 992, 0.18, 1006, 0)
        if os.environ.get("DBG") == "1":
            _g["dbg"] = (q_sh, bod)
        fd = bod & (x_ > 10.4) & (x_ < 27.0)
        wk = bod & (x_ <= 10.4) & (y_ > 4.1) & (z_ < 1.9)
        sb = iv(938, 0, 952, 1)
        u_ = sm_((1.6 - y_) / 3.6) * (1 - sb) + sm_((2.1 - y_) / 2.0) * sb
        A_m = (
            torch.where(fd, ap + (as_ - ap) * u_, 0 * x_)
            + torch.where(wk, aw + 0 * x_, 0 * x_)
            + torch.where(
                fd & (z_ > 0.3) & ((x_ > 15.0) | (y_.abs() > 3.0)), iv(878, 0, 892, 0.20, 926, 0.20, 938, 0) * sm_((2.2 - y_) / 3.0), 0 * x_
            )
        )
        import sealook as SL

        tt = f / 29.921
        nn = 0.6 * SL.tx(vx * 0.62 - 0.30 * tt, vy * 0.9 + 0.07 * tt) + 0.4 * SL.tx(vx * 1.7 - 0.55 * tt + 0.3, vy * 2.1 + 0.12 * tt)
        A_m = wsplat.blurk((A_m * (1 + iv(830, 0.42, 884, 0.60, 900, 1.25, 930, 1.25, 942, 0.5) * nn).clamp(0.05, 2.1))[None, None], 3.6 * kk)[0, 0]
        A_m = torch.where(bod & ~fd & ~wk, 0 * A_m, A_m).clamp(0, 0.9)[..., None]
        wn_ = (bod & (x_ > 10.6) & (x_ < 14.6) & (z_ > 0.16) & (z_ < 1.9) & (y_.abs() < 2.4)).float()[..., None] * iv(
            812, 0, 822, 0.42, 856, 0.42, 868, 0.24, 890, 0
        )
        out = out + (HAZE * t3([0.66, 0.62, 0.58]) - out) * wn_
        mc = HAZE * t3([0.93, 0.95, 0.945]) * iv(830, 0.90, 900, 0.95, 940, 1.0, 1010, 1.0)
        g_o = (1 - TF.max_pool2d(bod.float()[None, None], 2 * int(kk) + 1, 1, int(kk))[0, 0])[..., None]
        q_ = wsplat.blurk(torch.cat([out * g_o, g_o], -1).permute(2, 0, 1)[None], 15.0 * kk)[0].permute(1, 2, 0)
        sr = iv(830, 0.15, 925, 0.25, 942, 0.90, 1010, 0.95) * (q_[..., 3:] / 0.04).clamp(0, 1)
        mc = mc * (1 - sr) + q_[..., :3] / q_[..., 3:].clamp(min=0.005) * sr
        if (
            sb > 0
        ):  # while the second wave stands over the bow a sheet of grey green water hangs over the starboard half: it has the colour of the wave to starboard, not of the white water to port
            xb_ = (
                float(
                    np.asarray(A, float)[0]
                    @ (
                        np.asarray(S, float)
                        + np.asarray(M, float) @ (np.array([24.0, 0.0, 0.9]) - np.asarray(seacam.G, float))
                        - np.asarray(eye, float)
                    )
                    / (
                        np.asarray(A, float)[2]
                        @ (
                            np.asarray(S, float)
                            + np.asarray(M, float) @ (np.array([24.0, 0.0, 0.9]) - np.asarray(seacam.G, float))
                            - np.asarray(eye, float)
                        )
                    )
                )
                * 506.6
                + 312.5
            )
            g2 = g_o * sm_(((xx + 0.5) / kk - xb_ - 6.0) / 40.0)[..., None] * (1 - sm_((w - 0.35) / 0.3))
            q2 = wsplat.blurk(torch.cat([out * g2, g2], -1).permute(2, 0, 1)[None], 26.0 * kk)[0].permute(1, 2, 0)
            cs = q2[..., :3] / q2[..., 3:].clamp(min=0.004)
            k3 = (u_[..., None] * sb * (q2[..., 3:] / 0.03).clamp(0, 1)).clamp(0, 1)
            mc = mc * (1 - k3) + cs * 0.97 * k3
        out = out * (1 - A_m) + mc * A_m  # the spray has the light of what lies around the bow: no pale outline of the ship in it
        ab = iv(829, 0, 836, 0.80, 926, 0.85, 940, 0.60, 956, 0.90, 984, 0.90, 996, 0.70, 1006, 0.40, 1016, 0)
        if (
            ab > 0
        ):  # to starboard the wall of the bow cannot be told from the water behind it: foam runs up on it in ragged tongues, above them it has the colour of what lies behind
            hb = SL.ip(
                x_,
                [12.5, 15.5, 16.5, 17.5, 18.5, 19.5, 20.5, 21.5, 22.5, 23.5, 24.6],
                [4.9, 4.10, 3.75, 3.45, 3.13, 2.82, 2.49, 2.14, 1.70, 0.90, 0.05],
            )
            wl = sm_((y_.abs() - hb + 0.52) / 0.16) * sm_((z_ - 0.28) / 0.10) * fd
            dk = (fd.float() * (1 - wl))[..., None]
            k2 = wsplat.blurk(torch.cat([out * dk, dk], -1).permute(2, 0, 1)[None], 6.0 * kk)[0].permute(1, 2, 0)
            fw = k2[..., :3] / k2[..., 3:].clamp(min=0.02)
            bc = q_[..., :3] / q_[..., 3:].clamp(min=0.02)
            r1 = (
                SL.tx(x_ / 9.5 + 0.10 * tt, 0 * x_ + 0.3 + 0.20 * tt) * 0.8
                + SL.tx(x_ / 3.4 - 0.16 * tt, z_ / 6.0 + 0.5 * tt) * 0.55
                + SL.tx(x_ / 1.3, z_ / 2.2 + 0.9 * tt) * 0.25
            )
            r1 = torch.nan_to_num(r1, 0.0, 0.0, 0.0).clamp(-2.0, 2.0)
            si = sm_((-0.1 - y_ + 0.7 * r1) / 2.2) * sm_((x_ - 12.6) / 1.2) * wl
            hh = (z_ - 0.40) / (0.56 + 0.034 * (x_ - 12.0)).clamp(min=0.4)
            cl = sm_((0.30 + 0.40 * r1 - hh) / 0.30)
            up_ = (0.74 + 0.28 * nn).clamp(0.25, 1.0)
            m1 = wsplat.blurk((si * cl * ab)[None, None], 0.9 * kk)[0, 0][..., None] * (k2[..., 3:] / 0.12).clamp(0, 1)
            m2 = wsplat.blurk((si * (1 - cl) * ab * up_)[None, None], 1.3 * kk)[0, 0][..., None] * (q_[..., 3:] / 0.10).clamp(0, 1)
            out = out * (1 - m2) + bc * m2
            out = out * (1 - m1) + fw * m1
            wb_ = (
                dk[..., 0]
                * ((out.mean(-1) / fw.mean(-1).clamp(min=1e-3) - 0.80) / 0.10).clamp(0, 1)
                * iv(829, 0, 836, 0.62, 930, 0.55, 944, 0.2, 955, 0)
            )
            wb_ = wsplat.blurk(wb_[None, None], 0.8 * kk)[0, 0][..., None]
            out = (
                out + (fw * iv(836, 1.03, 860, 1.05, 890, 1.03, 940, 1.0) - out) * wb_
            )  # the white water on the foredeck lies flat, the phone shows no lumps in it
            ap_ = iv(829, 0, 834, 1.0, 872, 1.0, 890, 0.75, 926, 0.55, 940, 0.2, 950, 0) * sm_((y_ - 0.2) / 0.9) * sm_((x_ - 13.5) / 1.5) * wl
            tz = 0.5 + 0.5 * torch.cos(6.2832 * (x_ + 0.10 * r1) / 1.02)
            tw_ = tz**1.5
            cp = sm_((0.16 + 0.62 * tw_ + 0.26 * r1 - hh) / 0.22) * ap_
            rb_ = ((1 - tz) ** 1.3) * sm_((hh - 0.02) / 0.25) * ap_
            out = out * (1 - 0.30 * wsplat.blurk(rb_[None, None], 0.7 * kk)[0, 0])[..., None]
            cp = wsplat.blurk((cp * 0.82)[None, None], 0.7 * kk)[0, 0][..., None] * (k2[..., 3:] / 0.12).clamp(0, 1)
            out = out * (1 - cp) + fw * 0.97 * cp  # port wall: dark frames with foam in between
            mk = (
                0 * vx
            )  # bollards and the two levers of the winch stand out of the white water: places read from the clip (838 - 888, plane of the deck)
            for bx, by, bz, hw, hv_, op_ in (
                (19.62, 0.42, 0.62, 0.17, 0.20, 1.0),
                (19.32, 0.20, 0.50, 0.17, 0.22, 1.0),
                (17.95, 1.77, 0.55, 0.14, 0.16, 0.85),
                (17.65, 1.39, 0.55, 0.14, 0.16, 0.95),
                (16.6, 1.25, 0.55, 0.20, 0.17, 0.6),
                (14.25, 1.05, 1.15, 0.10, 0.20, 0.75),
                (14.3, 0.38, 1.15, 0.10, 0.20, 0.75),
            ):
                c_ = np.asarray(A, float) @ (
                    np.asarray(S, float) + np.asarray(M, float) @ (np.array([bx, by, bz]) - np.asarray(seacam.G, float)) - np.asarray(eye, float)
                )
                du, dv_ = (vx - c_[0] / c_[2]) * c_[2] / hw, (vy - c_[1] / c_[2]) * c_[2] / hv_
                mk = torch.maximum(mk, op_ * torch.exp(-(du.abs() ** 3.2 + dv_.abs() ** 3.2) * (1 + 0.35 * r1)))
            mk = wsplat.blurk((mk * iv(829, 0, 836, 0.85, 872, 0.85, 892, 0.65, 912, 0.45, 930, 0.25, 940, 0))[None, None], 0.55 * kk)[0, 0][
                ..., None
            ]
            out = out * (1 - mk) + fw * t3([0.40, 0.40, 0.39]) * mk
            wm = iv(862, 0, 880, 0.40, 890, 0.62, 900, 0.85, 926, 0.85, 940, 0.60, 956, 0.90, 976, 0.90, 986, 0.5, 996, 0.2, 1006, 0)
            if wm > 0:
                wd_ = wsplat.blurk(wl[None, None], 2.2 * kk)[0, 0]
                we_ = wsplat.blurk(wl[None, None], 4.5 * kk)[0, 0]
                lw_ = wsplat.blurk(out.permute(2, 0, 1)[None], 2.2 * kk)[0].permute(1, 2, 0)
                out = out + (lw_ - out) * (we_ * 2.2).clamp(0, 1)[..., None] * min(1.0, wm * 1.7)
                n3 = (
                    SL.tx(x_ / 7.5 + 0.5 - 0.10 * tt, y_ / 7.5 + 0.12 * tt) * 0.75
                    + SL.tx(x_ / 2.6 + 0.2 - 0.3 * tt, z_ / 3.0 + y_ / 4.0 + 0.35 * tt) * 0.5
                )
                n3 = torch.nan_to_num(n3, 0.0, 0.0, 0.0)
                nb = wsplat.blurk(torch.stack([n3 * (wl > 0.05), (wl > 0.05).float()])[None], 3.4 * kk)[0]
                n3 = nb[0] / nb[1].clamp(min=0.02)
                am = (wd_ * 1.15 * wm * (0.66 + 1.25 * n3 + 0.5 * sm_((21.5 - x_) / 3.0)).clamp(0, 1.5)).clamp(0, 0.96)
                am = wsplat.blurk(am[None, None], 1.6 * kk)[0, 0][..., None]
                am = am * (q_[..., 3:] / 0.06).clamp(0, 1)
                out = out * (1 - am) + bc * am  # the spray of the next wave blows over the wall: its edge is lost in places
    if (
        827 < f < 1078 or f > 1258
    ) and LOOK:  # the walkway at port and the deck before it: through the wet window the clip shows an even wet grey there, no grains of foam
        wk_ = (
            ((shp[..., 0] > 0.5) | dk0)
            & (Zs > 0.1)
            & (q_sh[..., 2] < 1.9)
            & (q_sh[..., 2] > -0.3)
            & (q_sh[..., 1] > 1.2)
            & (q_sh[..., 1] < 5.6)
            & (q_sh[..., 0] > 2.0)
            & (q_sh[..., 0] < 15.8)
        ).float()
        ww_ = (
            wk_
            * sm_((15.2 - q_sh[..., 0]) / 1.8)
            * sm_((q_sh[..., 1] - 1.2) / 1.0)
            * float(np.interp(f, [828, 836, 1056, 1077, 1258, 1267], [0, 0.92, 0.92, 0, 0, 0.9]))
        )
        n_ = lambda s_: (lambda q: q[..., :3] / q[..., 3:].clamp(min=0.02))(
            wsplat.blurk(torch.cat([out * wk_[..., None], wk_[..., None]], -1).permute(2, 0, 1)[None], s_ * kk)[0].permute(1, 2, 0)
        )
        sf_ = n_(float(np.interp(f, [900, 1000, 1070, 1258], [7.5, 8.0, 6.0, 1.9])))
        ww_ = wsplat.blurk(ww_[None, None], 0.6 * kk)[0, 0] * wk_
        out = out + (sf_ - out) * ww_[..., None]
    ip_ = 0.0
    if 511 < f < 564 and "i" in LOOK:
        import impact

        ip_ = impact.on(f)
    for tau, li, gn, zm in (
        white(
            sim,
            f,
            W,
            H,
            torch.where(a[..., 0] > 0.02, Z, 0 * Z),
            **({"Zs": torch.where(shp[..., 0] > 0.5, Z, 0 * Z)} if HERO and 516 < f < 572 or f < 446 else {}),
            **k,
        )
        if ip_ < 1
        else ()
    ):
        t = torch.exp(-tau * (1 - ip_))[..., None]
        h = float(np.exp(-max(zm - d0, 0) / L))
        s = ((li - 0.40) / 0.60).clamp(0, 1)[..., None] if gn is not None else None
        sh = SHN * (1 - gn[..., None]) + SHG * gn[..., None] if gn is not None else None
        c = (sh + (WHITE - sh) * s if gn is not None else li.permute(1, 2, 0)) * ky[:3] * h + HAZE * (1 - h)
        out = out * t + c * (1 - t)
    if 806 < f < 842 and LOOK and os.environ.get("NOAFTER") != "1":
        import after

        out = after.flat(out, dk0 & (q_sh[..., 0] > 10.6), f, kk)  # smooth white water on the foredeck
    if 738 <= f <= 826 and LOOK and os.environ.get("NOAFTER") != "1":
        import after

        hd_ = shp[..., 0] * ((q_sh[..., 0] < 10.6) | (q_sh[..., 2] > 2.6)).float()
        _g["hard"] = (f, hd_)
        out = after.tone(after.steep(out, sea, w[..., 0], Pw, f, kk), sea, f, kk)
        out = after.paint(
            after.veil(out, shp[..., 0] * (1 - hd_) * ((q_sh[..., 2] > 0.25) & (Zs > 0.1)).float(), f, kk), hd_, f, kk
        )  # white water over the foredeck and the sea around it when the window runs clear (after.py)
    elif 826 < f < 834 and LOOK:
        import after

        out = after.tone(after.steep(out, sea, w[..., 0], Pw, f, kk), sea, f, kk)
        out = after.veil(out, shp[..., 0] * ((q_sh[..., 0] > 10.6) & (q_sh[..., 2] < 2.6) & (q_sh[..., 2] > 0.25) & (Zs > 0.1)).float(), f, kk)
    if ip_ > 0:
        out = impact.paint(out, shp[..., 0], f, kk)  # the water breaking over the bow (impact.py)
    if (f < 446 or f > 1234) and LOOK:
        import splash

        out = splash.paint(out, shp[..., 0], f, kk)  # the smaller splashes beside the bow (splash.py)
    if (
        1199 < f < 1292 and LOOK
    ):  # last seconds: spray runs along the port side of the hull, a smooth veil, thick beside the ship and gone after some 60 points of the clip (profile read beside the hull)
        import seamask as SK, sealook as SL

        m6 = SK.mask(f, 1)
        xh = np.array([np.where(r[:430])[0].min() if r[:430].any() else np.nan for r in m6], float)
        g6 = np.isfinite(xh)
        xh = np.interp(np.arange(360), np.where(g6)[0], xh[g6])
        xh = np.convolve(np.pad(xh, 8, mode="edge"), np.ones(17) / 17, "valid")
        y6, x6 = (yy + 0.5) / kk - 0.5, (xx + 0.5) / kk - 0.5
        d6 = SL.ip(y6, list(range(0, 360, 4)), [float(v) for v in xh[::4]]) - x6
        tt = f / 29.921
        n1 = SL.tx(d6 / 150.0 - 0.55 * tt, (y6 + 0.5 * d6) / 60.0 + 0.06 * tt)
        n2 = SL.tx(d6 / 60.0 - 1.1 * tt + 0.4, (y6 + 0.5 * d6) / 21.0 + 0.1 * tt)
        iv = lambda *v: float(np.interp(f, v[0::2], v[1::2]))
        av = iv(1200, 0, 1208, 0.60, 1220, 0.64, 1232, 0.80, 1244, 0.88, 1262, 0.92, 1274, 0.85, 1284, 0.4, 1291, 0) * (
            1 - __import__("splash").win(f)
        )
        wv = iv(1204, 36, 1220, 44, 1232, 58, 1244, 68, 1262, 74, 1290, 74)
        dq = d6 - 9.0 * n1 - 5.0 * n2
        al = (
            av
            * sm_((wv + 6.0 - dq) / wv)
            * sm_((y6 - 280.0 + 0.10 * d6 + 5.0 * n1) / 28.0)
            * sm_((d6 + 10.0) / 14.0)
            * (0.93 + 0.09 * n2 + 0.07 * n1).clamp(0.6, 1.05)
        )
        al = wsplat.blurk(al.clamp(0, 0.95)[None, None], 1.2 * kk)[0, 0][..., None]
        out = out + (t3([0.413, 0.497, 0.546]) * (0.985 + 0.045 * n1 + 0.03 * n2)[..., None] - out) * al
    if (
        890 < f < 986 and LOOK and os.environ.get("MIST", "1") == "1" and os.path.exists(R + "ref/mistlight.npz")
    ):  # broad light in the spray, 4 x 3 fields for the whole picture, measured beside the clip (mistlight.py)
        if "ml" not in _g:
            _g["ml"] = dict(np.load(R + "ref/mistlight.npz"))
        m_ = _g["ml"]
        j = m_["f"].astype(float)
        i_ = int(np.clip(np.searchsorted(j, f) - 1, 0, len(j) - 2))
        u_ = float(np.clip((f - j[i_]) / (j[i_ + 1] - j[i_]), 0, 1))
        g_ = t3(np.log(m_["G"][i_] * (1 - u_) + m_["G"][i_ + 1] * u_)).permute(2, 0, 1)[None]
        g_ = TF.interpolate(
            TF.pad(g_, (1, 1, 1, 1), mode="replicate"), size=(H + 2 * (H // 3), W + 2 * (W // 4)), mode="bicubic", align_corners=False
        )[..., H // 3 : H // 3 + H, W // 4 : W // 4 + W]
        g_ = wsplat.blurk(g_, 14.0 * kk)[0].permute(1, 2, 0)
        out = out * torch.exp(g_ * float(np.interp(f, [891, 902, 974, 985], [0, 1, 1, 0])))
    if 812 < f < 876 and LOOK and os.environ.get("NOAFTER") != "1":
        import after

        sp_ = ((shp[..., 0] > 0.5) | dk0).float()
        out = after.puff(
            out, sp_, shp[..., 0] * ((q_sh[..., 0] > 10.6) & (q_sh[..., 2] > 0.25) & (Zs > 0.1)).float(), f, kk
        )  # spray along the port side of the bow
    if 973 < f < 1044 and LOOK and os.environ.get("NOAFTER") != "1":
        import after

        out = after.second(out, sea, ((shp[..., 0] > 0.5) | dk0).float(), w[..., 0], f, kk)  # closed white water to port under the second wave
    if (
        LOOK and 744 < f < 1240 and kk > 1.9 and os.environ.get("FINE") == "1"
    ):  # clean 1080p version: lumps and creases in the closed white water, smaller than the clip can show (fine.py)
        import fine

        l_ = out @ t3([0.2126, 0.7152, 0.0722])
        lb_ = SMB(l_, sea, 2.6 * kk)
        p_ = float(torch.quantile(lb_[sea][::97], 0.97)) if int(sea.sum()) > 9700 else 1.0
        mk_ = (
            sm_((lb_ / max(p_, 0.05) - 0.66) / 0.22)
            * sm_((w[..., 0] - 0.25) / 0.35 if not 973 < f < 1044 else 0 * lb_ + 1.0)
            * sea
            * sm_((46.0 - Zs) / 24.0)
            * float(np.interp(f, [784, 800, 868, 886, 975, 992, 1222, 1238], [0, 1, 1, 0, 0, 1, 1, 0]))
        )
        out = fine.foam(out, mk_, Pw, Z, eye, f, kk)
    if LOOK:
        import broad

        sb_ = (((shp[..., 0] > 0.5) | dk0) if 600 < f < 1140 or f > 1252 else shp[..., 0] > 0.5).float()
        hu_ = float(np.interp(f, [812, 826], [1, 0])) if 738 <= f < 826 and os.environ.get("NOAFTER") != "1" else 0.0
        out = broad.paint(out, sb_ if hu_ <= 0 else sb_ * (1 - hu_) + (hd_ > 0.5).float() * hu_, f, kk)  # broad light in 12 x 7 fields (broad.py)
    if f > 1232:
        bl = float(np.interp(f, [1234, 1256], [0, 1]))
        out = out + (wsplat.blurk(out.permute(2, 0, 1)[None], 0.74 * kk)[0].permute(1, 2, 0) - out) * bl * (
            0.25 + 0.75 * wsplat.blurk(shp.permute(2, 0, 1)[None], 2.0 * kk)[0].permute(1, 2, 0)
        )  # the window is wet again: the ship is softer than before (qa/sharpship.py)
    return out


if __name__ == "__main__":
    ex, sim, o = sys.argv[1:4]
    crop = [float(x) for x in sys.argv[5:9]] if len(sys.argv) > 8 else None
    rows = []
    for f in map(int, sys.argv[4].split(",")):
        im = (srgb(scene(ex, sim, f)).clamp(0, 1).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
        s = im.shape[1] / 626
        Q = cv2.resize(cv2.imread(R + f"ref/f/{f+1:04d}.png"), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_CUBIC)
        if crop:
            c = [int(round(v * s)) for v in crop]
            im, Q = im[c[1] : c[3], c[0] : c[2]], Q[c[1] : c[3], c[0] : c[2]]
        rows.append(np.hstack([Q, im]))
    if len(rows) > 3:
        k = 0.46 * 1252 / rows[0].shape[1] * 2
        rows = [cv2.resize(r, None, fx=0.46, fy=0.46, interpolation=cv2.INTER_AREA) for r in rows]
        rows += [rows[-1] * 0] * (len(rows) % 2)
        rows = [np.hstack(rows[i : i + 2]) for i in range(0, len(rows), 2)]
    cv2.imwrite(o, np.vstack(rows), [1, 91])
