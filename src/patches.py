"""Sheets of foam on the water of the second half (second great wave and after): the clip shows pale green patches with clear edges, my foam map only a soft mist of them.
Taken from the clip: the outline of the patches (one map of "more foam / less foam" on the skin of the water, median of 7 frames, so that drops and streams of the window fall out) and two broad tones, water and foam.
Mine: the fringes, the inside of the patches, the light on the ripples.
 python patches.py measure a|b [f,f|all] [out]      keys every 8 frames, same places on the water as in flines.py: a 0-528, b 960-1296 -> ref/patches_<a|b>.npz; sets: n up to 190 m, f far water (coarser)
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ
n_ = dict(x0=90.0, y0=-110.0, nx=720, ny=820, hx=0.25, hy=0.25, qx=8, qy=8, sx=34.0, sy=15.0, z0=9, z1=230)
f_ = dict(x0=150.0, y0=-300.0, nx=520, ny=1200, hx=1.0, hy=0.5, qx=6, qy=8, sx=46.0, sy=7.0, z0=95, z1=700)
SETS = dict(b=dict(n=n_, f=f_), a=dict(n=dict(n_, x0=10.0, nx=1100, ny=880), f=dict(f_, x0=70.0, nx=560)))
FN = lambda p: os.environ.get("PATCHES", R_ + "ref/patches") + f"_{p}.npz"
KEYS = dict(b=list(range(960, 1297, 8)), a=list(range(0, 529, 8)))
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def two(
    v, ok, sx, sy, dh=None
):  # two tones around every point: water and foam (local means of the darker and the lighter part), and where between them the point lies
    G = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), sx, sigmaY=sy)
    L = v @ np.array([0.114, 0.587, 0.299], np.float32)
    bo = cv2.GaussianBlur(ok, (0, 0), 0.7)
    L = np.where(bo > 0.3, cv2.GaussianBlur(L * ok, (0, 0), 0.7) / np.maximum(bo, 0.3), G(L * ok) / np.maximum(G(ok), 1e-3)).astype(np.float32)
    if dh is not None:  # far water: lighter towards the horizon by itself; only what stands out of its own row counts
        b = np.arange(0, 90)
        q = np.clip(dh.round().astype(int), 0, 89)
        m = np.array([np.median(L[(q == i) & (ok > 0)]) if ((q == i) & (ok > 0)).sum() > 40 else np.nan for i in b])
        g = np.isfinite(m)
        if g.sum() > 4:
            m = np.interp(b, b[g], m[g])
            m = cv2.GaussianBlur(m[None].astype(np.float32), (0, 0), 2.0)[0]
            L = L - np.interp(dh, b, m).astype(np.float32) + 128
    t = G(L * ok) / np.maximum(G(ok), 1e-4)
    for _ in range(4):
        a, b = ok * (L < t), ok * (L >= t)
        ga, gb = G(a), G(b)
        m0, m1 = G(L * a) / np.maximum(ga, 1e-4), G(L * b) / np.maximum(gb, 1e-4)
        t = 0.5 * (m0 + m1)
    T0, T1 = [np.stack([G(v[..., i] * q) for i in range(3)], -1) / np.maximum(g, 1e-4)[..., None] for q, g in ((a, ga), (b, gb))]
    return np.where(ok > 0, (L - m0) / np.maximum(m1 - m0, 9.0 if dh is None else 7.0), 0.5).clip(-1.2, 2.2), T0, T1


def veil(f, m):  # last seconds: spray along the port side of the hull is neither water nor foam (0 there)
    xh = np.array([np.where(r[:430])[0].min() if r[:430].any() else 330 for r in m], float)
    y, x = np.mgrid[0:360, 0:626]
    d = xh[:, None] - x
    return 1.0 - ((d < float(np.interp(f, [1204, 1220, 1244, 1262], [40, 48, 72, 80]))) & (y > 272) & (x < 440)).astype(np.float32)


def save(out, F, O, FF, zf):
    d = dict(
        J=np.array(F), F=np.stack([FF[i] if i < len(FF) else 0 * FF[0] for i in [int(np.where(zf["J"] == j)[0][0]) for j in F]]).astype(np.float16)
    )
    [d.update({"C" + n: np.stack(q[0]), "K" + n: np.stack(q[1]), "T" + n: np.stack(q[2])}) for n, q in O.items()]
    np.savez_compressed(out, **d)


def measure(part, F, out):
    SE = {k: v for k, v in SETS[part].items() if k in os.environ.get("ONLY", "nf")}
    import torch, comp, seacam, final, yuv, seamask, spraymask, flines as FL
    from glass import Glass
    from wsplat import blurk

    TF = torch.nn.functional
    D = "cuda"
    S = FL.Skin()
    G = Glass(626)
    G.bare = True
    G.dr = {k: v[:0] for k, v in G.dr.items()}
    zf = np.load(FL.FN(part))
    FF = zf["F"]
    st_ = int(zf["J"][1] - zf["J"][0])
    FF = (
        np.concatenate([FF, 0 * FF[:1]])
        if st_ == 8
        else np.stack([FF[i] + (FF[i + 1] if i + 1 < len(FF) else 0) for i in range(len(FF))] + [0 * FF[0]])
    )
    O = {k: ([], [], []) for k in SE}
    t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
    vid = {}
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    for k_ in F:
        k = int(np.where(zf["J"] == k_)[0][0])
        fs = [
            f
            for f in range(k_ - 6, k_ + 7, 2)
            if not any(a <= f <= b for a, b in ((67, 74), (87, 94), (217, 224), (237, 244), (342, 349), (361, 367)))
            and (962 <= f <= 1299 if part == "b" else 0 <= f <= 534)
        ]
        ac = {n: ([], [], torch.zeros(7, (s["nx"] // s["qx"] + 1) * (s["ny"] // s["qy"] + 1), device=D)) for n, s in SE.items()}
        for f in fs:
            if f not in vid:
                vid[f] = rd(f)[:360, :626].astype(np.float32)
                [vid.pop(q) for q in list(vid) if q < f - 14]
            r_ = final.runs(f)[-1][0]
            C_, Z, I = comp.load(f"{HEAVY}r1920/{r_}/{f:04d}.exr")
            H, W = Z.shape
            kk = W / 626
            eye, A, Sh, M = seacam.cam(f)
            yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
            vx, vy = (xx + 0.5 - 313.0 * kk) / (506.6 * kk), (yy + 0.5 - 180.0 * kk) / (506.6 * kk)
            P = (vx[..., None] * t3(A[0]) + vy[..., None] * t3(A[1]) + t3(A[2])) * Z[..., None] + t3(eye)
            sea = ((I - 1).abs() < 0.5) & (Z > 9)
            pick = lambda t: (lambda q: np.pad(q, ((0, 360 - len(q)), (0, 0)), mode="edge") if len(q) < 360 else q)(
                cv2.resize(t.float().cpu().numpy(), (626, int(round(H / kk))), interpolation=cv2.INTER_AREA)[:360]
            )
            s6 = pick(sea)
            z6 = pick(torch.where(sea, Z, 0 * Z)) / np.maximum(s6, 0.01)
            v = vid[f]
            L = v @ np.array([0.114, 0.587, 0.299], np.float32)
            st = G.streams(f, *G.window(f))[2].cpu().numpy()
            st = cv2.dilate((st > 0.2).astype(np.uint8), np.ones((9, 9), np.uint8))
            wh = cv2.dilate(
                (cv2.GaussianBlur(L, (0, 0), 2.0) > (182 if part == "b" else 178)).astype(np.uint8),
                np.ones((13, 13) if part == "b" else (5, 5), np.uint8),
            ) * (z6 < (60 if part == "b" else 999))
            y6, x6 = np.mgrid[0:360, 0:626].astype(np.float32)
            dh = y6 - (179.5 - 506.6 * ((x6 - 312.5) / 506.6 * float(A[0][2]) + float(A[2][2])) / float(A[1][2]))
            ok0 = ((s6 > 0.97) & ~seamask.mask(f, 6) & (st == 0) & (wh == 0)).astype(np.float32)
            ok0 = cv2.erode(ok0, np.ones((3, 3), np.uint8))
            ok0[:2] = ok0[-2:] = 0
            ok0 *= (
                veil(f, seamask.mask(f, 1))
                if part == "b" and 1199 < f
                else (~spraymask.mask(f)).astype(np.float32) if part == "a" and f < 446 else 1.0
            )
            ok0 *= (FL.blobs(L, True) > 0.5) * (
                (FL.wiper(v) > 0.5) & (np.mgrid[0:360, 0:626][1] < (float(np.interp(f, *__import__('glass').POST[0])) - 8 if 478 < f < 577 else 999))
                if part == "a"
                else 1.0
            )
            a, b = [
                torch.tensor(lin(G.shoot(f, torch.full((G.H, 626, 3), q, device=D), grain=0.0).cpu().numpy()), device=D).float() for q in (0.15, 0.45)
            ]
            g_ = (b - a) / 0.30
            ve = a - g_ * 0.15
            sm = lambda t: blurk(t.permute(2, 0, 1)[None], 9.0)[0].permute(1, 2, 0)[:360].cpu().numpy()
            g_, ve = sm(g_), sm(ve)
            vb = cv2.GaussianBlur(v, (0, 0), 2.0)
            hazy = vb[..., 1] - vb[..., 2] < 8.0  # grey as the haze: neither water nor foam
            for n, s in SE.items():
                ok = ok0 * (z6 > s["z0"]) * (z6 < s["z1"]) * (~hazy if n == "f" else 1.0)
                if ok.sum() < 300:
                    continue
                d, T0, T1 = two(v, ok, s["sx"], s["sy"], dh if n == "f" else None)
                T0, T1 = [((lin(q[..., ::-1] / 255.0) - ve) / np.maximum(g_, 0.05)).clip(0.004, 2.0) for q in (T0, T1)]
                al = TF.interpolate(
                    torch.tensor(
                        np.ascontiguousarray(np.concatenate([d[..., None], ok[..., None], T0, T1], -1).astype(np.float32)), device=D
                    ).permute(2, 0, 1)[None],
                    (int(round(360 * kk)), W),
                    mode="bicubic",
                    align_corners=False,
                )[0][:, :H]
                h2 = al.shape[1]
                lx, ly = S.frame(f, eye)(P[:h2, :, 0], P[:h2, :, 1])
                m = sea[:h2] & (al[1] > 0.85)
                i, j = (lx[m] - s["x0"]) / s["hx"], (ly[m] - s["y0"]) / s["hy"]
                val = al[:, m]
                NX, NY = s["nx"], s["ny"]
                if n == "n":
                    df = (f - k_) / 8.0
                    q = TF.grid_sample(
                        t3(FF[k if df >= 0 else max(k - 8 // st_, 0)]).permute(2, 0, 1)[None],
                        torch.stack([(j + 0.5) / NY * 2 - 1, (i + 0.5) / NX * 2 - 1], -1)[None, None],
                        align_corners=False,
                    )[0, :, 0]
                    i, j = i - q[1] * df, j - q[0] * df
                o2 = (i > 1) & (i < NX - 2) & (j > 1) & (j < NY - 2)
                i, j, val = i[o2], j[o2], val[:, o2]
                N = torch.zeros(2, NX * NY, device=D)
                i0, j0 = i.long(), j.long()
                fi, fj = i - i0, j - j0
                for a_ in (0, 1):
                    for b_ in (0, 1):
                        w = (fi if a_ else 1 - fi) * (fj if b_ else 1 - fj)
                        ix = (i0 + a_) * NY + j0 + b_
                        N[0].index_add_(0, ix, val[0] * w)
                        N[1].index_add_(0, ix, w)
                TT = ac[n][2]
                ix = (i0 // s["qx"]) * (NY // s["qy"] + 1) + j0 // s["qy"]
                [TT[c].index_add_(0, ix, val[c + 2]) for c in range(6)]
                TT[6].index_add_(0, ix, torch.ones_like(i))
                N = N.view(1, 2, NX, NY)
                o, c = torch.zeros(NX, NY, device=D), torch.zeros(NX, NY, device=D)
                for sg in (0.6, 1.3, 2.4) + ((4.0,) if n == "f" else ()):
                    B = blurk(N, sg)
                    w = (B[0, 1] / 0.03).clamp(0, 1) * (1 - c)
                    o += w * B[0, 0] / B[0, 1].clamp(min=1e-4)
                    c += w
                ac[n][0].append(torch.where(c > 0.5, o, torch.full_like(o, float("nan"))))
                ac[n][1].append(c)
        tx = []
        for n, s in SE.items():
            NX, NY = s["nx"], s["ny"]
            if not ac[n][0]:
                ac[n][0].append(torch.full((NX, NY), float("nan"), device=D))
                ac[n][1].append(torch.zeros(NX, NY, device=D))
            o = torch.nan_to_num(torch.nanmedian(torch.stack(ac[n][0]), 0).values)
            c = torch.stack(ac[n][1]).amax(0)
            T_ = ac[n][2].view(1, 7, NX // s["qx"] + 1, NY // s["qy"] + 1)
            o_, c_ = torch.zeros(6, *T_.shape[2:], device=D), torch.zeros(T_.shape[2:], device=D)
            for sg in (1.2, 3.0, 8.0, 24.0):
                B = blurk(T_, sg)
                w = (B[0, 6] / 0.8).clamp(0, 1) * (1 - c_)
                o_ = o_ + w * B[0, :6] / B[0, 6].clamp(min=1e-4)
                c_ = c_ + w
            O[n][0].append(((o.clamp(-0.75, 1.75) + 0.75) * 100).round().to(torch.uint8).cpu().numpy())
            O[n][1].append((c * 255).clamp(0, 255).to(torch.uint8).cpu().numpy())
            O[n][2].append((o_ / c_.clamp(min=1e-3)).cpu().numpy().astype(np.float16))
            tx.append(f"{n}: seen {float((c > .5).float().mean()):.3f} foam {float((o[c > .5] > .5).float().mean()):.3f}")
        print(k_, len(fs), *tx, flush=True)
        if k_ == F[-1] or len(O[next(iter(SE))][0]) % 12 == 0:
            save(out, F[: len(O[next(iter(SE))][0])], O, FF, zf)


_p = {}
ON = dict(a=([0, 1, 464, 486], [1.0, 1.0, 1.0, 0.0]), b=([960, 967], [0.0, 1.0]))
PA = {
    k: float(v)
    for k, v in dict(
        ea=-1, eb=-1, fr=0.34, wd=0.62, lin=0.28, out=1.12, ins=0.18, rip=0.5, big=0.12, line=1.0, h0=1.0, h1=10.0, dn=0.7, g0=0.55, w0=0.10, w1=0.20
    ).items()
}
PA.update({k: float(v) for k, v in (q.split(":") for q in os.environ.get("PATCH", "").split(",") if q)})


def shut(C, K):  # small gaps in the map (a drop or a spot of light stood there in the clip): closed with what lies around them
    K = K.astype(np.float32) / 255
    C = C.astype(np.float32) / 100 - 0.75
    K2 = cv2.morphologyEx(
        cv2.copyMakeBorder(K, 12, 12, 12, 12, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    )[12:-12, 12:-12]
    g = np.clip((K2 - K) * 1.6, 0, 1)
    G = lambda a: cv2.GaussianBlur(a, (0, 0), 3.5)
    return C * (1 - g) + G(C * K) / np.maximum(G(K), 1e-3) * g, np.maximum(K, K2)


def look(p, n, f, lx, ly):  # one set at the frame: foam (0 water ... 1 foam), how well it is known, the two tones
    import torch

    TF = torch.nn.functional
    s = SETS[p][n]
    z = _p["z" + p]
    J = z["J"]
    k = int(np.clip(np.searchsorted(J, f, side="right") - 1, 0, len(J) - 2))
    u = float(np.clip((f - J[k]) / (J[k + 1] - J[k]), 0, 1))
    us = u * u * (3 - 2 * u)
    c = _p.setdefault(p + n, {})
    NX, NY = s["nx"], s["ny"]
    if c.get("k") != k:
        t = lambda v: torch.tensor(v.astype(np.float32), device="cuda")
        c.update(
            k=k,
            m=[
                (
                    torch.stack([t(v) for v in shut(z["C" + n][q], z["K" + n][q])])
                    if p == "b"
                    else torch.stack([t(z["C" + n][q]) / 100 - 0.75, t(z["K" + n][q]) / 255])
                )[None]
                for q in (k, k + 1)
            ],
            F=t(z["F"][k]).permute(2, 0, 1)[None] if n == "n" else None,
            T=[t(z["T" + n][q])[None] for q in (k, k + 1)],
        )
    i, j = (lx - s["x0"]) / s["hx"], (ly - s["y0"]) / s["hy"]
    S = lambda m, a, b, nx=NX, ny=NY, **kw: TF.grid_sample(
        m, torch.stack([(b + 0.5) / ny * 2 - 1, (a + 0.5) / nx * 2 - 1], -1)[None], align_corners=False, **kw
    )[0]
    F = S(c["F"], i, j) if n == "n" else (0.0, 0.0)
    a = S(c["m"][0], i - u * F[1], j - u * F[0], mode="bicubic")
    b = S(c["m"][1], i + (1 - u) * F[1], j + (1 - u) * F[0], mode="bicubic")
    w0, w1 = a[1].clamp(0, 1) * (1 - us), b[1].clamp(0, 1) * us
    d = (a[0] * w0 + b[0] * w1) / (w0 + w1).clamp(min=0.05)
    ti, tj = i / s["qx"] - 0.5, j / s["qy"] - 0.5
    T = sum(S(m, ti, tj, *m.shape[2:], padding_mode="border") * q for m, q in zip(c["T"], (1 - u, u))).permute(1, 2, 0)
    return d, (w0 + w1).clamp(0, 1), T


def hazy(f, dh, kk):  # 0 where the clip shows only haze (hazeline.py), 1 a few points below that line
    import torch, sealook as SL

    if "h" not in _p:
        _p["h"] = {k: v for k, v in np.load(R_ + "ref/hazeline.npz").items()}
    z = _p["h"]
    F = z["f"]
    i = int(np.clip(np.searchsorted(F, f) - 1, 0, len(F) - 2))
    u = float(np.clip((f - F[i]) / (F[i + 1] - F[i]), 0, 1))
    d = z["d"][i] * (1 - u) + z["d"][i + 1] * u
    W = dh.shape[1]
    l = torch.tensor(np.interp((np.arange(W) + 0.5) / kk, z["x"], d).astype(np.float32), device=dh.device)[None]
    return SL.sm((dh - l + PA["h0"]) / PA["h1"])


def paint(out, sea, w, Zs, P, eye, f, kk, ln, dh=None):
    """out: linear picture, ln: what the thin measured lines added to it. Returns the water with sheets of foam"""
    p = "a" if f < 600 else "b"
    en = PA["e" + p] if PA["e" + p] >= 0 else float(np.interp(f, *ON[p]))
    if en <= 0 or not os.path.exists(FN(p)):
        return out
    import torch, sealook as SL, flines as FL

    sm = SL.sm
    if "S" not in FL._p:
        FL._p["S"] = FL.Skin()
    if "z" + p not in _p:
        _p["z" + p] = {k: v for k, v in np.load(FN(p)).items()}
    lx, ly = FL._p["S"].frame(f, eye)(P[..., 0], P[..., 1])
    d, kn, T = look(p, "n", f, lx, ly)
    far = sm((Zs - 120.0) / 50.0) * sea
    d2, k2, T2 = look(p, "f", f, lx, ly)
    far = torch.maximum(far, (1 - sm(kn / 0.5)) * (Zs > 95.0))
    d = d * (1 - far) + d2 * far
    kn = kn * (1 - far) + k2 * far
    T = T * (1 - far)[..., None] + T2 * far[..., None]
    T0, T1 = T[..., :3], T[..., 3:]
    px = (Zs / 506.6 / 0.10).clamp(min=1.0, max=60.0)
    lv = torch.log2(px)
    l0 = torch.floor(lv)
    v = sm(lv - l0)
    q1, q2 = [(1.63 * 2.0**l).clamp(min=2.2) for l in (l0, l0 + 1)]
    n_ = (
        lambda c, o: SL.tx(lx / (c * q1 * 2.0**l0) + 0.37 * l0 + o, ly / (c * 2.0**l0) + 0.21 * l0) * (1 - v)
        + SL.tx(lx / (c * q2 * 2.0 ** (l0 + 1)) + 0.37 * (l0 + 1) + o, ly / (c * 2.0 ** (l0 + 1)) + 0.21 * (l0 + 1)) * v
    )  # my own noise, lumps of 2 ... 30 points of the clip at every distance, far out longer in depth: the view is flat there
    n1, n2 = n_(4.5, 0.1), n_(13.0, 0.6)
    s = sm((d + PA["fr"] * (0.6 * n1 + 0.4 * n2) - 0.5) / PA["wd"] + 0.5)
    s = s * (1 - PA["lin"]) + d.clamp(0, 1) * PA["lin"]
    s = s + PA["out"] * (d.clamp(-PA['dn'], 1.6) - d.clamp(0, 1))
    q = s * (1 + PA["ins"] * n1 + PA["big"] * n2)
    s3 = sea.float()[..., None]
    ln = 0 * out if ln is None else ln
    bs = (out - ln).clamp(min=1e-4)
    r = (bs / SL.mblur(bs, s3, 2.4 * kk).clamp(min=1e-4)).clamp(0.5, 1.7)
    r = r.mean(-1, keepdim=True)
    r = r ** PA["rip"]
    g0, g1 = T0.clamp(min=1e-4) ** (1 / 2.2), T1.clamp(min=1e-4) ** (1 / 2.2)
    new = torch.maximum(g0 + (g1 - g0) * q[..., None], PA['g0'] * g0) ** 2.2 * r + ln * PA["line"]
    w3 = SL.mblur(w[..., None].expand(*w.shape, 3), s3, 2.0 * kk)[..., 0]
    so = sm((w3 - 0.55) / 0.25) * (1 - sm((Zs - 60.0) / 30.0)) if p == "b" else sm((w3 - PA["w0"]) / PA["w1"])
    ks = (sm((kn - 0.3) / 0.5) * (1 - (s3[..., 0] < 0.5).float()))[..., None].expand(*kn.shape, 1)
    kb = SL.wsplat.blurk(ks.permute(2, 0, 1)[None], 6.0 * kk)[0, 0]
    k1 = SL.mblur(ks.expand(*kn.shape, 3), s3, 1.4 * kk)[..., 0]
    fz = sm((Zs - 100.0) / 60.0)
    ks = (
        ks[..., 0] * sm((k1 - 0.3) / 0.6) * (1 - fz * (1 - sm((kb - 0.52) / 0.40)))
    )  # towards the haze at the horizon and towards water nobody saw it fades out softly
    if p == "b":
        w7 = SL.mblur(w[..., None].expand(*w.shape, 3), s3, 6.0 * kk)[..., 0]
        so = torch.maximum(
            so, sm((w7 - 0.30) / 0.25) * (1 - sm((Zs - 45.0) / 25.0))
        )  # gaps in the closed white water beside the ship stay as they are
    rg = sm((Zs - 10.0) / 8.0) * (1 - sm((Zs - 480.0) / 160.0)) * sea * ks * (1 - so) * en * (hazy(f, dh, kk) if dh is not None else 1.0)
    paint.last = dict(d=d, s=s, rg=rg, kn=kn)
    return out + (new - out) * rg[..., None]


if __name__ == "__main__" and sys.argv[1] == "measure":
    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    p = sys.argv[2]
    F = [int(q) for q in sys.argv[3].split(",")] if len(sys.argv) > 3 and sys.argv[3] != "all" else KEYS[p]
    measure(p, F, sys.argv[4] if len(sys.argv) > 4 else FN(p))
if __name__ == "__main__" and sys.argv[1] == "merge":  # merge near.npz far.npz out.npz: near set of the first, far set of the second
    a, b = [dict(np.load(q)) for q in sys.argv[2:4]]
    assert (a["J"] == b["J"]).all()
    a.update({k: v for k, v in b.items() if k.endswith("f") and len(k) == 2})
    np.savez_compressed(sys.argv[4], **a)
if __name__ == "__main__" and sys.argv[1] == "join":  # join a.npz b.npz out.npz: keys of both, one after the other
    a, b = [dict(np.load(q)) for q in sys.argv[2:4]]
    np.savez_compressed(sys.argv[4], **{k: np.concatenate([a[k], b[k]]) for k in a})
if __name__ == "__main__" and sys.argv[1] == "put":  # put new.npz into.npz: keys measured again take the place of the old ones
    a, b = [dict(np.load(q)) for q in sys.argv[2:4]]
    for i, j in enumerate(a["J"]):
        q = int(np.where(b["J"] == j)[0][0])
        [b[k].__setitem__(q, a[k][i]) for k in a if k not in "JF"]
    np.savez_compressed(sys.argv[3], **b)
    print("put", len(a["J"]), "keys")
