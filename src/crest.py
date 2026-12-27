"""Top of the giant wave, frames 442-535: two lumps of white water with green light between them, ragged strips to port, the closed white mass to starboard.
Taken from the clip: where white water is and where water is (one map "more foam / less foam" a frame, mean of the neighbouring frames laid over each other), broad tones of the two (26 x 9 points), movement of the wave top as a whole.
Mine: the frayed edges, the inside of the white, ripples on the water, thin threads (flines.py).
 python crest.py track      -> ref/cresttrack.npz (affine movement of the wave top against frame 500)
 python crest.py measure    -> ref/cresttop.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ
F0_, F1_, H6 = 440, 536, 216
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def hor(f, x):
    import seacam

    A = np.asarray(seacam.cam(f)[1], float)
    return 179.5 - 506.6 * ((x - 312.5) / 506.6 * A[0, 2] + A[2, 2]) / A[1, 2]


def free(f, grow=5):  # 1 = nothing in front of the water: ship, wiper arm, window post left out
    import seamask
    from glass import POST

    m = ~seamask.mask(f, grow)
    w = np.load(R_ + "ref/wiper2.npz")
    i = np.where(w["f"] == f)[0]
    x = np.arange(626)[None]
    if len(i):
        L, R = [np.where(np.isfinite(w[n][i[0]]), w[n][i[0]], e)[:, None] for n, e in (("L", 1e4), ("R", -1e4))]
        q = 4 + 2 * float(max(w["sl"][i[0]], w["sr"][i[0]]))
        m = m & ~((x > L - q) & (x < R + q))
    if f > 476:
        m = m & (x < float(np.interp(f, *POST[0])) - 7)
    if f > 511:  # white water thrown up by the bow stands in front of the wave: left out as well (outlines of over.py, clouds of plume.py)
        import spraymask, over

        m = m & ~spraymask.mask(f, 9, 0.03)
        if f >= 520:
            p = np.zeros((360, 626), np.uint8)
            cv2.fillPoly(p, [np.round(np.asarray(over.poly(over.OUT, f), float)).astype(np.int32)], 1)
            m = m & (cv2.dilate(p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))) == 0)
    return m


def track():
    import yuv

    rd = yuv.Reader(R_ + "ref/orig.mp4")
    g = {}
    T = {500: np.eye(3)}
    x = np.arange(626)
    for f in range(F0_ - 5, F1_ + 6):
        v = rd(f)[:360, :626]
        q = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
        h = hor(f, x)
        y = np.arange(360)[:, None]
        g[f] = (cv2.GaussianBlur(q, (0, 0), 1.0), (free(f, 6) & (y > h + 24) & (y < h + 128)).astype(np.uint8) * 255)

    def step(a, b):
        p = cv2.goodFeaturesToTrack(g[a][0], 260, 0.012, 7, mask=g[a][1])
        q, st, _ = cv2.calcOpticalFlowPyrLK(g[a][0], g[b][0], p, None, winSize=(21, 21), maxLevel=3)
        r, s2, _ = cv2.calcOpticalFlowPyrLK(g[b][0], g[a][0], q, None, winSize=(21, 21), maxLevel=3)
        ok = (st[:, 0] > 0) & (s2[:, 0] > 0) & (np.hypot(*(r - p)[:, 0].T) < 0.8)
        u = np.clip(q[:, 0].round().astype(int), 0, [625, 359])
        ok &= g[b][1][u[:, 1], u[:, 0]] > 0
        M, inl = cv2.estimateAffinePartial2D(p[ok], q[ok], ransacReprojThreshold=1.6)
        return np.vstack([M, [0, 0, 1]]), int(ok.sum()), int(inl.sum())

    for f in range(500, F1_ + 5):
        M, n, k = step(f, f + 1)
        T[f + 1] = M @ T[f]
        print(f + 1, n, k, np.round(M[:2].ravel(), 3)) if f % 6 == 0 else None
    for f in range(500, F0_ - 5, -1):
        M, n, k = step(f, f - 1)
        T[f - 1] = M @ T[f]
        print(f - 1, n, k, np.round(M[:2].ravel(), 3)) if f % 6 == 0 else None
    F = sorted(T)
    np.savez(R_ + "ref/cresttrack.npz", f=np.array(F), T=np.stack([T[f] for f in F]))
    print("scale", {f: round(float(np.hypot(T[f][0, 0], T[f][1, 0])), 3) for f in F if f % 10 == 0})


def two(L, v, ok, sx, sy):  # water and foam around every point, and where between them the point lies (as in patches.py)
    G = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), sx, sigmaY=sy)
    t = G(L * ok) / np.maximum(G(ok), 1e-4)
    for _ in range(5):
        a, b = ok * (L < t), ok * (L >= t)
        ga, gb = G(a), G(b)
        m0, m1 = G(L * a) / np.maximum(ga, 1e-4), G(L * b) / np.maximum(gb, 1e-4)
        t = 0.5 * (m0 + m1)
    T0, T1 = [np.stack([G(v[..., i] * q) for i in range(3)], -1) / np.maximum(g, 1e-4)[..., None] for q, g in ((a, ga), (b, gb))]
    return ((L - m0) / np.maximum(m1 - m0, 16.0)).clip(-0.75, 1.75), T0, T1


def bodies(m, area, k=13):  # only the larger closed white areas of a mask
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lb, st, ce = cv2.connectedComponentsWithStats(m)
    return np.isin(lb, [j for j in range(1, n) if st[j][4] > area]).astype(np.uint8)


def measure():
    import yuv, torch
    from glass import Glass
    from wsplat import blurk

    rd = yuv.Reader(R_ + "ref/orig.mp4")
    z = np.load(R_ + "ref/cresttrack.npz")
    TR = {int(f): T for f, T in zip(z["f"], z["T"])}
    V, OK = {}, {}
    hz = np.load(R_ + "ref/hazeline.npz")
    x = np.arange(626)
    y = np.arange(360)[:, None]
    G = Glass(626)
    G.bare = True
    G.dr = {k: v[:0] for k, v in G.dr.items()}
    G.dark = lambda f: torch.zeros(G.H, G.W, device="cuda")
    G.armlight = 0.0
    O = dict(f=[], d=[], k=[], T=[], top=[], low=[], b=[])
    for f in range(F0_ - 5, F1_ + 6):
        V[f] = rd(f)[:360, :626].astype(np.float32)
        i = int(np.clip(np.searchsorted(hz["f"], f), 0, len(hz["f"]) - 1))
        OK[f] = (free(f) & (y > hor(f, x) + np.interp(x + 0.5, hz["x"], hz["d"][i]) - 9)).astype(np.float32)
    for f in range(F0_, F1_ + 1):
        s, w = np.zeros((360, 626, 3), np.float32), np.zeros((360, 626), np.float32)
        for q in range(-5, 6):
            g = f + q
            if g not in V:
                continue
            M = (TR[g] @ np.linalg.inv(TR[f]))[:2].astype(np.float64)
            fl = cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC
            ok = cv2.warpAffine(OK[g], M, (626, 360), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR) if q else OK[g]
            im = cv2.warpAffine(V[g], M, (626, 360), flags=fl, borderMode=cv2.BORDER_REPLICATE) if q else V[g]
            k = np.where(ok > 0.97, 1.0, 0.0).astype(np.float32) * float(np.exp(-0.5 * (q / 1.05) ** 2) + 2e-4 * (abs(q) > 2))
            s += im * k[..., None]
            w += k
        ship = free(f, 5) if f < 478 else free(f, 5)
        kn = (w > 1e-5).astype(np.float32)
        v = s / np.maximum(w, 1e-6)[..., None]
        L = v @ np.array([0.114, 0.587, 0.299], np.float32)
        L = cv2.GaussianBlur(L * kn, (0, 0), 0.65) / np.maximum(cv2.GaussianBlur(kn, (0, 0), 0.65), 0.05)
        d, T0, T1 = two(L, v, kn, 26.0, 9.0)
        T0, T1 = T0, two(L, v, kn, 17.0, 8.0)[2]
        bo = cv2.morphologyEx(
            ((cv2.GaussianBlur(d * kn, (0, 0), 1.6) > 0.52)).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 9))
        )
        n, lb, st, ce = cv2.connectedComponentsWithStats(bo)
        tl = hor(f, x) + np.interp(x + 0.5, hz["x"], hz["d"][int(np.clip(np.searchsorted(hz["f"], f), 0, len(hz["f"]) - 1))])
        keep = np.isin(lb, [j for j in range(1, n) if st[j][4] > 150 and st[j][1] < tl[int(np.clip(ce[j][0], 0, 625))] + 62])
        lo = np.where(keep.any(0), 359 - np.argmax(keep[::-1], 0), np.nan)
        g0 = np.isfinite(lo)
        lo = np.where(g0, lo, tl + 22)
        lo = np.convolve(np.pad(lo, 24, mode="edge"), np.hanning(49) / np.hanning(49).sum(), "valid")
        O["low"].append(lo[::13].astype(np.float32))
        a, b = [
            torch.tensor(lin(G.shoot(f, torch.full((G.H, 626, 3), q, device="cuda"), grain=0.0).cpu().numpy()), device="cuda").float()
            for q in (0.15, 0.45)
        ]
        g_ = (b - a) / 0.30
        ve = a - g_ * 0.15
        sm = lambda t: blurk(t.permute(2, 0, 1)[None], 9.0)[0].permute(1, 2, 0)[:360].cpu().numpy()
        g_, ve = sm(g_), sm(ve)
        T0, T1 = [((lin(q[..., ::-1] / 255.0) - ve) / np.maximum(g_, 0.05)).clip(0.004, 2.0) for q in (T0, T1)]
        O["f"].append(f)
        O["d"].append(((d + 0.75) * 100).round().clip(0, 250).astype(np.uint8)[:H6])
        O["k"].append((cv2.GaussianBlur(kn, (0, 0), 2.0) * 255).astype(np.uint8)[:H6])
        O["T"].append(
            np.concatenate([cv2.resize(q_[:H6].astype(np.float32), (48, 36), interpolation=cv2.INTER_AREA) for q_ in (T0, T1)], -1).astype(np.float16)
        )
        O["top"].append(
            (hor(f, x) + np.interp(x + 0.5, hz["x"], hz["d"][int(np.clip(np.searchsorted(hz["f"], f), 0, len(hz["f"]) - 1))]))[::13].astype(
                np.float32
            )
        )
        O["b"].append(
            (
                cv2.GaussianBlur(
                    cv2.dilate(bodies(d * kn > 0.5, 500, 11), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))).astype(np.float32), (0, 0), 4.0
                )
                * 255
            ).astype(np.uint8)[:H6]
        )
        if f % 10 == 0:
            print(f, "known %.2f" % kn[:H6].mean(), "foam %.2f" % (d[:H6][kn[:H6] > 0] > 0.5).mean(), flush=True)
    np.savez_compressed(R_ + "ref/cresttop.npz", **{k: np.stack(v) if k != "f" else np.array(v) for k, v in O.items()})


_c = {}
ON = ([442, 458, 530, 535], [0.0, 1.0, 1.0, 0.0])
PA = dict(fr=0.30, wd=0.50, lin=0.36, out=1.0, ins=0.015, big=0.03, rel=0.020, rip=0.55, up=7.0, mar=7.0, so=0.34)
PA.update({k: float(v) for k, v in (q.split(":") for q in os.environ.get("CREST", "").split(",") if q)})


def nz(u, v):  # my own soft noise, repeats after 1, waves of 1 ... 1/13
    import torch

    TF = torch.nn.functional
    if "n" not in _c:
        g = torch.Generator(device="cuda").manual_seed(47)
        q = torch.fft.fftfreq(256, 1 / 256, device="cuda")
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        n = torch.fft.ifft2(
            torch.fft.fft2(torch.randn(256, 256, generator=g, device="cuda")) * torch.where((r >= 1) & (r < 13), r.clamp(min=1) ** -1.15, 0 * r)
        ).real
        _c["n"] = TF.pad((n / n.std())[None, None], (2, 2, 2, 2), mode="circular")
    return TF.grid_sample(
        _c["n"],
        torch.stack([((u - torch.floor(u)) * 256 + 2.5) / 260 * 2 - 1, ((v - torch.floor(v)) * 256 + 2.5) / 260 * 2 - 1], -1)[None],
        align_corners=False,
        mode="bicubic",
    )[0, 0]


def paint(out, sea, shp, w, f, kk, ln=None):
    """out: linear picture without glass. Returns it with the measured outlines of white water at the top of the great wave"""
    en = float(np.interp(f, *ON)) * PA.get("en", 1.0)
    if en <= 0 or not os.path.exists(R_ + "ref/cresttop.npz"):
        return out
    import torch, sealook as SL, wsplat

    TF = torch.nn.functional
    sm = SL.sm
    D = out.device
    H, W = w.shape
    if "z" not in _c:
        _c["z"] = dict(np.load(R_ + "ref/cresttop.npz"))
        tr = np.load(R_ + "ref/cresttrack.npz")
        _c["T"] = {int(a): b for a, b in zip(tr["f"], tr["T"])}
    z = _c["z"]
    i = int(np.where(z["f"] == int(round(f)))[0][0])
    T_ = np.linalg.inv(_c["T"][int(round(f))])
    t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    x6, y6 = (xx + 0.5) / kk - 0.5, (yy + 0.5) / kk - 0.5
    d, k = t3(z["d"][i]) / 100 - 0.75, t3(z["k"][i]) / 255
    k = sm((k - 0.5) / 0.4)
    q = wsplat.blurk(torch.stack([d * k, k])[None], 5.0)[0]
    k2 = (q[1] / 0.12).clamp(0, 1)
    d = d * k + (1 - k) * q[0] / q[1].clamp(min=1e-3)
    S = lambda m, a, b, **kw: TF.grid_sample(
        m, torch.stack([(a + 0.5) / m.shape[3] * 2 - 1, (b + 0.5) / m.shape[2] * 2 - 1], -1)[None], align_corners=False, padding_mode="border", **kw
    )[0]
    q = S(torch.stack([d, k2])[None], x6, y6, mode="bicubic")
    d, k2 = q[0], q[1].clamp(0, 1)
    To = (
        S(t3(z["T"][i]).permute(2, 0, 1)[None], (x6 + 0.5) / 626 * 48 - 0.5, (y6 + 0.5) / 216 * 36 - 0.5, mode="bicubic")
        .permute(1, 2, 0)
        .clamp(min=1e-4)
    )
    T0, T1 = To[..., :3], To[..., 3:]
    xr, yr = [float(T_[j, 0]) * x6 + float(T_[j, 1]) * y6 + float(T_[j, 2]) for j in (0, 1)]
    n1 = 0.6 * nz(xr / 60.0, yr / 46.0) + 0.5 * nz(xr / 34.0 + 0.3, yr / 88.0 + 0.6)
    n2 = nz(xr / 150.0 + 0.4, yr / 110.0 + 0.2)
    a_, b_ = xr / 130.0 + 0.15, yr / 92.0 + 0.7
    re = (nz(a_, b_) - nz(a_ + 0.020, b_ + 0.040)).clamp(-2.5, 2.5)  # my noise goes with the wave top
    s = sm((d + PA["fr"] * (0.62 * n1 + 0.38 * n2) - 0.5) / PA["wd"] + 0.5)
    s = s * (1 - PA["lin"]) + d.clamp(0, 1) * PA["lin"]
    s = s + PA["out"] * (d.clamp(-0.6, 1.5) - d.clamp(0, 1))
    fo = sm((s - 0.45) / 0.4)
    q = s * (1 + (PA["ins"] * n1 + PA["big"] * n2 + PA["rel"] * re) * fo)
    q = wsplat.blurk(q[None, None], PA["so"] * kk)[0, 0]
    m3 = (sea & (shp < 0.5)).float()[..., None]
    bs = out.clamp(min=1e-4)
    r = (bs / SL.mblur(bs, m3, 2.4 * kk).clamp(min=1e-4)).clamp(0.5, 1.7).mean(-1, keepdim=True) ** PA["rip"]
    wm = SL.mblur(w[..., None].expand(H, W, 3), m3, 3.0 * kk)[..., :1]
    r = 1 + (r - 1) * (1 - sm(wm / 0.16)) * (1 - fo[..., None]) * m3  # ripples of my own water, nothing of the old edges of foam
    g0, g1 = T0 ** (1 / 2.2), T1.clamp(min=1e-4) ** (1 / 2.2)
    new = torch.maximum(g0 + (g1 - g0) * q[..., None], 0.55 * g0) ** 2.2 * r
    xs = (np.arange(W) + 0.5) / kk
    X13 = np.arange(z["top"].shape[1]) * 13.0
    top, low = [t3(np.interp(xs, X13, z[n][i]))[None] for n in ("top", "low")]
    P = _c["T"][int(round(f))] @ np.array([238.0, 58.0, 1.0])
    pk = PA["up"] * float(np.interp(f, [486, 498], [0.3, 1.0])) * torch.exp(-(((x6 - float(P[0])) / 44.0) ** 2))
    rt = sm((y6 - top + 4.0) / 9.0)
    rt = torch.maximum(rt, sm((y6 - top + pk + 2.0) / 7.0) * sm((d - 0.45) / 0.35))
    wb = SL.mblur(w[..., None].expand(H, W, 3), m3, 5.0 * kk)[..., 0] * m3[..., 0]
    bd = (wb > 0.42) & (y6 > top + 4.0) & (y6 < top + 78.0)
    lo_ = torch.where(bd, y6, torch.zeros_like(y6)).amax(0)
    g_ = (lo_ > 0).float()
    r_ = int(16 * kk)
    q = TF.avg_pool1d(TF.pad(torch.stack([torch.maximum(lo_, low[0]) * g_ + low[0] * (1 - g_)])[None], (r_, r_), mode="replicate"), 2 * r_ + 1, 1)[
        0, 0
    ]
    low = torch.maximum(low, q[None] + 5.0)
    rb = 1 - sm((y6 - low - PA["mar"] - 5.0 * n2) / 24.0)  # down to where the simulated foam ends, too: none of it is left under the measured outline
    sk = ((~sea) & (shp < 0.02) & (y6 < top + 12.0)).float()
    q = wsplat.blurk(torch.cat([out * sk[..., None], sk[..., None]], -1).permute(2, 0, 1)[None], 9.0 * kk)[0].permute(1, 2, 0)
    hz_ = (sea.float() * (1 - sm((y6 - top - 0.5) / 7.0)) * (q[..., 3] / 0.02).clamp(0, 1) * en)[..., None]
    hz_ = wsplat.blurk(hz_.permute(2, 0, 1)[None], 0.8 * kk)[0].permute(1, 2, 0)
    out = out + (q[..., :3] / q[..., 3:].clamp(min=0.004) - out) * hz_  # above the line where the clip shows only haze there is no far water
    b = S(t3(z["b"][i])[None, None] / 255, x6, y6)[0]
    rb = rb * torch.maximum(
        sm((b - 0.1) / 0.5), 1 - sm((y6 - top - 40.0) / 14.0)
    )  # far down the face only around closed white water, my own threads elsewhere
    sh_ = wsplat.blurk(shp[None, None], 0.5 * kk)[0, 0]
    rg = (en * rt * rb * k2 * (1 - sh_)).clamp(0, 1)
    paint.last = dict(d=d, s=s, rg=rg)
    return out + (new - out) * rg[..., None]


if __name__ == "__main__":
    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    dict(track=track, measure=measure)[sys.argv[1]]()
