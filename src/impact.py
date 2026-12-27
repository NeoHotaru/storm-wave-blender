"""The second in which the great wave breaks over the bow, frames 512-563: splash to port and to starboard, the sheet over the bow, the water that falls on the deck.
Taken from the clip, frame by frame: the outline of the white water (features of some 4 points of the clip and more), its broad light (fields of 12 points and more), where water stands in front of the ship.
Mine: frayed edges, grain, relief and drops, the ship and the sea behind it.
 python impact.py measure    -> ref/impact.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ
F0_, F1_ = 511, 563
lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
G_ = lambda a, s, t=None: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s, sigmaY=t or s)
ramp = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def measure():
    os.environ["NOWHITE"] = "1"
    os.environ["LOOK"] = "dclsw"
    os.environ["DOWN"] = "3"
    import yuv, torch, comp, final, seamask, seacam, crest, plume, over
    from glass import Glass, POST
    from wsplat import blurk

    rd = yuv.Reader(R_ + "ref/orig.mp4")
    G = Glass(640)
    G.bare = True
    G.dr = {k: v[:0] for k, v in G.dr.items()}
    G.dark = lambda f: torch.zeros(G.H, G.W, device="cuda")
    G.armlight = 0.0
    O = dict(f=[], d=[], g=[], k=[], T=[], b=[], a=[], a0=[])
    T_ = []
    x = np.arange(626)[None]
    y = np.arange(360)[:, None]
    W3 = np.array([0.114, 0.587, 0.299], np.float32)
    for f in range(F0_, F1_ + 1):
        v = rd(f)[:360, :626].astype(np.float32)
        post = x > float(np.interp(f, *POST[0])) - 7 if f < 570 else 0 * x > 1
        sh0 = seamask.mask(f, 0)
        sh3 = cv2.dilate(sh0.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ok = (~sh3 & ~post).astype(np.float32)
        L = v @ W3
        # water in front of the ship: brighter than my dry ship at the same place, or green where the ship is grey
        dry = np.clip((G.shoot(f, final.scene((HEAVY + "r1920"), f), grain=0.0) * 255).cpu().numpy()[..., ::-1], 0, 255)
        dry = cv2.resize(dry, (626, 360), interpolation=cv2.INTER_AREA).astype(np.float32)
        s1 = cv2.erode(sh0.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32) * (~post)
        q = np.maximum(G_(s1, 1.7), 0.03)
        nb = lambda c: (G_(c * s1, 1.7) / q) * (s1 > 0)
        tl = lambda c: (c[..., 0] + c[..., 1]) * 0.5 - c[..., 2]
        gu = ramp((x - 470.0) / 40.0) * ramp((y - 170.0) / 30.0)
        lo = ramp((y - 285.0) / 20.0)
        D = nb(L - dry @ W3)
        a = (
            np.maximum(
                ramp((D - 11.0 - 15.0 * gu - 12.0 * lo) / 34.0),
                ramp((nb(tl(v) - tl(dry)) - 9.0 - 14.0 * gu - 10.0 * lo) / 15.0) * float(np.interp(f, [524, 527], [0, 1])),
            )
            * s1
        )
        if f < 548:
            a = a * (1 - np.exp(-((((x - 305.0) / 24.0) ** 2 + ((y - 246.0) / 15.0) ** 2) ** 2)))  # painted mark on the deck
        ao = cv2.morphologyEx((a > 0.35).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        a = a * (cv2.dilate(ao, np.ones((5, 5), np.uint8)) > 0)
        a0 = a.copy()
        r_ = int(round(float(np.interp(f, [526, 533], [0, 8]))))
        if r_ > 0:  # what lies between the lumps and the water behind the bow is under water, too: rail and wall of the bow
            wet = np.maximum(a, (~sh0 & ~post) * 1.0).astype(np.float32)
            cl = cv2.morphologyEx(
                cv2.copyMakeBorder(wet, 30, 30, 30, 30, cv2.BORDER_REPLICATE),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1,) * 2),
            )[30:-30, 30:-30]
            zo = ramp((x - 222.0) / 10.0) * ramp((506.0 - x) / 10.0) * ramp((262.0 - y) / 14.0)
            a = np.maximum(a, G_(cl, 1.0) * s1 * zo * 0.96)
        wa = float(np.interp(f, [530.5, 535, 545, 549], [0, 0.94, 0.94, 1.0]))
        aw = 0.0
        if wa > 0:  # wall and rail of the bow: hidden behind the falling water in the clip
            C_, Z_, I_ = comp.load(f"{HEAVY}r1920/d2/{f:04d}.exr")
            H, W = Z_.shape
            kk = W / 626
            eye, A_, S_, M_ = [torch.tensor(np.asarray(q, np.float32), device="cuda") for q in seacam.cam(f)]
            yy, xx = torch.meshgrid(torch.arange(H, device="cuda").float(), torch.arange(W, device="cuda").float(), indexing="ij")
            r9 = ((xx + 0.5 - 313.0 * kk) / (506.6 * kk))[..., None] * A_[0] + ((yy + 0.5 - 180.0 * kk) / (506.6 * kk))[..., None] * A_[1] + A_[2]
            P9 = (r9 * Z_[..., None] + eye - S_) @ M_ + torch.tensor(np.asarray(seacam.G, np.float32), device="cuda")
            wl = ((I_ - 2).abs() < 0.5) & (P9[..., 2] > 0.32) & (P9[..., 0] > 13.8) & ((P9[..., 0] > 20.5) | (P9[..., 1].abs() > 2.7)) & (Z_ > 0.1)
            wl = wl | ((f > 547) & ((I_ - 2).abs() < 0.5) & (P9[..., 2] > 0.32) & (P9[..., 0] > 11.6) & (P9[..., 1] < -2.2))
            wl = cv2.resize(wl.float().cpu().numpy(), (626, int(round(H / kk))), interpolation=cv2.INTER_AREA)[:360]
            wl = np.pad(wl, ((0, 360 - len(wl)), (0, 0)), mode="edge")
            wl = G_(cv2.dilate((wl > 0.06).astype(np.float32) if f > 545 else wl, np.ones((5, 5), np.uint8)), 1.4)
            a = np.maximum(a, wl * wa * s1)
            aw = G_(cv2.dilate(wl, np.ones((5, 5), np.uint8)), 1.0) * wa
        w2 = float(f > 555.5)
        ke = None
        if f > 548.5:  # from 556 the whole foredeck and the side deck lie under the water, only the upper deck, its rail and the gun stand out
            un = ((I_ - 2).abs() < 0.5) & (Z_ > 0.1) & ((P9[..., 0] > 10.55) | (P9[..., 2] < 1.95))
            ke = ((I_ - 2).abs() < 0.5) & ~un
            ar = lambda q: (lambda c: np.pad(c, ((0, 360 - len(c)), (0, 0)), mode="edge"))(
                cv2.resize(q.float().cpu().numpy(), (626, int(round(H / kk))), interpolation=cv2.INTER_AREA)[:360]
            )
            un, ke = ar(un), ar(ke)
            u1 = np.minimum(G_(cv2.dilate((un > 0.06).astype(np.float32), np.ones((5, 5), np.uint8)), 0.8), np.clip(1 - ke * 1.6, 0, 1))
            hu = u1 * w2 > 0.5
            a0 = a0 * cv2.erode((ke > 0.9).astype(np.uint8), np.ones((9, 9), np.uint8))  # hidden in paint() with the mask of the render itself
        hid = a > 0.5
        if ke is not None:
            hid = hid | hu
            big_ = cv2.dilate(sh0.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            ok = (~big_ & ~post).astype(np.float32)
            hid = hid & (
                cv2.dilate((ke > 0.08).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
            )  # light fringe of the codec round the rail and the gun
        ok2 = np.maximum(ok, hid * 1.0).astype(np.float32)
        n1 = np.maximum(G_(ok2, 0.95), 0.03)
        L1 = G_(L * ok2, 0.95) / n1
        d, T0, T1 = crest.two(L1, v, ok2, 24.0, 17.0)
        T1 = crest.two(L1, v, ok2, 14.0, 10.0)[2]
        T0 = crest.two(L1, v, ok2, 17.0, 12.0)[1]
        big = crest.two(L1, v, ok2, 60.0, 46.0)
        far = 1 - ramp(G_(ok2, 14.0, 10.0) / 0.06)[..., None]
        T0, T1 = T0 * (1 - far) + big[1] * far, T1 * (1 - far) + big[2] * far
        gr = G_(d * ok2, 4.2) / np.maximum(G_(ok2, 4.2), 0.02)  # outline (1 point soft) and broad gradation (4.2 points soft)
        bo = crest.bodies(d * ok > 0.5, 700, 13)
        pl = np.zeros((360, 626), np.uint8)
        U = plume.edge(f)[0]
        up = np.interp(np.arange(626), plume.XG, U, right=999.0)
        pl[(y > up[None] + 1) & (x < 262) & (x > float(np.interp(f, [512, 513, 514, 515, 516], [400.0, 196.0, 174.0, 156.0, -99.0])))] = (
            1  # the hollow of the port splash and the gaps under the sheet belong to it
        )
        if f >= 520:
            cv2.fillPoly(pl, [np.round(np.asarray(over.poly(over.OUT, f), float)).astype(np.int32)], 1)
        if f >= 517:
            pl[
                (x > float(np.interp(f, [517, 521, 526], [500, 480, 470]))) & (y > float(np.interp(f, [517, 521, 526, 532], [250, 212, 176, 160])))
            ] = 1
        ho = crest.hor(f, x[0]) + float(np.interp(f, [512, 521, 530], [31.0, 30.0, 26.0]))
        bo = bo * (y > ho[None] - 6)
        bo = bo * ((y < 178) | (cv2.dilate(pl, np.ones((9, 9), np.uint8)) > 0)) if f < 526 else bo
        b = np.maximum(
            G_(cv2.dilate(bo, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) * (y > ho[None] - 8), 4.0),
            G_(cv2.dilate(pl, np.ones((9, 9), np.uint8)), 4.0),
        )
        fl = [
            torch.tensor(lin(G.shoot(f, torch.full((G.H, G.W, 3), q, device="cuda"), grain=0.0).cpu().numpy()), device="cuda").float()
            for q in (0.15, 0.45)
        ]
        g_ = (fl[1] - fl[0]) / 0.30
        ve = fl[0] - g_ * 0.15
        sm = lambda t: cv2.resize(blurk(t.permute(2, 0, 1)[None], 9.0)[0].permute(1, 2, 0).cpu().numpy(), (626, 360))
        g_, ve = sm(g_), sm(ve)
        T0, T1 = [((lin(q[..., ::-1] / 255.0) - ve) / np.maximum(g_, 0.05)).clip(0.004, 2.0) for q in (T0, T1)]
        u8 = lambda q, a_=0.0, s=1.0: ((q + a_) * s * 255).round().clip(0, 255).astype(np.uint8)
        cs = lambda q, w, h: cv2.resize(q.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).astype(np.float16)
        O["f"].append(f)
        O["d"].append(u8(d, 0.75, 0.4))
        O["g"].append(u8(gr, 0.75, 0.4))
        O["T"].append(np.concatenate([cs(T0, 48, 28), cs(T1, 48, 28)], -1))
        O["b"].append(u8(b))
        O["k"].append(u8(ok2))
        O["a"].append(u8(np.maximum(G_(a, 0.8), aw)))
        O["a0"].append(u8(G_(a0, 0.8)))
        if f in (513, 517, 521, 524, 527, 530, 533, 536, 539, 542, 545, 548, 551, 554, 557, 560):
            h = lambda q: cv2.cvtColor((np.clip(q, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            r = np.hstack([v.astype(np.uint8), h((d * ok).clip(0, 1.2) / 1.2 * 0.8 + 0.2 * b), h(a), dry.astype(np.uint8)])
            cv2.putText(r, str(f), (6, 22), 0, 0.7, (80, 255, 255), 2)
            T_.append(cv2.resize(r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        if f % 10 == 0:
            print(f, flush=True)
    np.savez_compressed(R_ + "ref/impact.npz", **{k: np.stack(v) if k != "f" else np.array(v) for k, v in O.items()})
    cv2.imwrite(R_ + "qa/impact_m.jpg", np.vstack([np.hstack(T_[i : i + 2]) for i in range(0, len(T_), 2)]), [1, 90])


_c = {}
ON = ([511, 512, 563, 563.6], [0.0, 1.0, 1.0, 0.0])
PA = dict(fr=0.17, wd=0.44, tex=0.022, rel=0.018, fine=0.010, ea=0.16, dr=1.0, hi=0.068)
PA.update({k: float(v) for k, v in (q.split(":") for q in os.environ.get("IMPACT", "").split(",") if q)})


def on(f):
    return float(np.interp(f, *ON)) * (1.0 if os.path.exists(R_ + "ref/impact.npz") and os.environ.get("NOIMPACT") != "1" else 0.0)


def drops(f, x6, y6):  # single drops thrown ahead of the port splash: my own flights, start on its upper edge -> (cover, light)
    import torch, plume

    if "dr" not in _c:
        r = np.random.default_rng(77)
        n = 120
        t0 = r.uniform(512.5, 536, n)
        u = r.random(n)
        x0 = 10 + 235 * u**0.8
        kf = sorted(plume.EDGE)
        xl = np.array([np.interp(t, kf, [plume.EDGE[q][0][0][0] for q in kf]) for t in t0])
        y0 = np.array([np.interp(x, plume.XG, plume.edge(min(t, 546.0))[0]) for x, t in zip(x0, t0)])
        _c["dr"] = dict(
            t0=t0,
            x0=x0,
            y0=y0 + r.uniform(-3, 9, n),
            vx=r.uniform(-7.0, -0.5, n),
            vy=r.uniform(-5.2, -0.6, n),
            li=r.uniform(6, 15, n),
            ra=np.clip(0.75 * np.exp(0.42 * r.standard_normal(n)), 0.45, 2.1),
            da=r.random(n) < 0.30,
            ok=x0 > xl + 10,
            el=r.uniform(1.0, 1.7, n),
        )
    d = _c["dr"]
    u = f - d["t0"]
    w = d["ok"] & (u > 0) & (u < d["li"])
    a, l = 0 * x6, 0 * x6
    for i in np.where(w)[0]:
        t = u[i]
        x, y = d["x0"][i] + d["vx"][i] * t, d["y0"][i] + d["vy"][i] * t + 0.16 * t * t
        gx, gy = d["vx"][i], d["vy"][i] + 0.32 * t
        s = np.hypot(gx, gy) + 1e-3
        gx, gy = gx / s, gy / s
        ra = d["ra"][i]
        dx, dy = x6 - x, y6 - y
        p, q = (dx * gx + dy * gy) / (ra * d["el"][i] + 0.10 * s), (dx * gy - dy * gx) / ra
        e = torch.exp(-((p * p + q * q) ** 1.4)) * min(1.0, t / 1.5) * min(1.0, (d["li"][i] - t) / 3.0) * 0.85
        l = torch.where(e > a, torch.full_like(l, 0.16 if d["da"][i] else 0.66), l)
        a = torch.maximum(a, e)
    return a, l


def fin(u, v):  # fine structure of white water, only what the small clip cannot show: waves of 5 ... 0.9 points of the clip, a piece of 341 points
    import torch

    TF = torch.nn.functional
    if "h" not in _c:  # rounded lumps with sharp creases between them, big ones carrying small ones
        g = torch.Generator(device="cuda").manual_seed(91)
        N = 1024
        q = torch.fft.fftfreq(N, 1 / N, device="cuda")
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        h = 0.0
        for lo, hi_, am in ((16, 34, 1.0), (34, 72, 0.55), (72, 150, 0.30), (150, 330, 0.17)):
            b = torch.fft.ifft2(
                torch.fft.fft2(torch.randn(N, N, generator=g, device="cuda")) * torch.where((r >= lo) & (r < hi_), r.clamp(min=1) ** -0.5, 0 * r)
            ).real
            h = h + am * (b / b.std()).abs()
        _c["h"] = TF.pad(((h - h.mean()) / h.std())[None, None], (2, 2, 2, 2), mode="circular")
    m = _c["h"]
    N = 1024
    return TF.grid_sample(
        m,
        torch.stack([((u - torch.floor(u)) * N + 2.5) / (N + 4) * 2 - 1, ((v - torch.floor(v)) * N + 2.5) / (N + 4) * 2 - 1], -1)[None],
        align_corners=False,
        mode="bilinear",
    )[0, 0]


def hires(NS, g_, n1, n3):  # lumps lit from above and threads drawn out along the way of the water, some places rough, some smooth
    e = 0.0
    for w, u, v, j in NS:
        for dl, wl in ((-0.22, 0.3), (0.0, 0.4), (0.22, 0.3)):
            z = 1 - g_ * dl
            a, b = u * z / 341.0 + j, v * z / 341.0 + 1.7 * j
            e = e + w * wl * (-(fin(a - 0.0012, b - 0.0030) - fin(a, b)) * 1.5 + 0.35 * fin(a, b))
    return e / np.sqrt(sum(w * w for w, *_ in NS)) * (1 + 0.55 * n1 + 0.35 * n3).clamp(0.15, 2.2)


def paint(out, shp, f, kk):
    """out: linear picture without glass and without white water of the impact; returns it with the water breaking over the bow"""
    en = on(f)
    if en <= 0:
        return out
    import torch, sealook as SL, wsplat, crest

    TF = torch.nn.functional
    sm = SL.sm
    D = out.device
    H, W = shp.shape
    if "z" not in _c:
        _c["z"] = dict(np.load(R_ + "ref/impact.npz"))
    z = _c["z"]
    i = int(np.where(z["f"] == int(round(f)))[0][0])
    t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
    yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
    x6, y6 = (xx + 0.5) / kk - 0.5, (yy + 0.5) / kk - 0.5
    d, g, b, a = t3(z["d"][i]) / 102.0 - 0.75, t3(z["g"][i]) / 102.0 - 0.75, t3(z["b"][i]) / 255, t3(z["a"][i]) / 255
    k = t3(z["k"][i]) / 255
    q = wsplat.blurk(torch.stack([d * k, g * k, k])[None], 4.0)[0]
    q2 = wsplat.blurk(torch.stack([d * k, g * k, k])[None], 16.0)[0]
    w1 = (q[2] / 0.10).clamp(0, 1)
    d, g = [v * k + (1 - k) * (w1 * q[j] / q[2].clamp(min=1e-3) + (1 - w1) * q2[j] / q2[2].clamp(min=1e-4)) for j, v in enumerate((d, g))]
    k2 = torch.ones_like(d)  # goes on behind the edge of the ship
    S = lambda m, u, v, **kw: TF.grid_sample(
        m, torch.stack([(u + 0.5) / m.shape[3] * 2 - 1, (v + 0.5) / m.shape[2] * 2 - 1], -1)[None], align_corners=False, padding_mode="border", **kw
    )[0]
    q = S(torch.stack([d, g, b, a, k2, t3(z["a0"][i]) / 255])[None], x6, y6, mode="bicubic")
    d, g, b, a, k2, a0 = q[0], q[1], q[2].clamp(0, 1), q[3].clamp(0, 1), q[4].clamp(0, 1), q[5].clamp(0, 1)
    fi = (
        lambda T: S(t3(T).permute(2, 0, 1)[None], (x6 + 0.5) / 626 * T.shape[1] - 0.5, (y6 + 0.5) / 360 * T.shape[0] - 0.5, mode="bicubic")
        .permute(1, 2, 0)
        .clamp(min=1e-4)
    )
    T = fi(z["T"][i])
    T0, T1 = T[..., :3], T[..., 3:]
    cx, cy, P = 300.0, float(np.interp(f, [512, 530, 556], [230.0, 170.0, 140.0])), 12.0
    g_ = float(np.interp(f, [512, 522, 532, 548, 560], [0.050, 0.045, 0.030, 0.018, 0.010]))
    NS = []  # my noise is thrown outwards with the water: two phases of the same field
    for o in (0.0, 0.5):
        u = (f / P + o) % 1.0
        s = np.exp(-g_ * P * (u - 0.5))
        j = int(np.floor(f / P + o)) * 0.37 + o * 0.21
        NS.append((1 - abs(2 * u - 1), (x6 - cx) * s, (y6 - cy) * s, j))
    nn = lambda sx, sy, o=0.0: sum(w * crest.nz(u / sx + j + o, v / sy + 1.7 * j + o) for w, u, v, j in NS) / np.sqrt(sum(w * w for w, *_ in NS))
    n1 = 0.62 * nn(56.0, 46.0) + 0.50 * nn(27.0, 25.0, 0.3)
    n2 = nn(150.0, 120.0, 0.6)
    n3 = nn(13.0, 12.0, 0.8)
    re = (
        nn(96.0, 80.0, 0.15)
        - sum(w * crest.nz((u + 2.0) / 96.0 + j + 0.15, (v + 3.4) / 80.0 + 1.7 * j + 0.15) for w, u, v, j in NS) / np.sqrt(sum(w * w for w, *_ in NS))
    ).clamp(-1.5, 1.5)
    E = sm(wsplat.blurk((d - g).abs()[None, None], 2.2 * kk)[0, 0] / float(np.interp(f, [530, 545], [0.20, 0.14])))
    wd = PA["wd"] + float(np.interp(f, [527, 536, 548], [0.0, 0.14, 0.22]))
    s = sm((d + PA["fr"] * float(np.interp(f, [528, 540], [1.0, 0.7])) * (0.6 * n1 + 0.5 * n3) - 0.5) / wd + 0.5)
    s = s + (d.clamp(-0.5, 1.5) - d.clamp(0, 1))
    q = g + (s - g) * E
    fo = sm((q - 0.4) / 0.45)
    q = q * (1 + (PA["tex"] * n2 + PA["rel"] * re + PA["fine"] * n3) * fo)
    q = (
        q * (1 + PA["hi"] * float(np.interp(f, [511.5, 521, 546, 562], [0.08, 1.0, 1.0, 0.10])) * hires(NS, g_, n1, n3) * fo)
        if kk > 1.9 and PA["hi"] > 0 and os.environ.get("FINE") == "1"
        else q
    )  # crisp where the clip has an outline, soft where it only has a gradation
    c0, c1 = T0 ** (1 / 2.2), T1 ** (1 / 2.2)
    new = torch.maximum(c0 + (c1 - c0) * q[..., None], 0.55 * c0) ** 2.2
    sh = wsplat.blurk(shp[None, None], 0.5 * kk)[0, 0]
    al = float(np.interp(f, [534, 540], [0.0, 1.0]))
    rg = (en * torch.maximum(sm((b - 0.12) / 0.5), al * torch.ones_like(b)) * k2 * (1 - sh)).clamp(0, 1)
    a_ = (a + PA["ea"] * (0.7 * n1 + 0.3 * n3) * 4 * a * (1 - a)).clamp(0, 1)
    rg = (rg + a_ * en * sh).clamp(0, 1)
    ke = getattr(sys.modules.get("comp"), "_g", {}).get("shpm") if f > 548.5 else None
    if ke is not None and ke[0] == f and ke[1].shape == shp.shape:
        if f == 563:
            a0 = torch.maximum(
                a0, 0.84 * wsplat.blurk(sys.modules["comp"]._g["rail"][None, None], 0.5 * kk)[0, 0].mul(1.6).clamp(0, 1)
            )  # the rail goes under
        ke = wsplat.blurk(ke[1][None, None], 0.4 * kk)[0, 0]
        rg = (en * (rg / max(en, 1e-3) if f < 555.5 else 1.0) * (1 - ke) + a0 * en * ke).clamp(
            0, 1
        )  # upper deck, its rail and the gun stand out of the water; from 556 nothing else does
    o2 = out + (new - out) * rg[..., None]
    if PA["dr"] > 0 and f < 556:
        e, l = drops(f, x6, y6)
        e = e * en * (1 - sh)
        o2 = o2 + (l[..., None] * t3([0.90, 0.97, 1.0]) - o2) * e[..., None]
    paint.last = dict(d=d, q=q, rg=rg, a=a_)
    return o2


if __name__ == "__main__":
    sys.path[:0] = [R_ + "src"]
    sys.path.append((PROJ + "src"))
    dict(measure=measure)[sys.argv[1]]()
