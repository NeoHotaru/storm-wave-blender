"""Foam lines on the water of the second half: where they lie is measured in the clip (a detector for thin bright lines, not a picture of them), kept on the water itself, painted by me.
ridge(g)            how strongly a thin bright line runs through each picture point (0..), drops and patches give nothing
python flines.py show f,f out.jpg [crop] [scale]     detector beside the clip
python flines.py measure f0 f1 step                  -> ref/flines.npz : keys on a grid of 0.25 m on the skin of the water"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, cv2

R_ = PROJ


def bank(sw, sl, n=16):
    K = []
    r = int(3 * sl) + 1
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
    for i in range(n):
        a = np.pi * i / n
        u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        g = np.exp(-0.5 * (u / sl) ** 2) * (1 - (v / sw) ** 2) * np.exp(-0.5 * (v / sw) ** 2)
        g -= g.mean()
        K.append(g / np.abs(g).sum() * 2)
    return K


K1, K2 = bank(1.15, 5.5), bank(1.9, 8.0)


def ridge(g):  # g: brightness, float
    out = []
    for K in (K1, K2):
        r = np.stack([cv2.filter2D(g, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE) for k in K])
        m = r.max(0)
        i = r.argmax(0)
        n = len(K)
        per = np.take_along_axis(r, ((i + n // 2) % n)[None], 0)[0]
        avg = np.clip(r, 0, None).mean(0)
        out.append((np.clip(m - 1.1 * avg - 0.5 * np.clip(per, 0, None), 0, None), i * np.pi / n))
    a, b = out
    w = a[0] >= b[0]
    return np.where(w, a[0], b[0]), np.where(w, a[1], b[1])


def blobs(g, small=True):  # 1 = free, 0 = a drop on the window (round, bright, 3-12 px)
    b = g - cv2.GaussianBlur(g, (0, 0), 7.0)
    m = (cv2.GaussianBlur(g, (0, 0), 0.8) - cv2.GaussianBlur(g, (0, 0), 6.0) > 11).astype(np.uint8)
    n, lb, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    o = np.zeros(g.shape, np.uint8)
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if 10 <= a <= 420 and max(w, h) < 30:
            q = np.argwhere(lb[y : y + h, x : x + w] == j).astype(float)
            c = np.cov(q.T) + np.eye(2) * 0.08
            e = np.sqrt(np.linalg.eigvalsh(c))
            top = float(b[y : y + h, x : x + w].max())
            ring = m[max(y - 9, 0) : y + h + 9, max(x - 12, 0) : x + w + 12].sum() - a
            if (
                (small and e[1] / e[0] < 2.1 and a > 0.55 * 4 * np.pi * e[0] * e[1] * 0.8)
                or (not small and a > 24 and top > 38 and ring < 0.25 * a and e[1] / e[0] < 3.2)
                or small
                and (top > 34 and max(w, h) < 22 and ring < 0.35 * a)
            ):
                o[lb == j] = 1  # round, or a short bright dash standing alone
            if small and top > 30 and max(w, h) < 24 and w > 1.4 * h and ring < 0.35 * a:
                o[max(y - 6, 0) : y + h + 6, max(x - 16, 0) : x + w + 16] = 1
    o = cv2.dilate(o, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return 1 - cv2.GaussianBlur(o.astype(np.float32), (0, 0), 1.5)


def wiper(v):  # 1 = free, 0 = wiper arm in the picture (dark, tall, from the top) and its surroundings
    g = cv2.GaussianBlur(v.max(-1), (0, 0), 1.0)
    m = (g < 66).astype(np.uint8)
    m[:, 592:] = 0
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    w = np.zeros(m.shape, np.uint8)
    for j in range(1, n):
        if st[j][3] > 60 and st[j][1] < 12 and st[j][4] > 500:
            w[lb == j] = 1
    return 1 - cv2.dilate(w, np.ones((25, 31), np.uint8)).astype(np.float32)


# --- place on the skin of the water -------------------------------------------------------------
HS = dict(a=0.25, b=0.25, n=0.10, h=0.25)
SETS = dict(
    h=(90.0, -110.0, 720, 820), a=(10.0, -110.0, 1100, 880), b=(90.0, -110.0, 720, 820), n=(14.0, -26.0, 1280, 680)
)  # grid of the lines (m, label coordinates): x0, y0, nx, ny; a: 0-504, b: 956-1300, n: 0-504 close to the ship, finer
KEYS = dict(h=list(range(804, 897, 4)), a=list(range(0, 533, 4)), b=list(range(960, 1297, 8)), n=list(range(0, 533, 4)))
FN = lambda n: os.environ.get("FLINES", R_ + "ref/flines") + f"_{n}.npz"


class Skin:
    """world place -> coordinates that stay with the water: long waves moved back, drift added (same as wmesh.py)"""

    def __init__(s):
        import torch
        from sea import LongT

        s.t = torch
        s.L = LongT()
        z = np.load((HEAVY + "tex/drift.npz"))
        s.J, s.U, s.x0, s.y0, s.h = z["J"].astype(float), torch.tensor(z["U"], device="cuda"), float(z["x0"]), float(z["y0"]), float(z["h"])
        s.f = None

    def frame(s, f, eye):
        if s.f == f:
            return s
        t = s.t
        s.f = f
        s.o = (np.floor(float(eye[0])) - 10.0, np.floor(float(eye[1])) - 110.0)
        R = s.L.map(*s.o, 200, 220, 1.0, f)
        s.D = R[3:5][None]
        a = float(np.interp(f, s.J, range(len(s.J))))
        i = min(int(a), len(s.J) - 2)
        w = a - i
        s.u = (s.U[i] * (1 - w) + s.U[i + 1] * w)[None]
        return s

    def __call__(s, x, y):  # any shape
        t, G = s.t, s.t.nn.functional.grid_sample
        sh = x.shape
        x, y = x.reshape(-1), y.reshape(-1)
        g = t.stack([((y - s.o[1]) + 0.5) / 220 * 2 - 1, ((x - s.o[0]) + 0.5) / 200 * 2 - 1], -1)[None, None]
        d = G(s.D, g, align_corners=False, padding_mode="border")[0, :, 0]
        x, y = x - d[0], y - d[1]
        g = t.stack([((y - s.y0) / s.h + 0.5) / s.u.shape[3] * 2 - 1, ((x - s.x0) / s.h + 0.5) / s.u.shape[2] * 2 - 1], -1)[None, None]
        q = G(s.u, g, align_corners=False, padding_mode="border")[0, :, 0]
        return (x + q[0]).view(sh), (y + q[1]).view(sh)


def level(a, A, lo=18.0, hi=26.0):  # 1 = the line runs along the horizon of the picture (seconds after the hit: streams on the window run steeply)
    hz = np.arctan2(-float(A[0, 2]), float(A[1, 2]))
    d = np.degrees(np.abs((a - hz + np.pi / 2) % np.pi - np.pi / 2))
    return np.clip((hi - d) / (hi - lo), 0, 1).astype(np.float32)


def measure(n, out, F=None):
    X0, Y0, NX, NY = SETS[n]
    F = F or KEYS[n]
    H_ = HS[n]
    import torch, comp, seacam, final, yuv

    TF = torch.nn.functional
    D = "cuda"
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    S = Skin()
    C, K = [], []
    for f in F:
        r_ = final.runs(f)[-1][0]
        C_, Z, I = comp.load(f"{HEAVY}r1920/{r_}/{f:04d}.exr")
        H, W = Z.shape
        kk = W / 626
        eye, A, Sh, M = seacam.cam(f)
        yy, xx = torch.meshgrid(torch.arange(H, device=D).float(), torch.arange(W, device=D).float(), indexing="ij")
        vx, vy = (xx + 0.5 - 313.0 * kk) / (506.6 * kk), (yy + 0.5 - 180.0 * kk) / (506.6 * kk)
        t3 = lambda v: torch.tensor(np.asarray(v, np.float32), device=D)
        rw = vx[..., None] * t3(A[0]) + vy[..., None] * t3(A[1]) + t3(A[2])
        P = rw * Z[..., None] + t3(eye)
        v0 = rd(f)[:360, :626]
        g = v0.astype(np.float32).mean(-1)
        r, a = ridge(g)
        bl = blobs(g, n in "bh") * (wiper(v0) if n != "h" else 1.0)
        r = r * level(a, A) if n == "h" else r
        # the window is dry in the first half: only single bright caps are taken out there
        sea = ((I - 1).abs() < 0.5) & (Z > 6) & (Z < dict(a=260, b=170, n=54, h=190)[n])
        mp = lambda t, n: TF.max_pool2d(t.float()[None, None], int(n * kk) | 1, 1, int(n * kk) // 2)[0, 0]
        ship = ((I - 2).abs() < 0.5) & (Z > 0.1)
        edge = 1 - torch.maximum(mp(~sea, 5), mp(ship, 13))  # not beside the ship or the crest
        q, qb = [
            TF.interpolate(torch.tensor(v, device=D)[None, None], (H, W), mode="bicubic", align_corners=False)[0, 0].clamp(min=0) for v in (r, bl)
        ]
        lx, ly = S.frame(f, eye)(P[..., 0], P[..., 1])
        m = edge > 0.5
        i, j = ((lx[m] - X0) / H_), ((ly[m] - Y0) / H_)
        ok = (i > 1) & (i < NX - 2) & (j > 1) & (j < NY - 2)
        i, j, v, vb = i[ok], j[ok], q[m][ok], qb[m][ok] ** 2
        N = torch.zeros(2, NX * NY, device=D)
        i0, j0 = i.long(), j.long()
        fi, fj = i - i0, j - j0
        for a_ in (0, 1):
            for b_ in (0, 1):
                w = (fi if a_ else 1 - fi) * (fj if b_ else 1 - fj) * vb
                ix = (i0 + a_) * NY + j0 + b_
                N[0].index_add_(0, ix, v * w)
                N[1].index_add_(0, ix, w)
        N = N.view(1, 2, NX, NY)
        from wsplat import blurk

        B = N
        o = torch.zeros(NX, NY, device=D)
        c = torch.zeros(NX, NY, device=D)
        for sg in ((0.6, 1.4, 3.5) if n == "n" else (0.5, 1.1, 2.2)):
            B = blurk(N, sg)
            w = (B[0, 1] / 0.02).clamp(0, 1) * (1 - c)
            o += w * B[0, 0] / B[0, 1].clamp(min=1e-4)
            c += w  # small gaps closed from close by
        C.append((o * 8).clamp(0, 255).to(torch.uint8).cpu().numpy())
        K.append((c * 255).clamp(0, 255).to(torch.uint8).cpu().numpy())
        print(f, r_, "strong", int((o > 6).sum()), "seen", round(float((c > 0.5).float().mean()), 3), flush=True)
    if os.path.exists(out):
        z = np.load(out)
        kp = [i for i, j in enumerate(z["J"]) if j not in F]
        al = sorted([(int(z["J"][i]), z["C"][i], z["K"][i]) for i in kp] + list(zip(F, C, K)), key=lambda q: q[0])
        F, C, K = [list(v) for v in zip(*al)]  # single keys are put into a table that is there
    np.savez_compressed(out, J=np.array(F), C=np.stack(C), K=np.stack(K), h=H_, x0=X0, y0=Y0)


def solve(fi, fo, coarse=None):  # what still slides between two keys is followed, then each key is joined with its neighbours along that movement
    z = np.load(fi)
    C, K, J = z["C"].astype(np.float32) / 8, z["K"].astype(np.float32) / 255, z["J"]
    n, NX, NY = C.shape
    X0, Y0, H_ = float(z["x0"]), float(z["y0"]), float(z["h"])
    fine = H_ < 0.2
    zc = {k: v for k, v in np.load(coarse).items()} if coarse else None
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchSize(12)
    dis.setPatchStride(4)
    G = lambda a, q: cv2.GaussianBlur(a.astype(np.float32), (0, 0), q)
    gx, gy = np.meshgrid(np.arange(NY, dtype=np.float32), np.arange(NX, dtype=np.float32))
    W = lambda a, F, t: cv2.remap(a.astype(np.float32), gx + t * F[..., 0], gy + t * F[..., 1], cv2.INTER_LINEAR)
    pic = lambda k: np.clip(G(C[k], 1.3) * 22, 0, 255).astype(np.uint8)
    Fl = []
    for k in range(n - 1):
        kk = np.minimum(K[k], K[k + 1])
        f0 = np.zeros((NX, NY, 2), np.float32)
        if zc is not None:
            hc = float(zc["h"]) * 2
            q_ = zc["F"][int(np.where(zc["J"] == J[k])[0][0])].astype(np.float32)
            f0 = cv2.remap(
                q_, ((gy * 0 + gx) * H_ + Y0 - float(zc["y0"])) / hc - 0.25, (gy * H_ + X0 - float(zc["x0"])) / hc - 0.25, cv2.INTER_LINEAR
            ) * (
                float(zc["h"]) / H_
            )  # the finer grid starts from what the coarse one found
        a, b = pic(k), pic(k + 1)
        b = W(b, f0, 1.0).clip(0, 255).astype(np.uint8)
        f = dis.calc(a, b, None)
        back = dis.calc(b, a, None)
        e = np.abs(f + np.stack([W(back[..., j], f, 1.0) for j in (0, 1)], -1)).max(-1)
        w = kk * (e < 1.5) * (np.abs(f).max(-1) < 9) * np.clip(G(np.abs(cv2.Laplacian(G(C[k], 1.0), cv2.CV_32F)), 2.0) * 2.0, 0, 1) + 1e-6
        F = np.zeros_like(f)
        c = np.zeros((NX, NY), np.float32)
        for sg, th in (((7.0, 0.10), (18.0, 0.04), (60.0, 0.008)) if fine else ((5.0, 0.10), (12.0, 0.04), (30.0, 0.008))):
            g = G(w, sg)
            q = np.clip(g / th, 0, 1) * (1 - c)
            F += q[..., None] * np.stack([G(f[..., j] * w, sg) / g for j in (0, 1)], -1)
            c += q
        F = F + f0
        Fl.append(F)
        d0 = np.abs(G(C[k], 1.0) - G(C[k + 1], 1.0))
        d1 = np.abs(G(C[k], 1.0) - W(G(C[k + 1], 1.0), F, 1.0))
        m = (kk > 0.5) & (G(C[k], 1.0) > 3)
        print(
            J[k],
            "moves m",
            np.round(np.percentile(np.hypot(F[..., 0], F[..., 1])[m] * H_, [50, 90]), 2) if m.any() else "-",
            "difference before / after",
            round(float(d0[m].mean()), 2),
            round(float(d1[m].mean()), 2),
            flush=True,
        )
    O, KO = [], []
    for k in range(n):
        N, D_ = C[k] * K[k] * 2, K[k] * 2
        if k:
            a, b = W(C[k - 1] * K[k - 1], Fl[k - 1], -1.0), W(K[k - 1], Fl[k - 1], -1.0)
            N, D_ = N + a, D_ + b
        if k < n - 1:
            a, b = W(C[k + 1] * K[k + 1], Fl[k], 1.0), W(K[k + 1], Fl[k], 1.0)
            N, D_ = N + a, D_ + b
        r = N / np.maximum(D_, 0.05)
        mx = G(cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5) if fine else (7, 7))), 0.8 if fine else 1.0)
        t = np.clip((r / np.maximum(mx, 0.5) - (0.55 if fine else 0.42)) / (0.36 if fine else 0.42), 0, 1)
        r = r * t * t * (3 - 2 * t)
        O.append(np.clip(r * 8, 0, 255).astype(np.uint8))
        KO.append(np.clip(D_ / 1.6 * 255, 0, 255).astype(np.uint8))  # lines thin again
    np.savez_compressed(
        fo,
        J=J,
        C=np.stack(O),
        K=np.stack(KO),
        F=np.stack([cv2.resize(q, (NY // 2, NX // 2), interpolation=cv2.INTER_AREA) for q in Fl]).astype(np.float16),
        h=H_,
        x0=X0,
        y0=Y0,
    )


_p = {}
P_ = {
    k: float(os.environ.get("FL_" + k, v)) for k, v in dict(gain=0.074, th=0.42, wd=0.80, hi=0.74, kill=0.75, veil=0.22, bead=3.6, amp=0.80).items()
}  # bead: size of a lump in points of the clip
E_ = {k: float(os.environ.get("FE_" + k, v)) for k, v in dict(gain=1.10, amp=0.55, veil=2.0, kill=0.55).items()}  # the first half against the second


def sample(q, f, lx, ly):  # one set of keys at the frame: strength and how well it is known
    import torch

    TF = torch.nn.functional
    if "set_" + q not in _p:
        z = np.load(FN(q))
        _p["set_" + q] = dict(z={k: z[k] for k in z.files}, k=None)
    c = _p["set_" + q]
    z = c["z"]
    h = float(z["h"])
    J = z["J"]
    NX, NY = z["C"].shape[1:]
    k = int(np.clip(np.searchsorted(J, f, side="right") - 1, 0, len(J) - 2))
    u = float(np.clip((f - J[k]) / (J[k + 1] - J[k]), 0, 1))
    if c["k"] != k:
        t = lambda v: torch.tensor(v.astype(np.float32), device="cuda")
        c.update(
            k=k,
            m=torch.stack([t(z["C"][k]) / 8, t(z["K"][k]) / 255, t(z["C"][k + 1]) / 8, t(z["K"][k + 1]) / 255])[None],
            F=t(z["F"][k]).permute(2, 0, 1)[None],
        )
    i, j = (lx - float(z["x0"])) / h, (ly - float(z["y0"])) / h
    g = lambda i, j: torch.stack([(j + 0.5) / NY * 2 - 1, (i + 0.5) / NX * 2 - 1], -1)[None]
    S = lambda m, i, j: TF.grid_sample(m, g(i, j), align_corners=False)[0]
    F = S(c["F"], i, j)
    a = S(c["m"][:, :2], i - u * F[1], j - u * F[0])
    b = S(c["m"][:, 2:], i + (1 - u) * F[1], j + (1 - u) * F[0])
    w0, w1 = a[1] * (1 - u), b[1] * u
    return (a[0] * w0 + b[0] * w1) / (w0 + w1).clamp(min=0.05), (w0 + w1).clamp(0, 1)


def lines(f, P, eye):  # strength of the line under every picture point, how well it is known, place on the skin
    import torch

    if "S" not in _p:
        _p["S"] = Skin()
    lx, ly = _p["S"].frame(f, eye)(P[..., 0], P[..., 1])
    r, kn = sample("a" if f < 600 else "h" if f < 925 else "b", f, lx, ly)
    if f < 535 and os.path.exists(FN("n")):  # close to the ship the finer grid takes over
        import sealook as SL

        d = torch.linalg.norm(P - torch.tensor(np.asarray(eye, np.float32), device=P.device), dim=-1)
        rn, k2 = sample("n", f, lx, ly)
        w = (1 - SL.sm((d - 34.0) / 14.0)) * SL.sm(k2 / 0.5)
        r = r * (1 - w) + rn * N_["ng"] * w
        kn = kn * (1 - w) + k2 * w
    return r, kn, lx, ly


N_ = dict(
    ng=1.25,
    thin=0.57,
    web=6.0,
    thr=0.62,
    mix=0.92,
    amp=1.3,
    th=0.36,
    hi=1.0,
    big=0.85,
    tap=0.70,
    var=0.34,
    cr=0.68,
    cs=1.55,
    cd=0.65,
    cb=1.5,
    ct=1.25,
)
N_.update(
    {k: float(v) for k, v in (q.split(":") for q in os.environ.get("FLN", "").split(",") if q)}
)  # close by in the first half: width of the lines, size of the web in points of the clip, thickness of its threads, share against the lumps
FLR = (
    [0, 520, 534, 794, 806, 888, 900, 948, 990],
    [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
)  # strength over the film: from the hit until the second wave spray and streams hide the water


def bead(u, v):  # small lumps of white water, 1/70 ... 1/24 of the period
    import torch

    TF = torch.nn.functional
    if "b" not in _p:
        g = torch.Generator(device="cuda").manual_seed(77)
        q = torch.fft.fftfreq(512, 1 / 512, device="cuda")
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        n = torch.fft.ifft2(torch.fft.fft2(torch.randn(512, 512, generator=g, device="cuda")) * ((r > 24) & (r < 70)).float()).real
        _p["b"] = TF.pad((n / n.std())[None, None], (1, 1, 1, 1), mode="circular")
    return TF.grid_sample(
        _p["b"],
        torch.stack([((u - torch.floor(u)) * 512 + 1.5) / 514 * 2 - 1, ((v - torch.floor(v)) * 512 + 1.5) / 514 * 2 - 1], -1)[None],
        align_corners=False,
    )[0, 0]


def paint(out, sea, w, Zs, P, eye, f, kk, col):
    """my own white threads where the clip has them; returns the picture and 0..1 = how much of the loose dots goes away there"""
    en = float(np.interp(f, *FLR))
    if en <= 0:
        return out, None
    import torch, sealook as SL

    TF = torch.nn.functional
    sm = SL.sm
    r, kn, lx, ly = lines(f, P, eye)
    early = f < 600
    hit = 600 < f < 925
    ez = sm((Zs - 26.0) / 34.0) if early else None
    q_ = lambda n: P_[n] * (1 + (E_[n] - 1) * ez) if early else P_[n]
    # first half: smooth threads far away, lace of dots close by
    w3 = SL.mblur(w[..., None].expand(*w.shape, 3), sea.float()[..., None], 3.0 * kk)[..., 0]
    far = 170.0 if early or hit else 115.0
    rg = sm((Zs - 9.0) / 9.0) * (1 - sm((Zs - far) / 50.0)) * sea
    solid = 1 - sm((w3 - 0.45) / 0.25)
    n_ = int(2.2 * kk) * 2 + 1
    mx = SL.wsplat.blurk(TF.max_pool2d(r[None, None], n_, 1, n_ // 2), 0.8 * kk)[0, 0]
    r = r * sm((r / mx.clamp(min=0.4) - (N_["thin"] + (0.62 - N_["thin"]) * ez if early else 0.45)) / 0.36)
    L = (r * q_("gain")).clamp(min=0) ** 0.85 * kn * solid
    if early:
        Lb = SL.wsplat.blurk(L[None, None], 4.5 * kk)[0, 0]
        tp = sm((Lb / (L + 0.12) - 0.07) / 0.17)
        L = L * (1 - N_["tap"] * (1 - ez) * (1 - tp))  # lines run out thin at their ends
    dv = torch.zeros_like(lx)
    dv[1:] = torch.sqrt((lx[1:] - lx[:-1]) ** 2 + (ly[1:] - ly[:-1]) ** 2) * kk
    dv = SL.wsplat.blurk(dv.clamp(max=4.0)[None, None], 2.0 * kk)[0, 0]
    bk = (1.25 - dv / 1.1).clamp(0.10, 1.0)  # m on the water per picture point of the clip, downwards: far out the lumps run into one thread
    lv = torch.log2((P_["bead"] * Zs / 506.6 / 0.10).clamp(min=1.0, max=30.0))
    l0 = torch.floor(lv)
    u = sm(lv - l0)
    T = 4.5 * 2.0**l0
    b = bead(lx / T + 0.37 * l0, ly / T + 0.21 * l0) * (1 - u) + bead(lx / (2 * T) + 0.37 * (l0 + 1), ly / (2 * T) + 0.21 * (l0 + 1)) * u
    b = b / torch.sqrt((1 - u) ** 2 + u**2)
    c4 = 4.0 * 2.0**l0
    b2 = bead(lx / (c4 * 2.6) + 0.5, ly / (c4 * 1.7) + 0.13 * l0) * (1 - u) + bead(lx / (c4 * 5.2) + 0.5, ly / (c4 * 3.4) + 0.13 * (l0 + 1)) * u
    b = 0.75 * b + 0.62 * b2
    if early:  # close by: a web of thin threads (where the noise passes zero), not round lumps
        lw = torch.log2((N_["web"] * Zs / 506.6 / 0.10).clamp(min=1.0, max=30.0))
        lk = torch.floor(lw)
        u4 = sm(lw - lk)
        Tw = 4.5 * 2.0**lk
        wx, wy = lx + 0.10 * bead(lx / 9.0, ly / 9.0 + 0.3), ly + 0.10 * bead(lx / 9.0 + 0.5, ly / 9.0)
        web = lambda a1, b1: 1.0 - (bead(a1, b1).abs() / N_["thr"]).clamp(max=2.0)
        wb = web(wx / Tw + 0.37 * lk, wy / Tw + 0.21 * lk) * (1 - u4) + web(wx / (2 * Tw) + 0.37 * (lk + 1), wy / (2 * Tw) + 0.21 * (lk + 1)) * u4
        w2_ = lambda e_: web(wx / (2.7 * e_ * Tw) + 0.11, wy / (2.7 * e_ * Tw) + 0.73)
        wb = 0.62 * wb + N_["big"] * (w2_(1.0) * (1 - u4) + w2_(2.0) * u4 - 0.15)
        b = b * ez + (1 - ez) * (N_["mix"] * wb + (1 - N_["mix"]) * b)
    n1 = SL.tx(lx / 95.0 + 0.2, ly / 60.0) * 0.30 + bead(lx / 150.0, ly / 90.0 + 0.4) * 0.28
    L = L * (1 + n1 * (0.6 if early else 1.0)).clamp(0.25, 1.9)  # lumps of two sizes, thicker and thinner stretches along a line
    nr = (1 - ez) if early else 0.0
    amp_ = q_("amp") * (1 - nr) + N_["amp"] * nr
    amp_ = amp_ * (0.40 if hit else 1.0)
    th_ = P_["th"] * (1 - nr) + N_["th"] * nr
    hi_ = P_["hi"] * (1 - nr) + N_["hi"] * nr
    a = sm((L * (1 + amp_ * b * bk) - th_) / P_["wd"]) * hi_
    veil = q_("veil") * sm(L / 1.1)
    a = (a + veil * (1 - a)) * rg * en
    if early:
        col = col * (
            1 + (1 - ez)[..., None] * (torch.tensor([0.95, 1.015, 1.06], device=col.device) - 1)
        )  # close by the threads are as cool as in the clip
    if early:
        v_ = bead(lx / 34.0 + 0.3, ly / 34.0) * 0.6 + bead(lx / 13.0, ly / 13.0 + 0.6) * 0.6
        a = a * (1 - nr * N_["var"] * (1 - v_).clamp(0, 2.0))  # brighter and duller stretches along a thread
    if (
        early and 466 < f < 532
    ):  # face of the giant wave: loose crumbs of foam beside the threads, one or two points large, dense where the thread is strong
        dn = (SL.wsplat.blurk(L[None, None], N_["cb"] * kk)[0, 0] / N_["cd"]).clamp(0, 1)

        def dots(size, sh):  # noise of one grain size, fixed to the skin of the water
            lc = torch.log2((size * Zs / 506.6 / 0.10).clamp(min=1.0, max=30.0))
            k0 = torch.floor(lc)
            uc = sm(lc - k0)
            Tc = 4.5 * 2.0**k0
            ux, uy = lx + 0.05 * bead(lx / 6.0 + sh, ly / 6.0), ly + 0.05 * bead(lx / 6.0 + sh, ly / 6.0 + 0.5)
            return (bead(ux / Tc + sh, uy / Tc + 0.37 * k0) * (1 - uc) + bead(ux / (2 * Tc) + sh, uy / (2 * Tc) + 0.37 * (k0 + 1)) * uc) / torch.sqrt(
                (1 - uc) ** 2 + uc**2
            )

        b1, b2_ = dots(N_["cs"], 0.71), dots(2.3 * N_["cs"], 0.23)
        lump = 0.72 * b1 + 0.66 * b2_
        cr = sm((lump - (N_["ct"] - 1.35 * dn)) / 0.75) * sm(dn / 0.22)
        cr = cr * (0.72 + 0.28 * sm((b2_ + 0.6) / 1.6))
        wet = SL.wsplat.blurk(cr[None, None], 1.5 * kk)[0, 0]
        cr = torch.maximum(cr, 0.55 * wet) * float(np.interp(f, [466, 486, 520, 532], [0, 1, 1, 0])) * (1 - 0.6 * ez) * rg * en
        a = 1 - (1 - a) * (1 - N_["cr"] * cr)
    out = out + (col - out).clamp(min=0) * a[..., None]
    paint.known = rg * en * kn.clamp(0, 1)
    return out, q_("kill") * paint.known * (1 - sm((w3 - (0.10 if early else 0.30)) / (0.18 if early else 0.30)))


if __name__ == "__main__" and sys.argv[1] == "solve":
    solve(*sys.argv[2:5])
if __name__ == "__main__" and sys.argv[1] == "measure":
    sys.path.insert(0, R_ + "src")
    sys.path.append((PROJ + "src"))
    measure(sys.argv[2], sys.argv[3], [int(q) for q in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
if __name__ == "__main__" and sys.argv[1] == "show":
    sys.path.append((PROJ + "src"))
    import yuv

    c = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 0, 626, 360]
    sc = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
    O = []
    rd = yuv.Reader(R_ + "ref/orig.mp4")
    for f in sorted(map(int, sys.argv[2].split(","))):
        v = rd(f)[:360, :626]
        g = v.astype(np.float32).mean(-1)
        r, a = ridge(g)
        r = r * blobs(g)
        print(f, "ridge percentiles", np.percentile(r, [50, 80, 90, 95, 98, 99.5]).round(1))
        q = np.clip(r * 12, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
        O.append(np.hstack([cv2.resize(x[c[1] : c[3], c[0] : c[2]], None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC) for x in (v, q)]))
    cv2.imwrite(sys.argv[3], np.vstack(O), [1, 90])
