"""The great wave's white water as a lit volume: the sheet thrown up by the bow (hood_fit.py: times and speeds measured on the original), jets through the openings of the bulwark, and the simulated spray of the frame (w_####.npz), all put into one grid,
lit by the sky through the cloud, looked through pixel by pixel. layers(z, f, eye, A, W, H, Z) -> [(optical thickness, colour, None, distance)] far -> near. Used for frames 517-571.
"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json, numpy as np, torch, torch.nn.functional as TF, sys

sys.path.insert(0, (PROJ + "src"))
import seacam, hood_fit as hf
from scipy.interpolate import PchipInterpolator

D = "cuda"
FPS = 29.921
tt = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
H = json.load(open((PROJ + "ref/hood.json")))
C = dict(h=0.12, n=2200000, sl=0.30, dens=1.0, thick=0.34, sq=float(os.environ.get("SQ", ".35")))
UF = np.linspace(-1, 1, 201)


def _sm(k):
    from scipy.ndimage import gaussian_filter1d as g

    return g(PchipInterpolator(H["u"], H[k])(UF), 9, mode="nearest")


PAR = {k: tt(_sm(k)) for k in hf.NAMES}
TG = np.arange(515, 575, 0.1)
_s = [hf.shipv(t) for t in TG]
SS, SM, SV, SW = [tt(np.stack([q[i] for q in _s])) for i in range(4)]
_p, _n = hf.rim(UF)
RP, RN = tt(_p), tt(_n)
G0 = tt(seacam.G)


def at(T, x, x0, dx):
    a = ((x - x0) / dx).clamp(0, len(T) - 1.001)
    i = a.long()
    w = a - i
    w = w.view(-1, *[1] * (T.ndim - 1))
    return T[i] * (1 - w) + T[i + 1] * w


class Noise:
    def __init__(s, N=512, l0=3, p=1.6, seed=1):
        g = torch.Generator(device=D).manual_seed(seed)
        q = torch.fft.fftfreq(N, 1 / N, device=D)
        r = torch.sqrt(q[:, None] ** 2 + q[None] ** 2)
        a = torch.where(r >= l0, r.clamp(min=1) ** -p, 0 * r)
        t = torch.fft.ifft2(torch.fft.fft2(torch.randn(N, N, generator=g, device=D)) * a).real
        s.T = TF.pad((t / t.std())[None, None], (1, 1, 1, 1), mode="circular")
        s.N = N

    def __call__(s, u, v):
        q = [((a - torch.floor(a)) * s.N + 1.5) / (s.N + 2) * 2 - 1 for a in (u, v)]
        return TF.grid_sample(s.T, torch.stack(q, -1)[None, None], mode="bilinear", align_corners=False)[0, 0, 0]


class Noise3:  # periodic field of three components, for torn and rounded shapes
    def __init__(s, N=64, l0=2, p=1.9, seed=4):
        g = torch.Generator(device=D).manual_seed(seed)
        q = torch.fft.fftfreq(N, 1 / N, device=D)
        r = torch.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None] ** 2)
        a = torch.where(r >= l0, r.clamp(min=1) ** -p, 0 * r)
        t = torch.fft.ifftn(torch.fft.fftn(torch.randn(3, N, N, N, generator=g, device=D), dim=(1, 2, 3)) * a, dim=(1, 2, 3)).real
        s.T = TF.pad((t / t.std())[None], (1, 1, 1, 1, 1, 1), mode="circular")
        s.N = N

    def __call__(s, X, L):
        q = X / L
        q = ((q - torch.floor(q)) * s.N + 1.5) / (s.N + 2) * 2 - 1
        return TF.grid_sample(s.T, q[None, None, None], mode="bilinear", align_corners=False)[0, :, 0, 0].T


ARCHED = os.environ.get("ARCHED", "1") == "1"
OVER = os.environ.get("OVER", "1") == "1"
_k = {}


def noises():
    if not _k:
        _k["a"], _k["b"], _k["c"] = Noise(512, 3, 1.7, 1), Noise(512, 6, 1.35, 2), Noise(512, 3, 1.5, 3)
        g = torch.Generator(device=D).manual_seed(5)
        _k["3"] = Noise3()
        _k["r"] = torch.rand(C["n"], 4, generator=g, device=D)
        _k["g"] = torch.randn(C["n"], 4, generator=g, device=D)
    return _k


def fly(X, V, dt, tau):
    W = torch.tensor([H["wind"], 0.0, 0.0], device=D)
    tau = tau[:, None]
    W = W[None] - torch.tensor([0, 0, 9.81], device=D)[None] * tau
    e = torch.exp(-dt[:, None] / tau)
    return X + W * dt[:, None] + tau * (V - W) * (1 - e), W + (V - W) * e


def launch(p, v, t):  # ship axes at frame t -> world place and speed
    S, M, dS, dM = [at(q, t, TG[0], 0.1) for q in (SS, SM, SV, SW)]
    q = (p - G0)[:, :, None]
    return S + (M @ q)[..., 0], dS + (dM @ q)[..., 0] + (M @ v[:, :, None])[..., 0]


CUR = lambda f: float(np.interp(f, [525, 530, 541, 550], [0.0, 0.9, 0.9, 0.0]))  # the middle of the sheet is a closed curtain


def hood(f):  # parcels of the sheet: place, speed, weight, share of clear water, age
    k = noises()
    r, g = k["r"], k["g"]
    n = int(C["n"] * 0.82)
    r, g = r[:n], g[:n]
    u = r[:, 0] * 2 - 1
    s = r[:, 1]
    P = {q: at(PAR[q], u, -1.0, 0.01) for q in PAR}
    t = P["t0"] - 0.8 + (P["t1"] - P["t0"]) * s
    ag = ((f - t) / FPS).clamp(min=0)
    young = torch.exp(-((ag / 0.13) ** 2))
    ok = t < f - 0.02
    L = u * 12.0
    q = s * 5.0
    a1, a2, a3 = k["a"](L / 14.0 + 0.1, q / 9.0), k["b"](L / 9.0 + 0.4, q / 14.0), k["c"](L / 6.0 + 0.7, q / 3.0)
    mixv = lambda n_: P[n_ + "0"] * (1 - s**0.8) + P[n_ + "1"] * s**0.8
    vz = mixv("z") * (1 + 0.085 * a1 + 0.03 * a2 + 0.025 * g[:, 0])
    vo = mixv("o") * (1 + 0.13 * a2 + 0.05 * g[:, 1]) + 0.5 * a1
    vx = mixv("x") + 0.5 * a3
    p, nn = at(RP, u, -1.0, 0.01), at(RN, u, -1.0, 0.01)
    v = nn * vo[:, None]
    v = v + torch.stack([vx, 0.25 * a2, vz], 1)
    th = C["thick"] * (1.2 - 0.7 * s) * (1 - 0.55 * young)
    X, V = launch(p + nn * (g[:, 2] * th + 0.1)[:, None] + torch.stack([0 * u, 0 * u, 0.10 * g[:, 3]], 1), v, t)
    dt = ag - 0.075 * (1 - torch.exp(-ag / 0.10)) * torch.exp(-ag / 0.35)
    X, V = fly(X, V, dt, H["tau"] * (1 + 0.10 * a3))
    age = dt
    X = X + (g[:, :3] * (0.05 + 0.30 * age.clamp(max=1.2) ** 0.9)[:, None]) + torch.stack([a1, a2, a3], 1) * (0.22 * age)[:, None]
    Q = X - torch.tensor([H["wind"] * f / FPS, 0.0, 0.0], device=D)
    sq = torch.tensor([1.0, 1.0, C["sq"]], device=D)
    X = (
        X
        + k["3"](Q * sq, 9.0) * (0.05 + 0.55 * age)[:, None]
        + k["3"](Q * sq + 3.3, 3.2) * (0.03 + 0.22 * age)[:, None] * torch.tensor([1.0, 1.0, 0.5], device=D)
    )
    st = k["b"](L / 5.5 + 0.2, q / 60.0 + 0.1 * a1)
    s2 = k["b"](L / 2.1 + 0.6, q / 34.0 + 0.13 * a1)
    w = (
        (1.25 - 0.85 * s**1.5)
        * (1.0 + (2.6 + 2.4 * young) * torch.exp(-((u / 0.42) ** 2)))
        * (1 + CUR(f) * torch.exp(-((u / 0.62) ** 4)))
        * torch.exp((0.62 * st + 0.50 * s2) * (0.55 + 0.45 * torch.exp(-age / 0.5)) - 0.3)
        * torch.exp(0.50 * a2 + 0.38 * a3 - 0.15)
    )
    w = w * torch.sigmoid((1.0 + 1.1 * a2 + 0.9 * a3 - 3.0 * (s - 0.55).clamp(min=0) - 1.0 * age) * 2.6 + 1.2)
    clear = ((s - 0.30) / 0.55).clamp(0, 1) * torch.exp(-age / 0.75) * (1 - 0.35 * torch.sigmoid(2 * a3))
    clear = clear * torch.sigmoid(-(a1 - 1.6) * 3)
    S_, M_, _, _ = hf.shipv(f)
    zq = ((X - tt(S_)) @ tt(M_) + G0)[:, 2]
    low = torch.sigmoid(
        (float(np.interp(f, [526, 530, 534, 538, 543, 550], [0.9, 1.6, 2.9, 4.2, 5.0, 5.4])) + 0.5 * a1 + 0.3 * a3 - zq) / 0.45
    ) * float(np.interp(f, [524, 530, 546, 556], [0.3, 1.0, 1.0, 0.2]))
    clear = torch.maximum(clear, low)  # under the arch: green water, not foam
    return X[ok], V[ok], (w * ok)[ok], clear[ok], age[ok], (1 - low)[ok]


JETS = [  # place on the ship, direction and speed, spread, first and last frame, weight: water that shoots through the openings of the bulwark
    ((22.6, 1.55, 0.30), (-3.0, 0.8, 5.1), 0.11, 522.6, 530.5, 1.3),
    ((22.4, -1.75, 0.30), (-2.6, -0.7, 6.0), 0.10, 522.6, 531.5, 1.3),
    ((20.6, 2.45, 0.25), (-3.2, 0.2, 2.9), 0.14, 524.5, 533.0, 0.55),
    ((20.0, -2.75, 0.25), (-3.0, -0.2, 3.4), 0.14, 525.0, 534.0, 0.55),
    ((18.0, -3.3, 0.25), (-2.7, 0.2, 3.0), 0.16, 527.0, 536.0, 0.40),
    ((18.6, 3.05, 0.25), (-2.6, -0.1, 2.6), 0.16, 527.5, 536.0, 0.30),
]


class Fake(dict):  # single drops around the sheet in the form in which the spray files hold them
    files = ("da", "dk", "dp")


def fringe(f, n=90000):
    k = noises()
    X, V, w, c, age, _ = hood(f)
    m = len(X)
    if m < 1000:
        return None
    i = (
        torch.randperm(m, generator=torch.Generator(device=D).manual_seed(77), device=D)[:n]
        if False
        else torch.arange(0, m, max(m // n, 1), device=D)[:n]
    )
    g = k["g"][: len(i)]
    a = age[i]
    X = X[i] + g[:, :3] * (0.10 + 0.62 * a)[:, None] + V[i] * (0.030 * g[:, 3:] * (0.3 + a[:, None]))
    lo = X.amin(0) - 0.01
    L = (X.amax(0) - lo).clamp(min=0.1) + 0.01
    np_ = lambda t: t.cpu().numpy()
    return Fake(
        L=np_(L),
        o=np_(lo),
        dp=(np_((X - lo) / L) * 65535).astype(np.uint16),
        dv=np_(V[i] / 0.2).astype(np.int16),
        dr=(np_(0.0042 * torch.exp(0.55 * g[:, 1])).clip(0.0012, 0.012) / 0.0002).astype(np.uint8),
        da=(np_(a) / 0.03).astype(np.uint8),
        di=np_(i),
        dk=np.zeros(len(i), np.uint8),
        mp=np.zeros((0, 3), np.uint16),
        mr=np.zeros(0, np.float32),
        ma=np.zeros(0, np.float32),
        f=np.float32(f),
    )


def jets(f):
    k = noises()
    n0 = int(C["n"] * 0.82)
    m = (C["n"] - n0) // len(JETS)
    O = []
    for i, (p, v, sp, a, b, wt) in enumerate(JETS):
        if f <= a:
            continue
        r, g = k["r"][n0 + i * m : n0 + (i + 1) * m], k["g"][n0 + i * m : n0 + (i + 1) * m]
        t = a + (b - a) * r[:, 0]
        ok = t < f - 0.02
        fl = k["a"](r[:, 0] * 1.7 + i * 0.37, 0 * t + 0.3)
        f2 = k["b"](g[:, 0] * 0.16 + 0.5, r[:, 0] * 2.3 + i * 0.21)
        vv = tt(v)[None] * (1 + 0.16 * fl + 0.10 * f2 + 0.06 * g[:, 3])[:, None]
        sz = float(np.linalg.norm(v)) * sp
        vv = vv + g[:, :3] * sz * (0.75 + 0.35 * f2)[:, None] * torch.tensor([0.8, 1.0, 0.55], device=D)
        X, V = launch(tt(p)[None] + g[:, 1:4] * 0.16, vv, t)
        dt = ((f - t) / FPS).clamp(min=0)
        X, V = fly(X, V, dt, 0 * dt + 0.95)
        X = X + g[:, [2, 0, 1]] * (0.10 + 0.42 * dt**0.9)[:, None]
        Q = X - torch.tensor([-4.0 * f / FPS, 0.0, 3.0 * f / FPS], device=D) + 5.0 * i
        X = X + k["3"](Q, 4.5) * (0.12 + 0.85 * dt)[:, None] + k["3"](Q + 1.7, 1.6) * (0.10 + 0.38 * dt)[:, None]
        w = (
            wt
            * float(np.interp(f, [534, 542, 547], [1.0, 0.30, 0.06]))
            * torch.exp(-((dt / 0.55) ** 2))
            * torch.exp(0.75 * f2 + 0.5 * fl)
            * torch.sin(np.pi * r[:, 0].clamp(0.04, 0.96))
            * ok
            * 0.55
            * (0.82 * len(JETS) * 0.18)
        )
        O.append((X[ok], V[ok], w[ok], 0.25 * torch.exp(-dt / 0.25)[ok], dt[ok]))
    return [torch.cat([o[j] for o in O]) for j in range(5)] if O else None


def spray(z, f):  # simulated clumps of the frame, drawn as several parts each
    L = z["L"].astype(float)
    o = z["o"].astype(float)
    if "da" not in z.files or len(z["dp"]) == 0:
        return None
    P = tt(z["dp"].astype(np.float64) / 65535 * L + o)
    V = tt(z["dv"].astype(np.float32) * 0.2)
    r = tt(z["dr"].astype(np.float32) * 0.0002)
    age = tt(z["da"].astype(np.float32) * 0.03)
    a = 24 * np.pi * r**2 * torch.exp(-((age / 3.2) ** 2))
    k = noises()
    q = 6
    g = k["g"][: len(P) * q // 2 * 2].view(-1, 4) if len(P) * q <= C["n"] else torch.randn(len(P) * q, 4, device=D)
    g = g[: len(P) * q]
    rep = lambda t: t.repeat_interleave(q, 0)
    sp = 0.10 + 0.22 * age.clamp(max=3.0) ** 0.8
    X = rep(P) + g[:, :3] * rep(sp)[:, None]
    return X, rep(V), rep(a) / q, 0 * rep(a), rep(age)


def grid(parts, eye, A, f):  # density (1/m), density x clear water; box in front of the phone
    h = C["h"]
    lo = np.array([eye[0] - 1.0, eye[1] - 17.0, eye[2] - 14.0])
    n = [int(q / h) for q in (36.0, 34.0, 27.0)]
    g = torch.zeros(3, n[0] * n[1] * n[2], device=D)
    lo_ = tt(lo)
    for X, w, c, fl in parts:
        q = (X - lo_) / h - 0.5
        i = torch.floor(q).long()
        fr = q - i
        ok = ((i >= 0) & (i < torch.tensor(n, device=D) - 1)).all(1)
        i, fr, w_, c_, f_ = i[ok], fr[ok], w[ok], c[ok], fl[ok]
        for a in range(8):
            o = torch.tensor([a & 1, (a >> 1) & 1, (a >> 2) & 1], device=D)
            wt = torch.where(o > 0, fr, 1 - fr).prod(1) * w_
            j = i + o
            j = (j[:, 0] * n[1] + j[:, 1]) * n[2] + j[:, 2]
            g[0].index_add_(0, j, wt)
            g[1].index_add_(0, j, wt * c_)
            g[2].index_add_(0, j, wt * f_)
    g = g.view(1, 3, *n) / h**3
    k = torch.tensor([0.25, 0.5, 0.25], device=D)
    for ax in range(3):
        sh = [1, 1, 1, 1, 1]
        sh[2 + ax] = 3
        pd = [0] * 6
        pd[2 * (2 - ax)] = pd[2 * (2 - ax) + 1] = 1
        g = TF.conv3d(TF.pad(g, pd), k.view(sh).expand(3, 1, *[3 if i == ax else 1 for i in range(3)]), groups=3)
    return g[0], lo_, h, n


def light(d, h, sig):  # share of the sky that reaches every place through the cloud, nine directions
    nz = d.shape[2]
    out = torch.zeros_like(d)
    for dx, dy, wt in (
        (0, 0, 0.20),
        (1, 0, 0.13),
        (-1, 0, 0.13),
        (0, 1, 0.13),
        (0, -1, 0.13),
        (1, 1, 0.07),
        (-1, 1, 0.07),
        (1, -1, 0.07),
        (-1, -1, 0.07),
    ):
        ln = h * float(np.sqrt(1 + dx * dx + dy * dy))
        acc = torch.zeros(d.shape[:2], device=D)
        for k in range(nz - 1, -1, -1):
            t = d[:, :, k] * ln * sig
            out[:, :, k] += wt * torch.exp(-(acc + 0.5 * t))
            acc = acc + t
            acc = TF.pad(acc[None, None], (1, 1, 1, 1))[0, 0, 1 - dx : 1 - dx + d.shape[0], 1 - dy : 1 - dy + d.shape[1]] if dx or dy else acc
    return out


WHITE, SHADE, TEAL, DEEP = [torch.tensor(q, device=D) for q in ([0.89, 0.925, 0.925], [0.30, 0.36, 0.385], [0.27, 0.62, 0.64], [0.040, 0.150, 0.172])]
EDG = np.geomspace(0.45, 110, 27)


def port(f, W, Hh):  # on the port side the splash with the measured outline is drawn (plume.py): the simulated cloud stays away from there
    on = float(np.interp(f, [527, 531, 545, 549], [0.0, 0.98, 0.98, 0.0]))
    if on <= 0:
        return 1.0
    import plume

    kk = W / 626
    yy, xx = torch.meshgrid((torch.arange(Hh, device=D).float() + 0.5) / kk, (torch.arange(W, device=D).float() + 0.5) / kk, indexing="ij")
    n = noises()["a"]
    w = n((xx / 300.0).flatten(), (yy / 300.0 - 0.01 * f).flatten()).view(Hh, W)
    return 1 - on * torch.sigmoid(
        (float(np.interp(f, [527, 531, 534, 537, 541, 546], [238.0, 232.0, 226.0, 214.0, 200.0, 176.0])) + 7.0 * w - xx) / 6.0
    )


def layers(z, f, eye, A, W, Hh, Z, hd=1.0, sm=1.0, **k):
    P = []
    hp = hood(f)
    jp = jets(f)
    sp = spray(z, f)
    aH = 3000.0 * hd / C["n"]  # m2 of drops for the whole sheet

    def clr_(X):  # the lower right of the window (gun deck in front of the phone) stays free until the cloud closes over it
        q = (X - tt(eye)) @ tt(A).T
        z_ = q[:, 2].clamp(min=0.3)
        px, py = q[:, 0] / z_ * 506.6 + 312.5, q[:, 1] / z_ * 506.6 + 179.5
        k_ = float(np.interp(f, [561, 570], [1.0, 0.0]))
        return 1 - k_ * torch.sigmoid((11.5 - z_) / 0.7) * torch.sigmoid((px - 345.0 + 0.55 * (py - 215.0)) / 16.0) * torch.sigmoid(
            (py - float(np.interp(f, [540, 556, 566], [120.0, 200.0, 235.0]))) / 12.0
        )

    if len(hp[0]):
        P.append((hp[0], hp[2] * aH * C["dens"] * clr_(hp[0]), hp[3], hp[5]))
    if jp is not None:
        P.append((jp[0], jp[2] * aH * C["dens"], jp[3], 0.35 + 0 * jp[2]))
    if sp is not None and sm:
        S_, M_, _, _ = hf.shipv(f)
        q = (sp[0] - tt(S_)) @ tt(M_) + G0
        it = lambda *p: float(np.interp(f, [a for a, _ in p], [b for _, b in p]))
        bow = torch.sigmoid((q[:, 0] - it((520, 14.5), (532, 14.5), (540, 11.5), (564, 10.5))) / 0.6) * torch.sigmoid((13.0 - q[:, 1].abs()) / 0.8)
        keep = 1 - bow * it((522, 1.0), (528, 0.95), (556, 0.93), (566, 0.4))
        pt = torch.sigmoid((q[:, 1] - 4.2) / 0.5) * torch.sigmoid((18.5 - q[:, 0]) / 1.5)
        sb = torch.sigmoid((-q[:, 1] - 4.0) / 0.5) * torch.sigmoid((18.5 - q[:, 0]) / 1.5)
        up_ = ss((q[:, 2] + 3.0) / 4.0)
        dq = torch.stack(
            [
                pt * it((516, 0.6), (526, 2.6), (545, 2.2), (560, 0.0)) * ss((q[:, 0] - 4.0) / 6.0),
                0 * pt,
                up_
                * (
                    pt * it((516, 0.3), (523, 1.5), (534, 1.9), (548, 1.2), (560, 0.0)) * (0.55 + 0.45 * ss((q[:, 0] - 4.0) / 7.0))
                    + sb * it((518, 0.2), (526, 1.4), (540, 1.8), (552, 0.8), (560, 0.0))
                ),
            ],
            1,
        )
        sp = (sp[0] + dq @ tt(M_).T, *sp[1:])
        keep = (
            keep
            * (1 - torch.sigmoid((q[:, 0] - 23.0) / 0.7) * it((516, 1.0), (530, 0.95), (541, 0.0)))
            * clr_(sp[0])
            * (1 - torch.sigmoid((q[:, 1] - 3.2) / 0.5) * it((516, 1.0), (533, 1.0), (546, 0.0)))
        )
        n3 = noises()["3"](sp[0] - torch.tensor([H["wind"] * 0.6 * f / FPS, 0.0, 0.0], device=D), 6.0)[:, 0]
        P.append((sp[0], sp[2] * sm * keep * torch.exp(0.75 * n3 - 0.25) * it((520, 1.0), (540, 0.8), (560, 0.55)), sp[3], 0 * sp[2]))
    ar = (float(np.interp(f, [518, 524, 541, 549, 556], [0.30, 0.30, 0.20, 0.08, 0.02])), [520, 527, 541, 556, 570], [0.30, 0.46, 0.44, 0.36, 0.25])
    if not (ARCHED and 519 < f < 563):
        return march(P, f, eye, A, W, Hh, Z, *ar)
    if OVER:
        import over, comp

        ky = torch.tensor([np.interp(f, comp.KEY[:, 0], comp.KEY[:, i]) for i in (1, 2, 3)], device=D, dtype=torch.float32)
        H_ = march(P[:1], f, eye, A, W, Hh, Z, *ar) if f < 536.5 else []
        rest = P[1:]
        js = march(rest[:1], f, eye, A, W, Hh, Z, *ar) if jp is not None and f < 541.5 else []
        sp_ = rest[1:] if jp is not None else rest
        zz = Z if Z is not None else torch.zeros(Hh, W, device=D)
        pm = port(f, W, Hh)
        return over.layers(f, W, Hh, zz, H_, js, ky, noises()) + (
            [
                (t * pm * float(np.interp(f, [520, 523, 534, 541], [0.0, 1.0, 1.0, 0.0])), c, g, z)
                for t, c, g, z in march(sp_, f, eye, A, W, Hh, Z, *ar)
            ]
            if sp_ and f < 541
            else []
        )
    import arch, comp  # the sheet alone, cut and shaded after the outlines measured in the original; side spray and jets in front of it

    n = noises()
    kk = W / 626
    yy, xx = torch.meshgrid((torch.arange(Hh, device=D).float() + 0.5) / kk, (torch.arange(W, device=D).float() + 0.5) / kk, indexing="ij")
    up = float(np.interp(f, [520, 531, 540, 556], [0.0, 55.0, 78.0, 96.0]))
    h3 = float(np.interp(f, [531, 538], [1.0, 0.0]))
    T = lambda q, sx, sy, o: q(((xx + o) / sx).flatten(), ((yy + up) / sy + o * 0.01).flatten()).view(Hh, W)
    w1, w2, w3 = T(n["a"], 430.0, 700.0, 0.0), T(n["a"], 300.0, 760.0, 70.0), T(n["b"], 340.0, 1500.0, 30.0)
    lp = lambda q, s: TF.interpolate(
        TF.avg_pool2d(q[None, None], max(int(round(s * kk)), 1), ceil_mode=True, count_include_pad=False),
        size=(Hh, W),
        mode="bicubic",
        align_corners=False,
    )[0, 0]
    s1, s2 = (lp(w1, 9.0), lp(w2, 9.0)) if f > 534 else (w1, w2)
    m = arch.masks(f, W, Hh, (3.4 * s1 + 2.4 * s2 + h3 * w3, 3.0 * s2 - 2.6 * s1 + h3 * w3))
    ky = torch.tensor([np.interp(f, comp.KEY[:, 0], comp.KEY[:, i]) for i in (1, 2, 3)], device=D, dtype=torch.float32)
    lk = lambda F, V: tt([np.interp(f, F, [v[i] for v in V]) for i in range(3)])[:, None, None] / ky[:, None, None]
    dark = lk(
        [524, 528, 534, 538, 543, 550, 556, 561],
        [
            (0.055, 0.100, 0.118),
            (0.042, 0.118, 0.150),
            (0.052, 0.140, 0.170),
            (0.105, 0.212, 0.258),
            (0.042, 0.100, 0.132),
            (0.042, 0.118, 0.160),
            (0.045, 0.120, 0.172),
            (0.13, 0.24, 0.31),
        ],
    )
    teal = lk([526, 534, 540, 546, 556], [(0.52, 0.60, 0.62), (0.34, 0.47, 0.51), (0.34, 0.50, 0.55), (0.36, 0.545, 0.62), (0.38, 0.54, 0.62)])
    hi_ = lk([540, 547, 556], [(0.10, 0.23, 0.28), (0.10, 0.26, 0.33), (0.13, 0.29, 0.37)])
    free = (Z <= 0).float() if Z is not None else 1.0
    streak = 1 + (0.034 * w3 + 0.032 * w2) * float(np.interp(f, [522, 527, 545, 556], [0.3, 1.0, 1.0, 0.0]))
    H_ = march(P[:1], f, eye, A, W, Hh, Z, *ar)
    zf = max([q[3] for q in H_], default=30.0)
    keep = m["out"] * (1 - m["win"]) * (1 - m["arch"] * (1 - m["col"]))
    lt = float(np.interp(f, [538, 543], [0.0, 1.0]))
    top_y = float(np.interp(f, [543, 547, 550, 553, 556, 560], [116, 122, 138, 166, 182, 190]))
    s3 = lp(w3, 2.2)
    g_ = (1 - ((yy - top_y - 2.0 - 6.0 * s1 - 4.0 * s2) / 34.0).clamp(0, 1)) ** 1.4 * lt
    fil = (((s3 * 0.9 + s2 * 0.5 - 0.75) / 1.1).clamp(0, 1) * ((yy - top_y - 24.0) / 30.0).clamp(0, 1) * lt * 0.42)[None]
    dw = (0.80 * dark * (1 - g_) + 0.86 * hi_ * g_) * (1 + 0.13 * s2 + 0.08 * s3)
    dw = dw * (1 - fil) + lk([540, 560], [(0.46, 0.56, 0.62), (0.46, 0.56, 0.62)]) * fil
    L = [(4.5 * m["dark"] * free, dw, None, zf + 0.01)]  # late: light through the top of the gap, white streaks running down in it
    v = lambda *q: float(np.interp(f, [a for a, _ in q], [b for _, b in q]))
    gr = ((yy + 40.0) / 220.0).clamp(0, 1)  # closed body of the sheet behind its lit surface: exactly the measured outline, darker towards the arch
    bk = v((521, 0), (523, 1), (533, 1), (538, 0))
    up_ = v((535, 0), (539, 1), (560, 1))
    sh_ = 1 - 0.16 * gr
    if bk > 0:
        L += [
            (
                3.2 * bk * m["body"] * (1 - m["win"]) * (1 - m["arch"]) * free.clamp(min=0.0),
                lk([524, 530, 534], [(0.76, 0.82, 0.84), (0.68, 0.75, 0.775), (0.57, 0.66, 0.69)]) * sh_ * streak * (1 - 0.22 * m["edge"]),
                None,
                zf - 0.02,
            )
        ]
    if v((523, 0), (525, 1), (537, 1), (541, 0)) > 0:
        L.append(
            (
                2.4 * v((523, 0), (525, 1), (537, 1), (541, 0)) * m["col"] * (1 - 0.75 * ((yy - 128.0) / 45.0).clamp(0, 1)),
                lk([526, 530, 534, 540], [(0.53, 0.60, 0.62), (0.48, 0.54, 0.57), (0.37, 0.485, 0.53), (0.34, 0.45, 0.49)])
                * (1 + 0.05 * w3 + 0.05 * w2),
                None,
                zf - 0.03,
            )
        )
    e_ = m["edge"][None]
    if up_ > 0:
        L.append(
            (
                2.9 * m["top"] * (1 - ((Z > 0) & (Z < 15)).float()) * (1 + 0.20 * w1 + 0.14 * w2).clamp(min=0.1),
                (lk([538, 543, 550], [(0.52, 0.605, 0.645), (0.515, 0.597, 0.628), (0.475, 0.535, 0.597)]) * (1 - e_) + teal * e_)
                * (1 + 0.035 * w1 + 0.03 * w2),
                None,
                zf + 0.02,
            )
        )
    for t, c, g, z in H_:
        c = c * streak
        e = m["edge"][None]
        L.append((t * keep, c * (1 - e) + teal * e * (1 + 0.06 * w3), g, z))
    cu = float(np.interp(f, [535, 541, 556, 562], [0, 1, 1, 0]))
    near_ = 1 - ((Z > 0) & (Z < 11.5)).float()  # later the water of the sheet comes down on the deck as a grey curtain in the middle
    if cu > 0:
        L.append(
            (
                2.0
                * cu
                * m["cur"]
                * (1 - 0.72 * ((yy - 130.0) / 75.0).clamp(0, 1))
                * (1 + 0.30 * w2 + 0.30 * w1).clamp(min=0.1)
                * near_
                * free.clamp(min=float(np.interp(f, [538, 544], [0.35, 1.0]))),
                lk([538, 543, 550], [(0.36, 0.46, 0.50), (0.32, 0.41, 0.45), (0.31, 0.39, 0.44)]) * (1 + 0.05 * w1 + 0.06 * w2),
                None,
                zf - 0.01,
            )
        )
    rest = P[1:]
    js = rest[:1] if jp is not None else []
    sp_ = rest[len(js) :]
    if sp_:
        L += [(t * (1 - 0.96 * m["win"] * lt), c, g, z) for t, c, g, z in march(sp_, f, eye, A, W, Hh, Z, *ar)]
    jb = tt([[np.interp(f, [528, 533, 540], q) for q in ([1.0, 0.78, 0.60], [1.0, 0.83, 0.69], [1.0, 0.85, 0.73])]])[0][:, None, None]
    if js:
        L += [(t, c * jb, g, z - 0.05) for t, c, g, z in march(js, f, eye, A, W, Hh, Z, *ar)]
    return L


def march(P, f, eye, A, W, Hh, Z, thr=0.0, kf=(0, 1), kl=(0.45, 0.45)):  # parts -> grid -> light -> slices seen through from the phone
    if not P:
        return []
    g, lo, h, n = grid(P, eye, A, f)
    clr = g[1] / g[0].clamp(min=1e-3)
    own = (g[2] / g[0].clamp(min=1e-3)).clamp(0, 1)
    den = (g[0] - thr).clamp(min=0) * 1.1
    Vs = light(den, h, C["sl"])
    bl = lambda t, m: TF.avg_pool3d(TF.avg_pool3d(t[None, None], m, 1, m // 2), m, 1, m // 2)[0, 0]
    sh = 0.0
    for m, a_ in ((5, 0.55), (13, 0.45)):
        b_ = torch.log1p(bl(den, m) * 2.0)
        gx, gy, gz = [torch.gradient(b_, dim=q)[0] for q in range(3)]
        nr = torch.sqrt(gx**2 + gy**2 + gz**2 + 1e-5)
        sh = sh + a_ * (-gz * 0.80 + gx * 0.42 - gy * 0.12) / nr
        del b_, gx, gy, gz, nr  # light from above and a little from the front of the ship (open sky behind the phone is hidden by the bridge)
    fl = float(np.interp(f, kf, kl)) * own
    Vs = (Vs * (0.74 + 0.34 * sh) * (1 - fl) + fl * (0.84 + 0.40 * sh)).clamp(0, 1)
    del own, fl
    del sh
    vol = torch.stack([den, den * Vs, den * clr])[None]
    S = 2
    w2, h2 = W // S, Hh // S
    kk = W / 626
    yy, xx = torch.meshgrid((torch.arange(h2, device=D) + 0.5) * S - 0.5, (torch.arange(w2, device=D) + 0.5) * S - 0.5, indexing="ij")
    vx, vy = (xx + 0.5 - 313.0 * kk) / (506.6 * kk), (yy + 0.5 - 180.0 * kk) / (506.6 * kk)
    At = tt(A)
    dr = vx[..., None] * At[0] + vy[..., None] * At[1] + At[2]
    E = tt(np.asarray(eye)) - lo
    Zs = TF.interpolate(torch.where(Z > 0, Z, 1e4 + 0 * Z)[None, None], size=(h2, w2), mode="nearest")[0, 0]
    ln = dr.norm(dim=-1)
    jit = torch.rand(h2, w2, generator=torch.Generator(device=D).manual_seed(int(f)), device=D)
    out = []
    nn = torch.tensor([n[2], n[1], n[0]], device=D)
    for s in range(len(EDG) - 2, -1, -1):  # slices by distance as in wsplat, each looked through from the front
        a, b = EDG[s], EDG[s + 1]
        if a > 40 or b < 0.9:
            continue
        m = max(int(np.ceil((b - a) / (h * 1.15))), 2)
        dz = (b - a) / m
        T = torch.ones(h2, w2, device=D)
        Cc = torch.zeros(3, h2, w2, device=D)
        tau = torch.zeros(h2, w2, device=D)
        for i in range(m):
            zc = a + (i + jit) * dz
            p = E + dr * zc[..., None]
            q = p[..., [2, 1, 0]] / h / nn * 2 - 1
            v = TF.grid_sample(vol, q[None, None], mode="bilinear", align_corners=False, padding_mode="zeros")[0, :, 0]
            d = v[0] * ((Zs - zc) / dz + 0.5).clamp(0, 1)
            if float(d.max()) < 1e-3:
                continue
            cl = (v[2] / v[0].clamp(min=1e-3)).clamp(0, 1)
            L = (v[1] / v[0].clamp(min=1e-3)).clamp(0, 1)
            dt = d * dz * ln * (1 - 0.55 * cl)
            al = 1 - torch.exp(-dt)
            fo = SHADE[:, None, None] + (WHITE - SHADE)[:, None, None] * ss((L - 0.02) / 0.80)
            wa = DEEP[:, None, None] + (TEAL - DEEP)[:, None, None] * ss((L - 0.15) / 0.7)
            c = fo + (wa - fo) * (cl * 1.25).clamp(0, 1)
            Cc = Cc + T * al * c
            tau = tau + dt
            T = T * (1 - al)
        if float(tau.max()) < 1e-3:
            continue
        col = Cc / (1 - T).clamp(min=1e-4)
        up = lambda t: TF.interpolate(t[None], size=(Hh, W), mode="bicubic", align_corners=False)[0].clamp(min=0)
        out.append((up(tau[None])[0], up(col), None, float(np.sqrt(a * b))))
    return out


def ss(x):
    x = x.clamp(0, 1)
    return x * x * (3 - 2 * x)
