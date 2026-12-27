"""(version 2: hull response and crest lines added) The sea out of the picture: long waves (deep water dispersion), speed, yaw and heave of the ship that explain the optical flow of the water. World: x = mean course, z up, 0 = still water. -> ref/sea_a.npz
python sea_fit.py a|b first last [iterations]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, numpy as np, torch
from scipy.spatial.transform import Rotation as Ro
from scipy.ndimage import median_filter, gaussian_filter1d

torch.set_default_dtype(torch.float32)
D = "cuda"
R = PROJ
FPS = 29.921
OS = float(os.environ.get("OSS", ".004"))
RG = float(os.environ.get("RG", "1"))
OUT = os.environ.get("OUT", sys.argv[1])
part, f0, f1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
IT = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
po = np.load(R + "ref/pose.npz")
mo = np.load(R + "ref/ship_raw.npz")
fl = np.load(R + f"ref/flow_{part}.npz")
f = float(po["f"])
M0, E0 = po["M0"], po["E0"]
C = np.array([312.5, 179.5])
SC = float(os.environ.get('SC', '1'))
G = np.array([31.0 * SC - 43, 0, -6.5])
E0 = E0 * SC


def smooth(y, w, s):  # robust smoothing over the frames that have a value
    k = np.where(np.isfinite(y) & (w > 0.3))[0]
    k = k[(k >= f0 - (20 if part == 'a' else 0)) & (k <= f1 + 20)]
    v = y[k]
    g = np.abs(v - median_filter(v, 21)) < 1.0
    k, v = k[g], v[g]
    t = np.arange(1301)
    out = np.zeros(1301)
    d = (t[:, None] - k[None]) / s
    ww = np.exp(-0.5 * d * d)
    A = np.stack([ww.sum(1), (ww * d).sum(1), (ww * d * d).sum(1)], 1)
    b0, b1 = (ww * v).sum(1), (ww * d * v).sum(1)
    return (A[:, 2] * b0 - A[:, 1] * b1) / np.maximum(A[:, 0] * A[:, 2] - A[:, 1] ** 2, 1e-9)


pit, rol = smooth(mo["pit"], mo["w"], 5.0), smooth(mo["rol"], mo["w"], 5.0)
k = fl["k"]
gap = int(fl["gap"])
s = (k >= f0) & (k + gap <= f1)
k = k[s]
uv, ok = fl["uv"][s], fl["ok"][s]
mx, my = np.meshgrid(fl["gx"], fl["gy"])
pose = po["pose"].copy()
pose[:, 3:] *= SC
good = np.isfinite(pose[k, 0]) & np.isfinite(pose[k + gap, 0])
k, uv, ok = k[good], uv[good], ok[good]
print(len(k), "pairs")
import cv2

SHIP = np.load(R + "ref/cam0.npz")
t3, ft = SHIP["tops"], SHIP["feet"]
m = np.array([1, -1, 1.0])
outline = np.vstack(
    [t3 + [0, 0.25, 0.15], ((t3 + [0, 0.25, 0.15]) * m)[::-1], [[14, -5.6, 3], [11, -4.4, 5], [9, -4, 5], [6, -8, 4], [6, 6.8, 1.2], [12, 6.2, 1.2]]]
)
masks = []
for q in k:
    M = Ro.from_rotvec(pose[q, :3]).as_matrix() @ M0
    X = (outline - E0 - pose[q, 3:]) @ M.T
    p = X[:, :2] / np.maximum(X[:, 2:], 0.2) * f + C
    a = np.zeros((360, 626), np.uint8)
    cv2.fillPoly(a, [cv2.convexHull(np.clip(p, -3000, 3000).astype(np.int32))], 1)
    a[:, 560:] = np.maximum(a[:, 560:], np.arange(360)[:, None] > 190)
    masks.append(cv2.dilate(a, np.ones((9, 9)))[my, mx] == 0)
T = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
ok = ok & np.array(masks) & (np.abs(uv).max(-1) < 60)
ki, gyi, gxi = np.where(ok)
px = np.c_[mx[gyi, gxi], my[gyi, gxi]].astype(float)
fv = uv[ki, gyi, gxi]
Mk = np.array([Ro.from_rotvec(pose[q, :3]).as_matrix() @ M0 for q in range(1301) if False] or [np.eye(3)])
cams = lambda q: np.array([Ro.from_rotvec(pose[i, :3]).as_matrix() @ M0 for i in q])
A0, A1 = cams(k), cams(k + gap)
e0, e1 = E0 + pose[k, 3:] - G, E0 + pose[k + gap, 3:] - G
# parameters
sys.path.insert(0, R + 'src')
from crests import CR

OM = np.linspace(0.5, 1.6, 15)
TH = np.radians(np.linspace(-52, 52, 9))
om, th = [x.ravel() for x in np.meshgrid(OM, TH, indexing="ij")]
kk = om**2 / 9.81
kx, ky = -kk * np.cos(th), -kk * np.sin(th)
sp = np.exp(-1.25 * (0.72 / om) ** 4) * (0.72 / om) ** 2.5 * np.cos(th) ** 2
sp *= float(os.environ.get('HS', '9')) / (4 * np.sqrt((sp**2).sum()))
print("components", len(om), "prior Hs", (4 * np.sqrt((sp**2).sum())).round(1))
kx, ky, omt, spt = T(kx), T(ky), T(om), T(sp)
tm = lambda q: (np.asarray(q) - f0) / FPS
KN = np.arange(f0 - 30, f1 + 31, 15)
nk = len(KN)


def basis(q):
    x = (np.asarray(q, float) - KN[0]) / 15
    B = np.zeros((len(x), nk))
    [
        B.__setitem__(
            (slice(None), j),
            np.where(np.abs(x - j) < 1, 2 / 3 - (x - j) ** 2 + np.abs(x - j) ** 3 / 2, np.where(np.abs(x - j) < 2, (2 - np.abs(x - j)) ** 3 / 6, 0)),
        )
        for j in range(nk)
    ]
    return T(B)


B0, B1 = basis(k), basis(k + gap)
p = {
    "a": torch.zeros(len(om), 2, device=D),
    "U": T([4.0, 0.0]),
    "yaw": torch.zeros(nk, device=D),
    "hv": torch.zeros(nk, device=D),
    "off": T([np.radians(float(os.environ.get("OFC", "0")))]),
    "rof": T([0.0]),
    "dp": torch.zeros(nk, device=D),
    "dr": torch.zeros(nk, device=D),
}
[v.requires_grad_(True) for v in p.values()]
ki_t = torch.tensor(ki, device=D)
d0 = T(np.c_[(px - C) / f, np.ones(len(px))])
tgt = T(px + fv)
A0t, A1t, e0t, e1t = T(A0), T(A1), T(e0), T(e1)
t0, t1 = T(tm(k)), T(tm(k + gap))
pr = np.radians
P0, P1, R0, R1 = [T(pr(x)) for x in (pit[k], pit[k + gap], rol[k], rol[k + gap])]


def Rs(yaw, pitch, roll):  # ship -> world, bow up +, port side up +
    cy, sy, cp, s_, cr, sr = torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch), torch.cos(roll), torch.sin(roll)
    o, z = torch.ones_like(yaw), torch.zeros_like(yaw)
    Y = torch.stack([cy, -sy, z, sy, cy, z, z, z, o], -1).view(-1, 3, 3)
    P = torch.stack([cp, z, -s_, z, o, z, s_, z, cp], -1).view(-1, 3, 3)
    Q = torch.stack([o, z, z, z, cr, -sr, z, sr, cr], -1).view(-1, 3, 3)
    return Y @ P @ Q


def ship(B, t, P, Ro_):
    S = torch.stack([p["U"][0] * t, p["U"][1] * t, respond(t)[0] + B @ p["hv"]], -1)
    return S, Rs(B @ p["yaw"], P + p["off"] + B @ p["dp"], Ro_ + p["rof"] + B @ p["dr"])


def wave(xy, t, der=False):
    ph = xy[:, :1] * kx + xy[:, 1:] * ky - t[:, None] * omt
    c, s = torch.cos(ph), torch.sin(ph)
    a, b = p["a"][:, 0], p["a"][:, 1]
    E = c * a + s * b
    eta = E.sum(1)
    u = -(E * (omt * kx / torch.sqrt(kx**2 + ky**2)) * -1).sum(1), -(E * (omt * ky / torch.sqrt(kx**2 + ky**2)) * -1).sum(1)
    w = (omt * (s * a - c * b)).sum(1)
    if der:
        g = -s * a + c * b
        return eta, u[0], u[1], w, (g * kx).sum(1), (g * ky).sum(1)
    return eta, u[0], u[1], w


LE = float(os.environ.get('LE', '64'))
WN, ZT = 2 * np.pi / float(os.environ.get('TN', '6.2')), float(os.environ.get('ZT', '.42'))


def hull():  # response of the hull to every wave: complex factors for heave and pitch (bow up +)
    kxl = kx.cpu().numpy() * 1.0
    x = np.abs(kxl) * LE / 2 + 1e-6
    we = om - kxl * 3.85
    r = we / WN
    dyn = 1 / (1 - r * r + 2j * ZT * r)
    return dyn * np.sin(x) / x, dyn * 3 * (np.sin(x) - x * np.cos(x)) / x**3


Hh, Hp = hull()
Hh = torch.tensor(Hh.astype(np.complex64), device=D)
Hp = torch.tensor(Hp.astype(np.complex64), device=D)


def respond(
    t,
):  # e = Re[(a + ib') exp(..)] with phase kx - wt -> a cos + b sin = Re[(a - i b) e^{i ph}], time factor e^{-iwt}: response uses conj because r is for e^{+iwt}
    X = p["U"][0] * t, p["U"][1] * t
    ph = X[0][:, None] * kx + X[1][:, None] * ky - t[:, None] * omt
    A = torch.complex(p["a"][:, 0], -p["a"][:, 1]) * torch.exp(1j * ph.to(torch.complex64))
    return (A * Hh.conj()).real.sum(1), (A * Hp.conj() * 1j * kx).real.sum(1)


def rays():
    S, M = ship(B0, t0, P0, R0)
    eye = S + torch.einsum("kij,kj->ki", M, e0t)
    M2 = torch.einsum("kij,klj->kil", M, A0t)
    return eye[ki_t], torch.einsum("nij,nj->ni", M2[ki_t], d0)


def march(eye, d, tt):
    with torch.no_grad():
        n = len(eye)
        dn = d / d[:, :2].norm(dim=1, keepdim=True)
        s = torch.full((n,), 8.0, device=D)
        hit = torch.zeros(n, dtype=torch.bool, device=D)
        prev = s.clone()
        for i in range(70):
            q = eye + s[:, None] * dn
            h = q[:, 2] - wave(q[:, :2], tt)[0]
            hit = hit | (h < 0)
            st = torch.where(hit, 0.0, 0.35 * h.clamp(min=0.4) / (0.25 - dn[:, 2]).clamp(min=0.12))
            prev = torch.where(hit, prev, s)
            s = s + st
        lo, hi = prev, s
        for i in range(14):
            md = (lo + hi) / 2
            q = eye + md[:, None] * dn
            b = q[:, 2] - wave(q[:, :2], tt)[0] < 0
            hi = torch.where(b, md, hi)
            lo = torch.where(b, lo, md)
        return (hi / d[:, :2].norm(dim=1)), hit & (hi < 160)


tt = t0[ki_t]
dt = gap / FPS
lr = {"a": 0.03, "U": 0.03, "yaw": 0.002, "hv": 0.05, "off": 0.0006, "rof": 0.0006, "dp": 0.0015, "dr": 0.0015}
opt = torch.optim.Adam([{"params": [p[n]], "lr": lr[n]} for n in p], betas=(0.9, 0.99))
ts = time.time()
sub = None
rng = torch.Generator(device=D).manual_seed(0)
eye, d = rays()
s, hit = march(eye, d, tt)
print("rays", len(tt), "hit", hit.float().mean().item())


def resid(ix):
    eye, d = rays()
    eye, d, t = eye[ix], d[ix], tt[ix]
    q = eye + s[ix][:, None] * d
    e, _, _, _, gx, gy = wave(q[:, :2], t, True)
    F = q[:, 2] - e
    dF = (d[:, 2] - gx * d[:, 0] - gy * d[:, 1]).detach()
    dF = torch.where(dF.abs() < 0.02, -0.02 * torch.ones_like(dF), dF)
    s1 = s[ix] - F / dF
    q = eye + s1[:, None] * d
    _, u, v, w = wave(q[:, :2], t + dt / 2)
    q1 = q + torch.stack([u, v, w], 1) * dt
    S1, M1 = ship(B1, t1, P1, R1)
    j = ki_t[ix]
    X = torch.einsum("nij,ni->nj", M1[j], q1 - S1[j]) - e1t[j]
    X = torch.einsum("nij,nj->ni", A1t[j], X)
    z = X[:, 2].clamp(min=1)
    return X[:, :2] / z[:, None] * f + T(C) - tgt[ix], s1, F


cf = [q for q in CR if f0 <= q <= f1]
cq = np.concatenate([[i] * len(CR[q][2]) for i, q in enumerate(cf)]).astype(int)
cuv = np.concatenate([CR[q][2] for q in cf]).astype(float)
clo, chi = [T(np.concatenate([[CR[q][j]] * len(CR[q][2]) for q in cf])) * SC for j in (0, 1)]
cq = torch.tensor(cq, device=D)
Ac, ec, Bc, tc = T(cams(cf)), T(E0 + pose[cf, 3:] - G), basis(cf), T(tm(cf))
Pc, Rc = T(pr(pit[cf])), T(pr(rol[cf]))
dc_ = T(np.c_[(cuv - C) / f, np.ones(len(cuv))])
sg = torch.linspace(0, 1, 48, device=D)


def crest():
    S, M = ship(Bc, tc, Pc, Rc)
    eye = (S + torch.einsum("kij,kj->ki", M, ec))[cq]
    d = torch.einsum("nij,nj->ni", torch.einsum("kij,klj->kil", M, Ac)[cq], dc_)
    d = d / d[:, :2].norm(dim=1, keepdim=True)
    s = clo[:, None] + sg[None] * (chi - clo)[:, None]
    q = eye[:, None] + s[..., None] * d[:, None]
    n, m = s.shape
    e = wave(q[..., :2].reshape(-1, 2), tc[cq][:, None].expand(n, m).reshape(-1))[0].view(n, m)
    g = (e - q[..., 2]) / s * f
    return torch.logsumexp(g * 0.6, 1) / 0.6 - 1.5


hz = np.load(R + "ref/horizon.npz")
hc = {int(a): (b, c) for a, b, c in zip(hz["f"], hz["b"], hz["c"])}
sf = [int(q) for q in k if int(q) in hc]
sq = np.repeat(np.arange(len(sf)), 14)
su = np.tile(np.linspace(10, 616, 14), len(sf))
sv = np.array([hc[sf[i]][1] + 4 + hc[sf[i]][0] * (u - 313) for i, u in zip(sq, su)])
sq = torch.tensor(sq, device=D)
As, es, Bs_, ts_ = T(cams(sf)), T(E0 + pose[sf, 3:] - G), basis(sf), T(tm(sf))
Pss, Rss = T(pr(pit[sf])), T(pr(rol[sf]))
dsk = T(np.c_[(su - C[0]) / f, (sv - C[1]) / f, np.ones(len(su))])
sgs = T(np.geomspace(25, 420, 72))


def sky():  # nothing of the sea may stand above this line
    S, M = ship(Bs_, ts_, Pss, Rss)
    eye = (S + torch.einsum("kij,kj->ki", M, es))[sq]
    d = torch.einsum("nij,nj->ni", torch.einsum("kij,klj->kil", M, As)[sq], dsk)
    d = d / d[:, :2].norm(dim=1, keepdim=True)
    q = eye[:, None] + sgs[None, :, None] * d[:, None]
    n, m = q.shape[:2]
    e = wave(q[..., :2].reshape(-1, 2), ts_[sq][:, None].expand(n, m).reshape(-1))[0].view(n, m)
    return torch.relu(((e - q[..., 2]) / sgs * f).max(1).values)


DP = np.radians(float(os.environ.get('DP', '1')))
FW = float(os.environ.get('FW', '1'))
PW = float(os.environ.get('PW', '1'))
tp = np.arange(max(f0, 0), f1 + 1, 6)
Tp, Pm = T(tm(tp)), T(pr(pit[tp]))
Bh = basis(tp)
HM = float(os.environ.get("HM", "6"))
AM = float(os.environ.get("AM", "3"))
SM = float(os.environ.get('SM', '.6'))
EM = float(os.environ.get('EM', '10'))
p["pc"] = T([0.0])
p["pc"].requires_grad_(True)
opt.add_param_group({"params": [p["pc"]], "lr": 0.001})
lr["pc"] = 0.001
for it in range(IT):
    if it % 60 == 0:
        eye, d = rays()
        s, hit = march(eye.detach(), d.detach(), tt)
        hi = torch.where(hit)[0]
    ix = hi[torch.randint(len(hi), (24000,), generator=rng, device=D)]
    r, s1, F = resid(ix)
    L = FW * torch.log1p((r * r).sum(1) / 1.0).mean()
    reg = (
        (((p["dp"] / DP) ** 2).mean() + ((p["dr"] / DP) ** 2).mean()) * 0.15
        + (torch.diff(p["dp"], n=2) ** 2 + torch.diff(p["dr"], n=2) ** 2).mean() * 200
        + ((p["a"] / spt[:, None]) ** 2).sum() * 2.5e-4 * RG
        + (p["hv"] ** 2).mean() * float(os.environ.get('HV', '4e-2'))
        + (torch.diff(p["hv"], n=2) ** 2).mean() * 4e-2
        + (torch.diff(p["yaw"], n=2) ** 2).mean() * 60
        + (p["yaw"] ** 2).mean() * 1
        + ((p["off"] - np.radians(float(os.environ.get("OFC", "0")))) / OS) ** 2 * 0.02
        + (p["rof"] / 0.012) ** 2 * 0.004
    )
    g = 0.5 * (1 + np.cos(np.pi * it / IT)) * 0.95 + 0.05
    [q.__setitem__("lr", lr[n] * g) for q, n in zip(opt.param_groups, p)]
    cr = crest()
    pe = (respond(Tp)[1] + p["pc"] - Pm - Bh @ p["dp"]) / np.radians(1.0)
    L2 = (
        torch.log1p((cr / 4) ** 2).mean() * 1.2 * PW
        + torch.log1p(pe**2).mean() * 0.5
        + (torch.log1p((sky() / 5) ** 2).mean() * 1.5 if it % 2 == 0 else 0)
    )
    hh = respond(Tp)[0] + Bh @ p['hv']
    acc = torch.diff(hh, n=2) / (6 / FPS) ** 2
    u3 = torch.rand(5000, 3, generator=rng, device=D)
    tz = u3[:, 2] * (f1 - f0) / FPS
    w3 = wave(torch.stack([p['U'][0] * tz + 18.8 - 25 + u3[:, 0] * 130, p['U'][1] * tz - 50 + 100 * u3[:, 1]], 1), tz, True)
    sl = torch.sqrt(w3[4] ** 2 + w3[5] ** 2 + 1e-9)
    L2 = L2 + (torch.relu(sl - SM) ** 2).mean() * 60 + (torch.relu(w3[0].abs() - EM) ** 2).mean() * 0.3
    L2 = L2 + (torch.relu(hh.abs() - HM) ** 2).mean() * 0.4 + (torch.relu(acc.abs() - AM) ** 2).mean() * 0.3
    opt.zero_grad()
    (L + reg + L2).backward()
    opt.step()
    with torch.no_grad():
        s[ix] = s1.clamp(5, 400)
    if it % 250 == 0 or it == IT - 1:
        H = 4 * ((p["a"] ** 2).sum() / 2).sqrt()
        print(
            it,
            "loss",
            round(L.item(), 4),
            "reg",
            round(reg.item(), 4),
            "median px",
            round(r.norm(dim=1).median().item(), 2),
            "U",
            p["U"].detach().cpu().numpy().round(2),
            "Hs",
            round(H.item(), 1),
            "crest px",
            round(cr.abs().median().item(), 1),
            "heave",
            hh.min().item().__round__(1),
            hh.max().item().__round__(1),
            "slope max",
            sl.max().item().__round__(2),
            "acc max",
            acc.abs().max().item().__round__(1),
            "pitch deg",
            round(pe.abs().median().item(), 2),
            "off",
            np.degrees(p["off"].item()).round(2),
            "dp",
            np.degrees(p["dp"].abs().max().item()).round(1),
            "dr",
            np.degrees(p["dr"].abs().max().item()).round(1),
            round(time.time() - ts),
            "s",
            flush=True,
        )
np.savez(
    R + f"ref/sea_{OUT}.npz",
    kx=kx.cpu(),
    ky=ky.cpu(),
    om=om,
    a=p["a"].detach().cpu(),
    U=p["U"].detach().cpu(),
    yaw=p["yaw"].detach().cpu(),
    hv=p["hv"].detach().cpu(),
    KN=KN,
    off=p["off"].item(),
    rof=p["rof"].item(),
    pc=p["pc"].item(),
    heave=respond(T(tm(np.arange(1301))))[0].detach().cpu(),
    rpitch=respond(T(tm(np.arange(1301))))[1].detach().cpu(),
    pit=pit + np.degrees((basis(np.arange(1301)) @ p['dp']).detach().cpu().numpy()),
    rol=rol + np.degrees((basis(np.arange(1301)) @ p['dr']).detach().cpu().numpy()),
    pit0=pit,
    rol0=rol,
    f0=f0,
    f1=f1,
    G=G,
    SC=SC,
)
