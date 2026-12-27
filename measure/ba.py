"""Bundle adjustment: the shape of the bow (points), the place and turn of the phone in every frame, the focal length. Camera axes x right, y down, z forward; world = camera of the mean pose, metres guessed from a deck 7 m below the eye. -> ref/ba.npz
python ba.py [step]"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, numpy as np, torch

sys.path.insert(0, (PROJ + "src"))
from track import R

torch.set_default_dtype(torch.float64)
D = "cuda"
z = np.load(R + "ref/pts.npz")
X = z["X"]
P0 = z["P0"]
st = int(sys.argv[1]) if len(sys.argv) > 1 else 3
F = np.array([f for f in range(1, 546, st) if np.isfinite(X[f, :, 0]).sum() > 70])
J = np.where(np.isfinite(X[F, :, 0]).sum(0) >= 12)[0]
V = X[F][:, J]
ok = np.isfinite(V[..., 0])
fi, ji = np.where(ok)
obs = torch.tensor(V[fi, ji].astype(float), device=D)
fi, ji = torch.tensor(fi, device=D), torch.tensor(ji, device=D)
print("frames", len(F), "points", len(J), "observations", len(fi))
C = torch.tensor([312.5, 179.5], device=D)
f0 = 520.0
p0 = P0[J]
Zc = np.clip(7.0 * f0 / np.maximum(p0[:, 1] - 95.0, 20), 6, 45)
Q = torch.tensor(np.c_[(p0[:, 0] - 312.5) / f0 * Zc, (p0[:, 1] - 179.5) / f0 * Zc, Zc], device=D)
cam = torch.zeros(len(F), 6, device=D)
g = torch.tensor([np.log(f0), 0.0], device=D)
Q0 = Q.clone()


def rodr(w, x):
    t = torch.sqrt((w * w).sum() + 1e-16)
    k = w / t
    return x * torch.cos(t) + torch.linalg.cross(k, x) * torch.sin(t) + k * (k @ x) * (1 - torch.cos(t))


def proj(c, q, g):
    x = rodr(c[:3], q - c[3:])
    u = x[:2] / x[2]
    r2 = (u * u).sum()
    return u * (1 + g[1] * r2) * torch.exp(g[0]) + C


full = torch.func.vmap(proj, (0, 0, None))
jac = torch.func.vmap(torch.func.jacrev(proj, (0, 1, 2)), (0, 0, None))
nF, nJ = len(F), len(J)
sigma_t, sigma_z = 1.2, 6.0


def cost(cam, Q, g):
    r = full(cam[fi], Q[ji], g) - obs
    e = (r * r).sum(1)
    s = 1.0
    return (
        (s * s * torch.log1p(e / (s * s))).sum()
        + ((cam[:, 3:] / sigma_t) ** 2).sum()
        + (((Q - Q0) / sigma_z) ** 2).sum()
        + ((g[1] / 0.15) ** 2) * 50,
        r,
        e,
    )


lam = 1e-2
c0, r, e = cost(cam, Q, g)
t0 = time.time()
for it in range(60):
    Jc, Jp, Jg = jac(cam[fi], Q[ji], g)
    w = (1 / (1 + e))[:, None, None]
    Jk = Jg  # shared
    Hcc = torch.zeros(nF, 6, 6, device=D).index_add_(0, fi, (Jc * w).transpose(1, 2) @ Jc)
    Hpp = torch.zeros(nJ, 3, 3, device=D).index_add_(0, ji, (Jp * w).transpose(1, 2) @ Jp)
    bc = torch.zeros(nF, 6, device=D).index_add_(0, fi, -((Jc * w).transpose(1, 2) @ r[..., None])[..., 0])
    bp = torch.zeros(nJ, 3, device=D).index_add_(0, ji, -((Jp * w).transpose(1, 2) @ r[..., None])[..., 0])
    Hcc[:, 3:, 3:] += torch.eye(3, device=D) / sigma_t**2
    bc[:, 3:] -= cam[:, 3:] / sigma_t**2
    Hpp += torch.eye(3, device=D) / sigma_z**2
    bp -= (Q - Q0) / sigma_z**2
    Hgg = (Jk * w).transpose(1, 2).matmul(Jk).sum(0)
    Hgg[1, 1] += 50 / 0.15**2
    bg = -((Jk * w).transpose(1, 2) @ r[..., None]).sum(0)[:, 0]
    bg[1] -= g[1] * 50 / 0.15**2
    Wcp = torch.zeros(nF * nJ, 6, 3, device=D).index_add_(0, fi * nJ + ji, (Jc * w).transpose(1, 2) @ Jp).view(nF, nJ, 6, 3)
    Wcg = torch.zeros(nF, 6, 2, device=D).index_add_(0, fi, (Jc * w).transpose(1, 2) @ Jk)
    Wpg = torch.zeros(nJ, 3, 2, device=D).index_add_(0, ji, (Jp * w).transpose(1, 2) @ Jk)
    while True:
        Hp = Hpp + lam * torch.diag_embed(torch.diagonal(Hpp, dim1=1, dim2=2))
        Hi = torch.linalg.inv(Hp)
        n = nF * 6 + 2
        A = torch.zeros(n, n, device=D)
        Hc = Hcc + lam * torch.diag_embed(torch.diagonal(Hcc, dim1=1, dim2=2))
        i = torch.arange(nF, device=D)
        E = torch.cat([Wcp.permute(0, 2, 1, 3).reshape(nF * 6, nJ, 3), Wpg.permute(2, 0, 1)], 0)  # everything that is not a point against the points
        B = torch.zeros(nF, 6, nF, 6, device=D)
        B[i, :, i, :] = Hc
        A[: nF * 6, : nF * 6] = B.reshape(nF * 6, nF * 6)
        A[: nF * 6, -2:] = Wcg.reshape(-1, 2)
        A[-2:, : nF * 6] = Wcg.reshape(-1, 2).T
        A[-2:, -2:] = Hgg + lam * torch.diag(torch.diagonal(Hgg))
        EH = torch.einsum("njk,jkl->njl", E, Hi)
        A = A - torch.einsum("njk,mjk->nm", EH, E)
        b = torch.cat([bc.reshape(-1), bg]) - torch.einsum("njk,jk->n", EH, bp)
        dx = torch.linalg.solve(A, b)
        dp = torch.einsum("jkl,jl->jk", Hi, bp - torch.einsum("njk,n->jk", E, dx))
        cam2 = cam + dx[:-2].view(nF, 6)
        g2 = g + dx[-2:]
        Q2 = Q + dp
        c1, r1, e1 = cost(cam2, Q2, g2)
        if c1 < c0:
            break
        lam *= 6
        if lam > 1e8:
            break
    if lam > 1e8:
        break
    dc = float((c0 - c1) / c0)
    cam, Q, g, c0, r, e = cam2, Q2, g2, c1, r1, e1
    lam = max(lam / 5, 1e-9)
    if it % 6 == 0 or dc < 1e-6:
        print(
            it,
            "cost",
            round(float(c0), 1),
            "median error px",
            round(float(e.sqrt().median()), 3),
            "focal",
            round(float(torch.exp(g[0])), 1),
            "k1",
            round(float(g[1]), 4),
            "lam",
            f"{lam:.0e}",
            round(time.time() - t0),
            "s",
            flush=True,
        )
    if dc < 1e-6:
        break
np.savez(R + "ref/ba.npz", F=F, J=J, cam=cam.cpu(), Q=Q.cpu(), g=g.cpu(), P0=P0[J], cnt=ok.sum(0))
t = cam[:, 3:].cpu().numpy()
print(
    "phone moved (m, guessed scale): x",
    t[:, 0].min().round(2),
    t[:, 0].max().round(2),
    "y",
    t[:, 1].min().round(2),
    t[:, 1].max().round(2),
    "z",
    t[:, 2].min().round(2),
    t[:, 2].max().round(2),
)
