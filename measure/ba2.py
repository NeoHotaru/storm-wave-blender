"""Pose of the phone in ship axes for every frame, points started on the bow model of symfit.py (deck, bulwark, platform, gun). First 0-546 as a bundle, then 547-1300 frame by frame from the homographies. -> ref/pose.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, time, numpy as np, torch, cv2

torch.set_default_dtype(torch.float64)
D = "cuda"
R = PROJ
c0 = np.load(R + "ref/cam0.npz")
q, f, tops, feet, H = c0["q"], float(c0["f"]), c0["tops"], c0["feet"], float(c0["H"])


def rot(yaw, pitch, roll):
    fw = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    r = np.array([np.sin(yaw), -np.cos(yaw), 0])
    d = np.cross(fw, r)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * r + s * d, -s * r + c * d, fw])


M0 = rot(*q[:3])
E0 = np.array([0, q[3], H])
C = np.array([312.5, 179.5])
z = np.load(R + "ref/pts.npz")
X = z["X"].astype(float).copy()
P0 = z["P0"].astype(float)
X[0] = P0
ray = np.c_[(P0 - C) / f, np.ones(len(P0))] @ M0
dep = np.where(ray[:, 2] < -1e-3, -H / ray[:, 2], 60.0)
m = np.array([1, -1, 1.0])
A = np.vstack([tops, (tops * m)[::-1]])
B = np.vstack([feet, (feet * m)[::-1]])
T = []
for i in range(len(A) - 1):
    T += [(A[i], A[i + 1], B[i]), (A[i + 1], B[i + 1], B[i])]
for a, b, c in T:
    e1, e2 = b - a, c - a
    h = np.cross(ray, e2)
    det = h @ e1
    s = E0 - a
    u = (h @ s) / det
    qv = np.cross(s, e1)
    v = ray @ qv / det
    t = (e2 @ qv) / det
    g = (np.abs(det) > 1e-9) & (u > -0.02) & (v > -0.02) & (u + v < 1.02) & (t > 1)
    dep = np.where(g, np.minimum(dep, t), dep)
inside = lambda poly: np.array([cv2.pointPolygonTest(np.array(poly, np.float32), (float(a), float(b)), False) >= 0 for a, b in P0])
pf = inside([(388, 312), (562, 321), (700, 330), (700, 440), (316, 440), (316, 379)])
dep = np.where(pf, (0.9 - H) / ray[:, 2], dep)
gun = inside([(585, 235), (690, 270), (720, 420), (600, 385), (556, 330), (570, 290)])
dep = np.where(gun, 11.6 / ray[:, 0], dep)
bar = inside([(543, 222), (600, 240), (590, 262), (543, 236)])
dep = np.where(bar, (12 + (600 - P0[:, 0]) / 53 * 3.4) / ray[:, 0], dep)
Q0 = E0 + ray * dep[:, None]
print("points on deck / platform / gun", (~pf & ~gun & ~bar).sum(), pf.sum(), gun.sum())
J = np.where(np.isfinite(X[:547, :, 0]).sum(0) >= 15)[0]
F = np.array([k for k in range(0, 547) if np.isfinite(X[k, J, 0]).sum() > 40])
V = X[F][:, J]
ok = np.isfinite(V[..., 0])
fi, ji = np.where(ok)
tt = lambda a: torch.tensor(a, device=D)
obs, fi, ji = tt(V[fi, ji]), tt(fi), tt(ji)
Q0t = tt(Q0[J])
Q = Q0t.clone()
M, E, Ct = tt(M0), tt(E0), tt(C)
cam = torch.zeros(len(F), 6, device=D)
nF, nJ = len(F), len(J)
st = 0.35
rayn = tt(ray[J] / np.linalg.norm(ray[J], axis=1)[:, None])
sr = tt(np.where(gun | bar, 1.2, 0.45)[J])
Prior = torch.eye(3, device=D)[None] / 0.05**2 + (1 / sr**2 - 1 / 0.05**2)[:, None, None] * rayn[:, :, None] * rayn[:, None, :]


def rodr(w, x):
    t = torch.sqrt((w * w).sum() + 1e-16)
    k = w / t
    return x * torch.cos(t) + torch.linalg.cross(k, x) * torch.sin(t) + k * (k @ x) * (1 - torch.cos(t))


def proj(c, p):
    x = rodr(c[:3], M @ (p - E - c[3:]))
    return x[:2] / x[2] * f + Ct


full = torch.func.vmap(proj, (0, 0))
jac = torch.func.vmap(torch.func.jacrev(proj, (0, 1)), (0, 0))


def cost(cam, Q):
    r = full(cam[fi], Q[ji]) - obs
    e = (r * r).sum(1)
    d = Q - Q0t
    return torch.log1p(e).sum() + ((cam[:, 3:] / st) ** 2).sum() + torch.einsum("ji,jik,jk->", d, Prior, d), r, e


lam = 1e-3
c, r, e = cost(cam, Q)
t0 = time.time()
eye6 = torch.arange(nF, device=D)
for it in range(40):
    Jc, Jp = jac(cam[fi], Q[ji])
    w = (1 / (1 + e))[:, None, None]
    Hcc = torch.zeros(nF, 6, 6, device=D).index_add_(0, fi, (Jc * w).transpose(1, 2) @ Jc)
    Hpp = torch.zeros(nJ, 3, 3, device=D).index_add_(0, ji, (Jp * w).transpose(1, 2) @ Jp) + Prior
    bc = torch.zeros(nF, 6, device=D).index_add_(0, fi, -((Jc * w).transpose(1, 2) @ r[..., None])[..., 0])
    bp = torch.zeros(nJ, 3, device=D).index_add_(0, ji, -((Jp * w).transpose(1, 2) @ r[..., None])[..., 0]) - torch.einsum(
        "jik,jk->ji", Prior, Q - Q0t
    )
    Hcc[:, 3:, 3:] += torch.eye(3, device=D) / st**2
    bc[:, 3:] -= cam[:, 3:] / st**2
    W = (
        torch.zeros(nF * nJ, 6, 3, device=D)
        .index_add_(0, fi * nJ + ji, (Jc * w).transpose(1, 2) @ Jp)
        .view(nF, nJ, 6, 3)
        .permute(0, 2, 1, 3)
        .reshape(nF * 6, nJ, 3)
    )
    while True:
        Hi = torch.linalg.inv(Hpp + lam * torch.diag_embed(torch.diagonal(Hpp, dim1=1, dim2=2)))
        BB = torch.zeros(nF, 6, nF, 6, device=D)
        BB[eye6, :, eye6, :] = Hcc + lam * torch.diag_embed(torch.diagonal(Hcc, dim1=1, dim2=2))
        EH = torch.einsum("njk,jkl->njl", W, Hi)
        S = BB.reshape(nF * 6, nF * 6) - EH.reshape(nF * 6, -1) @ W.reshape(nF * 6, -1).T
        dx = torch.linalg.solve(S, bc.reshape(-1) - torch.einsum("njk,jk->n", EH, bp))
        dp = torch.einsum("jkl,jl->jk", Hi, bp - torch.einsum("njk,n->jk", W, dx))
        c2, Q2 = cam + dx.view(nF, 6), Q + dp
        k, r1, e1 = cost(c2, Q2)
        if k < c or lam > 1e6:
            break
        lam *= 8
    if lam > 1e6:
        break
    dc = float((c - k) / c)
    cam, Q, c, r, e = c2, Q2, k, r1, e1
    lam = max(lam / 5, 1e-9)
    if it % 5 == 0 or dc < 1e-6:
        print(it, "cost", round(float(c), 1), "median error px", round(float(e.sqrt().median()), 3), round(time.time() - t0, 1), "s", flush=True)
    if dc < 1e-6:
        break
print(
    "points moved along the ray m: median",
    float(((Q - Q0t) * rayn).sum(1).abs().median()).__round__(3),
    "95%",
    float(((Q - Q0t) * rayn).sum(1).abs().quantile(0.95)).__round__(2),
)
pose = np.full((1301, 6), np.nan)
pose[F] = cam.cpu().numpy()
err = np.full(1301, np.nan)
num = np.zeros(1301, int)
for i, k in enumerate(F):
    s = fi == i
    err[k] = float(e[s].sqrt().median())
    num[k] = int(s.sum())
Qa = Q0.copy()
Qa[J] = Q.cpu().numpy()
hz = np.load(R + "ref/allH.npz")
Hh, n, eh = hz["H"], hz["n"], hz["e"]
Pq = tt(Qa)
last = tt(pose[546])
jc = torch.func.vmap(torch.func.jacrev(proj, 0), (None, 0))
fp = torch.func.vmap(proj, (None, 0))
for k in range(547, 1301):
    o = []
    ii = []
    g = np.isfinite(X[k, :, 0])
    if np.isfinite(Hh[k, 0, 0]) and n[k] > 12:
        u = np.c_[P0, np.ones(len(P0))] @ np.linalg.inv(Hh[k]).T
        u = u[:, :2] / u[:, 2:]
        s = (u[:, 0] > 3) & (u[:, 0] < 622) & (u[:, 1] > 3) & (u[:, 1] < 356)
        u = u[s][::4]
        o.append(u)
        ii.append(np.where(s)[0][::4])
    if not o or len(o[0]) < 8:
        continue
    o, ii = tt(np.concatenate(o)), tt(np.concatenate(ii))
    cc = last.clone()
    s2 = max(1.0, eh[k]) ** 2 * (1 if n[k] > 60 else 4)
    for it in range(25):
        rr = fp(cc, Pq[ii]) - o
        Jc = jc(cc, Pq[ii])
        w = 1 / (s2 + (rr * rr).sum(1))
        Hx = torch.einsum("nij,nik,n->jk", Jc, Jc, w)
        bx = -torch.einsum("nij,ni,n->j", Jc, rr, w)
        Hx[3:, 3:] += torch.eye(3, device=D) * 4 / st**2
        bx[3:] -= (cc[3:]) * 4 / st**2
        dx = torch.linalg.solve(Hx + 1e-9 * torch.eye(6, device=D), bx)
        cc = cc + dx
        if float(dx.abs().max()) < 1e-7:
            break
    pose[k] = cc.cpu().numpy()
    err[k] = float((fp(cc, Pq[ii]) - o).norm(dim=1).median())
    num[k] = n[k]
print("second half frames with a pose", int(np.isfinite(pose[547:, 0]).sum()), "median misfit px", np.nanmedian(err[547:]).round(2))
np.savez(R + "ref/pose.npz", pose=pose, err=err, num=num, M0=M0, E0=E0, f=f, Q=Qa, P0=P0, gun=gun, pf=pf)
