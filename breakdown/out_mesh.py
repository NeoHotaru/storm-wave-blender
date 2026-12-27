"""Water of a frame as a closed surface seen from outside (for the breakdown film): simulated box + long waves around it. python out_mesh.py run frames outdir [cut] [far = sea up to the horizon]  -> ####.npz with verts, tris, foam, air, label (uv), drops"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, os, numpy as np

sys.path.insert(0, (PROJ + "src"))
from wmesh import *

run, fr, out = (
    sys.argv[1],
    [int(q) for q in sys.argv[2].split(",")] if ":" not in sys.argv[2] else list(range(*map(int, sys.argv[2].split(":")))),
    sys.argv[3],
)
os.makedirs(out, exist_ok=True)
w = Water(626)
S = w.S
CUT = "cut" in sys.argv
FAR = "far" in sys.argv
SIDE = 1.0 if "stb" not in sys.argv else -1.0  # cut: the water in front of the ship's middle plane is taken away (SIDE = the side that is cut open)
ship_x = lambda f: float(np.mean([ship(g)[0][0] for g in range(max(f - 45, 0), f + 46, 5)]))  # the block of sea goes along with the ship, evenly


def outer(f, o, n, dx, R=(-70, 190, -120, 120), st=0.6, e=1.2):  # height field of the long waves around the box, hole where the box is
    x0, x1 = o[0] + R[0], o[0] + R[1]
    y0, y1 = o[1] + 29 + R[2], o[1] + 29 + R[3]
    gx, gy = torch.arange(x0, x1, st, device=D), torch.arange(y0, y1, st, device=D)
    X, Y = [t.reshape(-1).float() for t in torch.meshgrid(gx, gy, indexing="ij")]
    L = S.long.at(X, Y, f)
    nx, ny = len(gx), len(gy)
    ins = (X > o[0] + e) & (X < o[0] + n[0] * dx - e) & (Y > o[1] + e) & (Y < o[1] + n[1] * dx - e)
    idx = torch.arange(nx * ny, device=D).view(nx, ny)
    q = torch.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    q = q[~ins[q].all(1)]
    return torch.stack([X, Y, L[0]], 1), q, X - L[3], Y - L[4]


KN = next((int(q[6:]) for q in sys.argv if q.startswith("knife=")), 0)
JOB = [(f, None) for f in fr] if not KN else [(fr[0], i) for i in range(KN)]
for f, kn in JOB:
    fn = f"{HEAVY}full/{run}/w_{f:04d}.npz"
    w.wc = w.cr.frame(f) if w.warp_on and 462 < f < 546 else None
    S.long.warp = w.wc
    phi = w.load(fn)
    S.drift and S.drift.frame(f)
    nx, ny, nz = phi.shape
    Sh, M_ = ship(f)
    yc = float(Sh[1]) + 0.02
    if kn is not None:
        u_ = kn / (KN - 1)
        yc = yc + 29.4 * (1 - u_)  # near side of the block is at + 29.5
    if CUT:
        Yc = float(w.o[1]) + (torch.arange(ny, device=D) + 0.5) * w.dx
        qm = 0.67 * w.dx
        phi = torch.maximum(phi, (SIDE * (Yc - yc)).clamp(-qm, qm)[None, :, None])
    mc = wp.MarchingCubes(nx, ny, nz)
    mc.surface(wp.from_torch((-phi).contiguous()), 0.0)
    V = wp.to_torch(mc.verts).clone()
    T = wp.to_torch(mc.indices).clone().view(-1, 3)
    o = torch.tensor(w.o, device=D).float()
    P = o + (V + 0.5) * w.dx
    Kx = (
        (P[:, 0] > ship_x(f) + 18.8 - 47) & (P[:, 0] < ship_x(f) + 18.8 + 66) & (SIDE * (P[:, 1] - (float(Sh[1]) + 0.02)) > -29.5)
        if CUT
        else torch.ones(len(P), dtype=torch.bool, device=D)
    )
    mg = 2 if CUT or not FAR else int(5.8 / w.dx)
    k = Kx & (V[:, 0] > mg) & (V[:, 0] < nx - 1 - mg) & (V[:, 1] > mg) & (V[:, 1] < ny - 1 - mg) & (V[:, 2] > 1) & (V[:, 2] < nz - 2)
    T = T[k[T].all(1)]
    used = torch.zeros(len(V), dtype=torch.bool, device=D)
    used[T.reshape(-1)] = True
    new = torch.cumsum(used, 0) - 1
    T = new[T]
    P, V = P[used], V[used]
    Xq = P
    if w.wc is not None:
        d_, zl_, _, _ = w.wc.par(P[:, 0], P[:, 1])
        Xq = torch.stack([P[:, 0], P[:, 1], w.wc.old(P[:, 2], d_, zl_)], 1)
    q = (Xq - o) / w.dx
    at = {}
    for g in ("lab", "vel"):
        r = torch.zeros(len(P), 3, device=D)
        wp.launch(
            k_attr,
            len(P),
            [W3(Xq), V3(w.o), w.dx, wp.from_torch(w.wt.contiguous()), wp.from_torch(w.G[g].contiguous(), dtype=wp.vec3), W3(r)],
            device=DEV,
        )
        at[g] = r
    wp.synchronize_device(DEV)
    g2 = torch.stack([(q[:, 1]) / ny * 2 - 1, (q[:, 0]) / nx * 2 - 1], -1)[None, None]
    Lb = TF.grid_sample(w.lin[None], g2, align_corners=False, padding_mode="border")[0, :, 0]
    wl = TF.grid_sample(w.wl[None, None], g2, align_corners=False, padding_mode="border")[0, 0, 0]
    lx = P[:, 0] + at["lab"][:, 0] * wl - Lb[3] * (1 - wl)
    ly = P[:, 1] + at["lab"][:, 1] * wl - Lb[4] * (1 - wl)
    air = at["lab"][:, 2].clamp(0, 1)
    Po, Qo, ox, oy = outer(f, w.o, (nx, ny), w.dx, e=6.6 if FAR and not CUT else 1.2)
    cutf = torch.zeros(len(P) + len(Po), device=D)
    kg = torch.tensor([0.06, 0.24, 0.40, 0.24, 0.06], device=D)
    as_ = w.air[None, None]
    as_ = TF.conv3d(TF.pad(as_, (2, 2, 0, 0, 0, 0), mode="replicate"), kg.view(1, 1, 1, 1, 5))
    as_ = TF.conv3d(TF.pad(as_, (0, 0, 2, 2, 0, 0), mode="replicate"), kg.view(1, 1, 1, 5, 1))
    as_ = TF.conv3d(TF.pad(as_, (0, 0, 0, 0, 2, 2), mode="replicate"), kg.view(1, 1, 5, 1, 1))
    a3 = TF.grid_sample(
        as_,
        torch.stack([(q[:, 2]) / nz * 2 - 1, (q[:, 1]) / ny * 2 - 1, (q[:, 0]) / nx * 2 - 1], -1)[None, None, None],
        align_corners=False,
        padding_mode="border",
    )[0, 0, 0, 0]
    if FAR and not CUT:  # the same long waves on to the horizon, coarse, a little lower where the two grids overlap
        for r0, r1, st in ((0.0, 420.0, 3.0), (415.0, 1800.0, 12.0)):
            cx, cy = float(w.o[0]) + 60.0, float(w.o[1]) + 29.0
            gx, gy = torch.arange(cx - r1, cx + r1, st, device=D), torch.arange(cy - r1, cy + r1, st, device=D)
            X, Y = [t_.reshape(-1).float() for t_ in torch.meshgrid(gx, gy, indexing="ij")]
            L_ = S.long.at(X, Y, f)
            a_, b_ = len(gx), len(gy)
            hole = (
                ((X > float(w.o[0]) - 66) & (X < float(w.o[0]) + 186) & (Y > cy - 116) & (Y < cy + 116))
                if r0 == 0
                else ((X - cx).abs() < r0 - 12) & ((Y - cy).abs() < r0 - 12)
            )
            ii = torch.arange(a_ * b_, device=D).view(a_, b_)
            qf = torch.stack([ii[:-1, :-1], ii[1:, :-1], ii[1:, 1:], ii[:-1, 1:]], -1).reshape(-1, 4)
            qf = qf[~hole[qf].all(1)]
            Qo = torch.cat([Qo, qf + len(Po)])
            Po = torch.cat([Po, torch.stack([X, Y, L_[0] - 0.12], 1)])
            ox, oy = torch.cat([ox, X - L_[3]]), torch.cat([oy, Y - L_[4]])
        s_ = phi < 0
        kt = nz - 1 - s_.flip(2).int().argmax(2)
        kt = kt.clamp(0, nz - 2)
        pa, pb = phi.gather(2, kt[..., None])[..., 0], phi.gather(2, kt[..., None] + 1)[..., 0]
        Ht = float(w.o[2]) + (kt + 0.5 + (pa / (pa - pb - 1e-9)).clamp(0, 1)) * w.dx
        Ht = TF.avg_pool2d(TF.pad(Ht[None, None], (3, 3, 3, 3), mode="replicate"), 7, 1)[0, 0]  # top of the water in every column of the box
        xc, yc_ = Po[:, 0].clamp(float(w.o[0]) + 5.6, float(w.o[0]) + nx * w.dx - 5.6), Po[:, 1].clamp(
            float(w.o[1]) + 5.6, float(w.o[1]) + ny * w.dx - 5.6
        )
        dd = torch.hypot(Po[:, 0] - xc, Po[:, 1] - yc_)
        gq = torch.stack([(yc_ - float(w.o[1])) / (ny * w.dx) * 2 - 1, (xc - float(w.o[0])) / (nx * w.dx) * 2 - 1], -1)[None, None]
        Hc = TF.grid_sample(Ht[None, None], gq, align_corners=False, padding_mode="border")[0, 0, 0]
        Po[:, 2] += (Hc - S.long.at(xc, yc_, f)[0]) * torch.exp(-((dd / 17.0) ** 2)) - 0.004
        zq = (Hc - 0.12 - float(w.o[2])) / (nz * w.dx) * 2 - 1
        ao = TF.grid_sample(as_, torch.stack([zq, gq[0, 0, :, 0], gq[0, 0, :, 1]], -1)[None, None, None], align_corners=False, padding_mode="border")[
            0, 0, 0, 0
        ] * torch.exp(-((dd / 13.0) ** 2))
        gb = torch.stack([(P[:, 1] - float(w.o[1])) / (ny * w.dx) * 2 - 1, (P[:, 0] - float(w.o[0])) / (nx * w.dx) * 2 - 1], -1)[None, None]
        hb = TF.grid_sample(Ht[None, None], gb, align_corners=False, padding_mode="border")[0, 0, 0]
        eb = torch.minimum(
            torch.minimum(P[:, 0] - P[:, 0].min(), P[:, 0].max() - P[:, 0]), torch.minimum(P[:, 1] - P[:, 1].min(), P[:, 1].max() - P[:, 1])
        )
        wb = (1 - ss(eb / 2.4)) * ((P[:, 2] - hb).abs() < 0.8)
        P[:, 2] = (
            P[:, 2] + (hb - P[:, 2]) * wb
        )  # towards its edge the box takes the smoothed height that the sea around it has: no step where the two meet; the great wave runs out softly beside the box; the last metres at the walls, where the simulation is led by the long waves, are left out
        cutf = torch.zeros(len(P) + len(Po), device=D)
    if CUT:
        cutf[: len(P)] = 1 - ss(((P[:, 1] - yc).abs() - 0.10) / 0.16)
        Xs = ship_x(f) + 18.8
        c4 = Po[Qo]
        kq = (
            (SIDE * (c4[:, :, 1] - yc) < 0.3).all(1)
            & (SIDE * (c4[:, :, 1] - (float(Sh[1]) + 0.02)) > -29.5).all(1)
            & (c4[:, :, 0] > Xs - 47).all(1)
            & (c4[:, :, 0] < Xs + 66).all(1)
        )
        Qo = Qo[kq]
        gx = torch.arange(Xs - 47.4, Xs + 66.4, 0.6, device=D)
        ky = (gx < float(w.o[0]) + 1.9) | (gx > float(w.o[0]) + nx * w.dx - 1.9)
        Lz = S.long.at(gx, 0 * gx + yc, f)[0]
        zz = torch.linspace(0, 1, 24, device=D)
        low = float(w.o[2]) + 0.5
        Pw = torch.stack([gx[:, None].expand(-1, 24), 0 * gx[:, None].expand(-1, 24) + yc, Lz[:, None] * (1 - zz) + low * zz], -1).reshape(-1, 3)
        ii = torch.arange(len(gx) * 24, device=D).view(-1, 24)
        qw = torch.stack([ii[:-1, :-1], ii[1:, :-1], ii[1:, 1:], ii[:-1, 1:]], -1)
        qw = qw[ky[:-1] & ky[1:]].reshape(-1, 4) + len(Po)
        Po = torch.cat([Po, Pw])
        Qo = torch.cat([Qo, qw])
        ox = torch.cat([ox, Pw[:, 0]])
        oy = torch.cat([oy, Pw[:, 1]])
        cutf = torch.cat([cutf, torch.ones(len(Pw), device=D)])
    lx, ly = torch.cat([lx, ox]), torch.cat([ly, oy])
    m = len(P)
    if S.drift:
        lx, ly = S.drift(lx, ly)
    C = torch.zeros(len(lx), device=D)
    B = torch.zeros(len(lx), device=D)
    for mp, a, b in w.maps:
        if a <= f < b:
            r_ = mp.at(f, lx, ly)
            C, B = r_[3], r_[1]
    z = w.z
    L = z["L"].astype(float)
    dp = z["dp"].astype(np.float64) / 65535 * L + w.o
    T2 = torch.cat([Qo[:, [0, 1, 2]], Qo[:, [0, 2, 3]]]) + m
    V_ = torch.cat([P, Po])
    org = np.array([float(w.o[0]) + 30.0, 0.0, 0.0])
    np.savez(
        f"{out}/{f if kn is None else kn:04d}.npz",
        v=(V_.cpu().numpy() - org).astype(np.float32),
        t=torch.cat([T, T2]).cpu().numpy().astype(np.int32),
        nbox=m,
        foam=C.cpu().numpy().astype(np.float16),
        bub=B.cpu().numpy().astype(np.float16),
        air=torch.cat([torch.maximum(air * (1 - cutf[: len(P)]), a3), ao if FAR and not CUT else 0 * ox]).cpu().numpy().astype(np.float16),
        cut=cutf.cpu().numpy().astype(np.float16),
        yc=yc,
        lab=torch.stack([lx, ly], 1).cpu().numpy().astype(np.float32),
        dp=(dp - org).astype(np.float32),
        dr=z["dr"].astype(np.float32) * 0.0002,
        dv=z["dv"].astype(np.float32) * 0.2,
        org=org,
    )
    print(
        f,
        "box verts",
        m,
        "all",
        len(V_),
        "tris",
        len(T) + len(T2),
        "drops",
        len(dp),
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "GB",
        flush=True,
    )
