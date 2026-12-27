"""Pictures of the flying whitewater: every clump becomes many small drops (the same ones in every frame), lit through the cloud from above, painted in layers by distance. layers(npz, eye, A, W, H, Z) -> [(optical thickness, light, distance)] far -> near"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, torch, torch.nn.functional as TF

D = "cuda"
TB = None


def table():
    global TB
    if TB is None:
        g = torch.Generator(device=D).manual_seed(11)
        TB = torch.randn(1 << 20, 4, generator=g, device=D)
    return TB


def blurk(a, s):
    r = int(np.ceil(3 * s))
    x = torch.arange(-r, r + 1, device=D).float()
    k = torch.exp(-0.5 * (x / s) ** 2)
    k = k / k.sum()
    c = a.shape[1]
    a = TF.conv2d(TF.pad(a, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return TF.conv2d(TF.pad(a, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def light_grid(P, area, L, h=0.4, sig=0.20, floor=0.40):  # P relative to the box corner; share of the sky that reaches every place through the cloud
    n = [int(np.ceil(q / h)) + 3 for q in L]
    g = P / h + 1.0
    i = torch.floor(g).long()
    f = g - i
    v = torch.zeros(n[0] * n[1] * n[2], device=D)
    lim = torch.tensor(n, device=D)
    ok = ((i >= 0) & (i < lim - 1)).all(1)
    i, f, a = i[ok], f[ok], area[ok]
    for c in range(8):
        o = torch.tensor([c & 1, (c >> 1) & 1, (c >> 2) & 1], device=D)
        w = (torch.where(o > 0, f, 1 - f)).prod(1)
        j = i + o
        v.index_add_(0, (j[:, 0] * n[1] + j[:, 1]) * n[2] + j[:, 2], a * w)
    v = v.view(*n) / h**3
    out = torch.zeros_like(v)
    nz = n[2]
    for dx, dy, wt in ((0, 0, 0.36), (1, 0, 0.16), (-1, 0, 0.16), (0, 1, 0.16), (0, -1, 0.16)):
        ln = h * (2**0.5 if dx or dy else 1.0)
        acc = torch.zeros(n[0], n[1], device=D)
        E = torch.zeros_like(v)
        for k in range(nz - 1, -1, -1):
            t = v[:, :, k] * ln
            E[:, :, k] = acc + 0.5 * t
            acc = acc + t
            acc = torch.roll(acc, (dx, dy), (0, 1)) if dx or dy else acc
        out += wt * torch.exp(-sig * E)
    return floor + (1 - floor) * out, h, n


def sample(G, h, n, P):
    g = P / h + 1.0
    q = torch.stack([(g[:, 2] + 0.5) / n[2], (g[:, 1] + 0.5) / n[1], (g[:, 0] + 0.5) / n[0]], 1) * 2 - 1
    return TF.grid_sample(G[None, None], q[None, None, None], align_corners=False, padding_mode="border")[0, 0, 0, 0]


EXPO, BLUR = 1 / 120.0, 1 / 55.0  # exposure of the phone in seconds


def layers(z, eye, A, W, H, Z, vship=(0, 0, 0), budget=11e6, gain=1.0, mist=1.0, near=0.45, fpx=506.6, soft=0.90):
    if "da" not in z.files:
        return []
    budget *= float(os.environ.get("BUD", "1"))
    T = table()
    L = z["L"].astype(float)
    o = z["o"].astype(float)
    tt = lambda a: torch.tensor(a, device=D)
    k_ = W / 626
    F = fpx * k_
    cx, cy = 312.5 * k_, 179.5 * k_
    At = tt(A.astype(np.float32))
    E = tt((eye - o).astype(np.float32))
    S = []
    P = tt((z["dp"].astype(np.float64) / 65535 * L).astype(np.float32))
    V = tt(z["dv"].astype(np.float32) * 0.2)
    r = tt(z["dr"].astype(np.float32) * 0.0002)
    age = tt(z["da"].astype(np.float32) * 0.03)
    ident = tt(z["di"].astype(np.int64))
    green = tt((z["dk"] == 2).astype(np.float32)) if "dk" in z.files else 0 * r
    area = 24 * np.pi * r**2 * torch.exp(-((age / 3.2) ** 2)) * gain
    LIFE = 3.6 - 1.5 * float(np.interp(float(z["f"]), [600, 660], [0, 1]))
    M = tt((z["mp"].astype(np.float64) / 65535 * L).astype(np.float32))
    mr = tt(z["mr"].astype(np.float32))
    ma = tt(z["ma"].astype(np.float32))
    mm = (0.42 / (0.35 + mr)) ** 2 * (ma / 0.12).clamp(0, 1) * ((LIFE - ma) / (LIFE * 0.72)).clamp(0, 1)
    marea = (
        mm
        * mr**2
        * 1.9
        * mist
        * float(
            np.interp(
                float(z["f"]),
                [600, 660, 838, 880, 905, 928, 950, 968, 985, 1170, 1180, 1240, 1255],
                [1, 0.38, 0.010, 0.014, 0.020, 0.05, 0.05, 0.015, 0.02, 0.09, 0.11, 0.11, 0.15],
            )
        )
    )

    def crowd(p, hh, n0):  # 0 for a clump on its own, 1 inside a dense cloud
        if len(p) == 0:
            return torch.zeros(0, device=D)
        m = [int(np.ceil(a / hh)) + 3 for a in L]
        i = (p / hh).long() + 1
        j = (i[:, 0].clamp(0, m[0] - 1) * m[1] + i[:, 1].clamp(0, m[1] - 1)) * m[2] + i[:, 2].clamp(0, m[2] - 1)
        c = torch.bincount(j, minlength=m[0] * m[1] * m[2]).float().view(1, 1, *m)
        c = TF.avg_pool3d(TF.avg_pool3d(c, 3, 1, 1), 3, 1, 1)
        g = p / hh + 1.0
        q = torch.stack([g[:, 2] / m[2], g[:, 1] / m[1], g[:, 0] / m[0]], 1) * 2 - 1
        c = TF.grid_sample(c, q[None, None, None], align_corners=False, padding_mode="border")[0, 0, 0, 0] * 27
        return (c / (c + n0)).clamp(0, 1)

    cr = crowd(P, 0.5, 30.0)
    area = area * (0.12 + 0.88 * cr)
    hero = float(np.interp(float(z["f"]), [519, 524, 548, 558], [0, 1, 1, 0]))
    green = (green * torch.exp(-age / 0.5) * 0.55 + hero * 0.20 * torch.exp(-age / 0.9)).clamp(max=0.75) * cr
    marea = marea * (0.10 + 0.90 * crowd(M, 1.0, 14.0))
    G, h, n = light_grid(torch.cat([P, M]), torch.cat([area, marea]), L)

    def cam(p):
        q = (p - E) @ At.T
        return q

    q = cam(P)
    zc = q[:, 2]
    mg = 1.2
    ok = (zc > near) & (q[:, 0].abs() < zc * 0.66 + mg) & (q[:, 1].abs() < zc * 0.40 + mg)
    P, V, r, age, ident, area, green, cr = [a[ok] for a in (P, V, r, age, ident, area, green, cr)]
    N = len(P)
    if N:
        nr = (cam(P)[:, 2] / 11.0).clamp(0, 1) ** 1.5
        lit = sample(G, h, n, P)
        K = int(np.clip(budget / N, 6, 140))
        sp = 0.05 + 0.20 * age.clamp(max=3.0) ** 0.8
        vn = V.norm(dim=1, keepdim=True).clamp(min=0.1)
        Vh = V / vn
        st = 0.10 + 0.012 * vn[:, 0]
        Vr = V - torch.tensor(np.asarray(vship, np.float32), device=D)
        NS = 8
        K = max(K // NS, 1) * NS
        js = (torch.arange(NS, device=D) - (NS - 1) / 2)[None, :, None] * (EXPO / NS)
        for b in range(0, K // NS):  # one small drop of every clump at a time, drawn as a streak of its way during the exposure
            idx = (ident * 61 + b * 7919) & ((1 << 20) - 1)
            t = T[idx]
            p = P + sp[:, None] * t[:, :3] + Vh * (t[:, 3:] * st[:, None])
            v = Vr * (1.0 + 0.10 * t[:, 1:2]) + 0.6 * t[:, :3]
            q4 = p[:, None] + v[:, None] * js
            rr = 0.7 * r * torch.exp(0.35 * t[:, 0])
            S.append(
                (
                    cam(q4.view(-1, 3)),
                    rr[:, None].expand(-1, NS).reshape(-1),
                    (area * (1 - soft * cr) * (0.35 + 0.65 * cr) * nr / K)[:, None].expand(-1, NS).reshape(-1),
                    lit[:, None].expand(-1, NS).reshape(-1),
                    green[:, None].expand(-1, NS).reshape(-1),
                )
            )
        KS, big = 12, (0.06 + 0.17 * age.clamp(max=3.0) ** 0.8) * 2.0
        wl = torch.exp(0.6 * T[(ident * 131) & ((1 << 20) - 1), 1] - 0.18)  # clumps differ in thickness
        for b in range(0, KS, 4):  # threads: small soft lumps drawn out along the flight
            idx = (ident[:, None] * 97 + 5003 + torch.arange(b, b + 4, device=D)[None] * 6101) & ((1 << 20) - 1)
            t = T[idx]
            p = (
                P[:, None]
                + (big * 0.42)[:, None, None] * t[..., :3]
                + Vh[:, None] * (t[..., 3:] * (st * 2.6 + big * 0.8)[:, None, None])
                + Vr[:, None] * (t[..., 3:] * (0.42 * BLUR))
            )
            S.append(
                (
                    cam(p.view(-1, 3)),
                    (big[:, None] * 0.46 * torch.exp(0.35 * t[..., 1])).reshape(-1),
                    ((area * soft * cr * 0.62 * wl / KS)[:, None] * torch.exp(0.5 * t[..., 2] - 0.125)).reshape(-1),
                    lit[:, None].expand(-1, 4).reshape(-1),
                    green[:, None].expand(-1, 4).reshape(-1),
                )
            )
        S.append((cam(P), big, area * (soft * cr * 0.38 * wl + (1 - soft * cr) * (1 - nr) * cr), lit, green))  # the fine part of a clump: a soft puff
    q = cam(M)
    zc = q[:, 2]
    ok = (zc > 0.7) & (q[:, 0].abs() < zc * 0.66 + mr * 3) & (q[:, 1].abs() < zc * 0.40 + mr * 3)
    if int(ok.sum()):
        S.append((q[ok], mr[ok] * 0.62 * 2.0, marea[ok], 0.42 + 0.58 * sample(G, h, n, M[ok]), 0 * mr[ok]))
    if not S:
        return []
    C, R, Ar, Li, Gr = [torch.cat([s[i] for s in S]) for i in range(5)]
    zc = C[:, 2]
    u = C[:, 0] / zc.clamp(min=0.1) * F + cx
    w = C[:, 1] / zc.clamp(min=0.1) * F + cy
    sg = (R * 0.5 * F / zc.clamp(min=0.1)).clamp(max=420.0)
    ok = (zc > near) & (u > -3 * sg - 2) & (u < W + 3 * sg + 2) & (w > -3 * sg - 2) & (w < H + 3 * sg + 2)
    u, w, sg, zc, Ar, Li, Gr = [a[ok] for a in (u, w, sg, zc, Ar, Li, Gr)]
    tau_ = Ar * (F / zc) ** 2
    edges = np.geomspace(near, 110, 27)
    sl = torch.bucketize(zc, torch.tensor(edges, device=D, dtype=torch.float32)) - 1
    lv = torch.floor(torch.log2((sg / 0.9).clamp(min=1.0))).long().clamp(max=8)
    order = torch.argsort(sl * 16 + lv)
    u, w, sg, tau_, Li, Gr, sl, lv = [a[order] for a in (u, w, sg, tau_, Li, Gr, sl, lv)]
    key = sl * 16 + lv
    uk, cnt = torch.unique_consecutive(key, return_counts=True)
    st = torch.cumsum(cnt, 0) - cnt
    B = {}
    for kk, s0, c0 in zip(uk.tolist(), st.tolist(), cnt.tolist()):
        B.setdefault(kk // 16, []).append((kk % 16, s0, c0))
    out = []
    Zs = torch.where(Z > 0, Z, 1e4 * torch.ones_like(Z))
    for s in sorted(B, reverse=True):
        if s < 0 or s >= len(edges) - 1:
            continue
        tau = torch.zeros(1, 3, H, W, device=D)
        for l, s0, c0 in B[s]:
            e = slice(s0, s0 + c0)
            d = 2**l
            h2, w2 = H // d + 9, W // d + 9
            x, y = (u[e] + 0.5) / d - 0.5 + 4, (w[e] + 0.5) / d - 0.5 + 4
            x0, y0 = torch.floor(x).long(), torch.floor(y).long()
            fx, fy = x - x0, y - y0
            buf = torch.zeros(3, h2 * w2, device=D)
            t0 = tau_[e] / d**2
            li = Li[e]
            gn = Gr[e]
            for dx in (0, 1):
                for dy in (0, 1):
                    xi, yi = x0 + dx, y0 + dy
                    o_ = (xi >= 0) & (yi >= 0) & (xi < w2) & (yi < h2)
                    wt = (fx if dx else 1 - fx) * (fy if dy else 1 - fy) * t0
                    j = (yi * w2 + xi)[o_]
                    buf[0].index_add_(0, j, wt[o_])
                    buf[1].index_add_(0, j, (wt * li)[o_])
                    buf[2].index_add_(0, j, (wt * gn)[o_])
            b2 = buf.view(1, 3, h2, w2)
            b2 = blurk(b2, 0.55 if l == 0 else 1.1)
            c = (
                TF.interpolate(b2[..., 4:, 4:], size=((h2 - 4) * d, (w2 - 4) * d), mode="bilinear", align_corners=False)[..., :H, :W]
                if d > 1
                else b2[..., 4 : 4 + H, 4 : 4 + W]
            )
            tau += c
        a, b = edges[s], edges[s + 1]
        vis = ((Zs - a) / (b - a)).clamp(0, 1)
        t_ = tau[0, 0].clamp(min=1e-6)
        out.append((tau[0, 0] * vis, tau[0, 1] / t_, tau[0, 2] / t_, float(np.sqrt(a * b))))
    return out
