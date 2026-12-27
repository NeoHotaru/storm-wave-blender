"""Sea surface of a frame as a mesh with one vertex per picture point: long waves + short waves + foam + colour from inside the water. Coordinates relative to the eye, world axes. python mesh.py f,f,... [width]  -> heavy/geo/sea_####.npz"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import sys, time, os, numpy as np

sys.path.insert(0, (PROJ + "src"))
from sea import *
from scipy.spatial.transform import Rotation as Ro
from scipy.interpolate import CubicSpline

mo = waves.mo
SP = {n: CubicSpline(mo["q"], mo[n]) for n in ("X", "Y", "Z", "yaw", "pitch", "roll")}
T_ = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
FPX = float(mo["f"])
FX = np.load((PROJ + "ref/camfix.npz"))


def ship(f):
    g = [float(SP[n](f)) for n in ("X", "Y", "Z", "yaw", "pitch", "roll")]
    cy, sy, cp, sp, cr, sr = np.cos(g[3]), np.sin(g[3]), np.cos(g[4]), np.sin(g[4]), np.cos(g[5]), np.sin(g[5])
    return np.array(g[:3]), np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]]) @ np.array(
        [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
    )


def cam(f):
    S, M = ship(f)
    c = np.array([np.interp(f, mo["q"], mo["cam"][:, j]) for j in range(6)])
    A = Ro.from_rotvec(c[:3]).as_matrix() @ mo["M0"]
    A = Ro.from_rotvec([np.interp(f, FX["f"], FX["v"][:, j]) for j in range(3)]).as_matrix().T @ A
    import seacam

    A = seacam.jolt(f) @ A
    return S + M @ (mo["E0"] + c[3:] - mo["G"]), A @ M.T, S, M  # eye, rows right/down/forward in world axes


class Foam:  # exact share of foam: the threshold picture is cut at 13 levels first and averaged afterwards
    CK = (0.0, 0.012, 0.025, 0.045, 0.075, 0.12, 0.18, 0.26, 0.36, 0.5, 0.66, 0.83, 1.0)

    def __init__(s, name="foamT"):
        t = torch.tensor(np.load(f"{HEAVY}tex/{name}.npy").astype(np.float32) / 65535, device=D)
        s.L = 40.96
        s.ck = torch.tensor(s.CK, device=D)
        s.m = [[] for _ in range(11)]
        for c in s.CK:
            h = min(0.05, 0.7 * c + 0.008)
            a = ((c - t) / h + 0.5).clamp(0, 1) if 0 < c < 1 else torch.full_like(t, float(c > 0))
            a = a * (c / a.mean().clamp(min=1e-6)) if 0 < c < 0.3 else a
            q = a.clamp(0, 1)[None, None]
            for l in range(11):
                s.m[l].append((q[0, 0] * 255).round().to(torch.uint8))
                q = TF.avg_pool2d(q, 2)
        s.m = [torch.stack(q).reshape(-1) for q in s.m]

    def alpha(s, x, y, c, foot, sharp=None):  # share of foam in a picture point for coverage c
        lev = torch.log2((foot / (s.L / 4096)).clamp(min=1.0)).clamp(max=9.99)
        out = torch.zeros(len(x), device=D)
        c = c.clamp(0, 1)
        k = (torch.searchsorted(s.ck, c.contiguous(), right=True) - 1).clamp(0, len(s.CK) - 2)
        wk = (c - s.ck[k]) / (s.ck[k + 1] - s.ck[k])
        for l in range(11):
            w = (1 - (lev - l).abs()).clamp(min=0)
            i = torch.where(w > 0)[0]
            if len(i) == 0:
                continue
            n = 4096 >> l
            u, v = [(a[i] / s.L - torch.floor(a[i] / s.L)) * n - 0.5 for a in (x, y)]
            u0, v0 = torch.floor(u), torch.floor(v)
            fu, fv = u - u0, v - v0
            u0, v0 = u0.long(), v0.long()
            ki, wi = k[i], wk[i]
            r = 0
            for a in (0, 1):
                for b in (0, 1):
                    j = torch.remainder(u0 + a, n) * n + torch.remainder(v0 + b, n)
                    r = r + (fu if a else 1 - fu) * (fv if b else 1 - fv) * (
                        s.m[l][ki * n * n + j].float() * (1 - wi) + s.m[l][(ki + 1) * n * n + j].float() * wi
                    )
            out[i] += w[i] * r / 255
        return out


def lookup(m, o, h, x, y, mode="bilinear"):
    u = ((x - o[0]) / h + 0.5) / m.shape[1] * 2 - 1
    v = ((y - o[1]) / h + 0.5) / m.shape[2] * 2 - 1
    return TF.grid_sample(m[None], torch.stack([v, u], -1)[None, None], mode=mode, padding_mode="border", align_corners=False)[0, :, 0]


class Sea:
    def __init__(s, W=1920):
        s.W, s.H, s.pad = W, round(W * 360 / 626 / 2) * 2, 10
        s.long, s.short, s.foam = LongT(), Short(), Foam()
        r = torch.Generator(device=D).manual_seed(3)
        n = torch.randn(1, 1, 256, 256, generator=r, device=D)
        s.big = [
            TF.interpolate(TF.pad(n[..., :k, :k], (2, 2, 2, 2), mode="circular"), scale_factor=4, mode="bicubic")[..., 8:-8, 8:-8] for k in (32, 64)
        ]

    def slow(s, x, y, L, i=0):
        m = s.big[i]
        u, v = [((a / L - torch.floor(a / L)) * 2 - 1) for a in (x, y)]
        return TF.grid_sample(m, torch.stack([v, u], -1)[None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, 0, 0]

    def rays(s, f):
        eye, A, S, M = cam(f)
        k = s.W / 626
        W, H = s.W + 2 * s.pad, s.H + 2 * s.pad
        v, u = torch.meshgrid(torch.arange(H, device=D).float() - s.pad, torch.arange(W, device=D).float() - s.pad, indexing="ij")
        d = torch.stack([(u - (312.5 * k + (k - 1) / 2)) / (FPX * k), (v - (179.5 * k + (k - 1) / 2)) / (FPX * k), torch.ones_like(u)], -1)
        return eye, A, d @ T_(A), W, H, k

    def hit(s, f, d, eye, far=1500.0):  # ray against the long waves: distance along the flat direction
        o0 = (eye[0] - 40, eye[1] - 220)
        m0 = s.long.map(*o0, 1060, 1100, 0.4, f)
        o1 = (eye[0] - 40, eye[1] - 1200)
        m1 = s.long.map(*o1, 1000, 1500, 1.6, f)
        dh = d[:, :2].norm(dim=1).clamp(min=1e-6)
        dx, dy, dz = d[:, 0] / dh, d[:, 1] / dh, d[:, 2] / dh
        t = torch.full((len(d),), 3.0, device=D)
        lo = t.clone()
        act = torch.arange(len(d), device=D)
        hit = torch.zeros(len(d), dtype=torch.bool, device=D)
        E = [float(e) for e in eye]

        def ht(t, i):
            x, y = E[0] + t * dx[i], E[1] + t * dy[i]
            n = t < 170
            e = torch.empty_like(t)
            e[n] = lookup(m0[:1], o0, 0.4, x[n], y[n])[0]
            e[~n] = lookup(m1[:1], o1, 1.6, x[~n], y[~n])[0]
            return E[2] + t * dz[i] - e

        for it in range(260):
            h = ht(t[act], act)
            w = h < 0
            hit[act[w]] = True
            act = act[~w]
            h = h[~w]
            if len(act) == 0:
                break
            lo[act] = t[act]
            st = (0.3 * h.clamp(min=0.04) / (0.35 - dz[act]).clamp(min=0.05)).clamp(0.05, 14.0)
            st = torch.where(t[act] > 170, st.clamp(min=0.8), st)
            t[act] = t[act] + st
            act = act[t[act] < far]
        i = torch.where(hit)[0]
        a, b = lo[i], t[i]
        for _ in range(14):
            m = (a + b) / 2
            w = ht(m, i) < 0
            b = torch.where(w, m, b)
            a = torch.where(w, a, m)
        t[i] = b
        return t, hit, dx, dy, (m0, o0, m1, o1)

    def shade(s, f, X, Y, dist, vdir, long):  # everything that depends on the place on the water: X, Y Eulerian
        eta, sx, sy, ox, oy = long
        lx, ly = X - ox, Y - oy
        lx, ly = s.drift(lx, ly) if getattr(s, "drift", None) else (lx, ly)
        n0 = torch.stack([-sx, -sy, torch.ones_like(sx)], 1)
        n0 = n0 / n0.norm(dim=1, keepdim=True)
        ci = -(n0 * vdir).sum(1)
        lat = dist / (FPX * s.W / 626)
        foot = lat * (1 / ci.clamp(0.08, 1.0)) ** 0.75
        q, left = s.short.at(lx, ly, foot)
        e, Dx, Dy, hx, hy, Jxx, Jxy, Jyy = q
        P = torch.stack([X + Dx, Y + Dy, eta + e], 1)
        a = torch.stack([1 + Jxx, Jxy, sx + hx], 1)
        b = torch.stack([Jxy, 1 + Jyy, sy + hy], 1)
        n = torch.linalg.cross(a, b)
        n = n / n.norm(dim=1, keepdim=True)
        jac = (1 + Jxx) * (1 + Jyy) - Jxy**2
        return P, n, foot, left, jac, lx, ly

    def body(s, n, vdir, z, fb):  # light coming out of deep water: ambient scattering, greener where bubbles stand
        up = (n[:, 2] * 0.5 + 0.5).clamp(0, 1)
        ci = (-(n * vdir).sum(1)).clamp(0, 1)
        deep = torch.tensor([0.0125, 0.036, 0.066], device=D)
        teal = torch.tensor([0.055, 0.165, 0.195], device=D)
        c = deep[None] * (0.55 + 0.6 * up)[:, None]
        return c + (teal - deep)[None] * fb[:, None]

    def coverage(s, f, lx, ly, jac, eta, sx):
        b = 0.035 + 0.03 * s.slow(lx, ly, 230.0, 0) + 0.02 * s.slow(lx, ly, 97.0, 1)
        cap = torch.clamp((0.62 - jac) / 0.5, 0, 1)
        return (b.clamp(min=0.004) + 0.8 * cap + 0.05 * torch.clamp(-sx - 0.25, 0, 1)).clamp(0, 1)

    def frame(s, f):
        s.short.frame(f)
        eye, A, d, W, H, k = s.rays(f)
        d = d.reshape(-1, 3)
        t, hit, dx, dy, maps = s.hit(f, d, eye)
        i = torch.where(hit)[0]
        X, Y = float(eye[0]) + t[i] * dx[i], float(eye[1]) + t[i] * dy[i]
        L = s.long.at(X, Y, f)
        vd = d[i] / d[i].norm(dim=1, keepdim=True)
        dist = t[i] / vd[:, :2].norm(dim=1)
        P, n, foot, left, jac, lx, ly = s.shade(f, X, Y, dist, vd, L)
        c = s.coverage(f, lx, ly, jac, L[0], L[1])
        al = s.foam.alpha(lx, ly, c, foot)
        fb = (0.05 + 0.5 * c).clamp(0, 0.8)
        body = s.body(n, vd, P[:, 2], fb)
        rough = torch.sqrt((left * 2).clamp(min=0.0016)).clamp(max=0.6)
        idx = torch.full((W * H,), -1, dtype=torch.long, device=D)
        idx[i] = torch.arange(len(i), device=D)
        g = idx.view(H, W)
        q = torch.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
        q = q[(q >= 0).all(1)]
        E = T_(eye)
        return dict(P=(P - E), n=n, body=body, foam=al, rough=torch.sqrt(rough), quads=q.int(), eye=eye, A=A)


def save(m, fn):
    np.savez(
        fn,
        **{
            k: (v.cpu().numpy().astype(np.float32) if torch.is_tensor(v) and v.is_floating_point() else v.cpu().numpy() if torch.is_tensor(v) else v)
            for k, v in m.items()
        },
    )


if __name__ == "__main__":
    os.makedirs((HEAVY + "geo"), exist_ok=True)
    S = Sea(int(sys.argv[2]) if len(sys.argv) > 2 else 1920)
    for f in map(int, sys.argv[1].split(",")):
        t = time.time()
        m = S.frame(f)
        save(m, f"{HEAVY}geo/sea_{f:04d}.npz")
        print(
            f,
            "verts M",
            round(len(m["P"]) / 1e6, 2),
            "foam mean",
            round(float(m["foam"].mean()), 3),
            "GPU peak GB",
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            round(time.time() - t, 1),
            "s",
        )
