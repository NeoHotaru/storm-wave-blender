"""Short waves (24 m ... 6 cm) as four periodic FFT tiles that ride on the long waves, and the long waves themselves, on the GPU (torch)."""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, numpy as np, torch, torch.nn.functional as TF

sys.path.insert(0, (PROJ + "src"))
import waves
from respond import FPS

D = "cuda"
G9 = 9.81


class Short:
    def __init__(
        s,
        seed=5,
        alpha=0.014,
        N=512,
        tiles=((211.0, 24.0, 6.3), (53.7, 6.3, 1.6), (13.9, 1.6, 0.41), (3.63, 0.41, 0.06)),
        rot=(0.0, 17.0, -31.0, 48.0),
    ):
        g = torch.Generator(device=D).manual_seed(seed)
        s.N, s.t = N, []
        for (L, l1, l0), a in zip(tiles, rot):
            k1 = 2 * np.pi * torch.fft.fftfreq(N, L / N, device=D)
            kx, ky = torch.meshgrid(k1, k1, indexing="ij")
            k = torch.sqrt(kx**2 + ky**2).clamp(min=1e-6)
            r = np.radians(a)
            wx, wy = kx * np.cos(r) - ky * np.sin(r), kx * np.sin(r) + ky * np.cos(r)  # wave vector in world axes
            band = ((k >= 2 * np.pi / l1) & (k < 2 * np.pi / l0)).float()
            c = (-wx / k).clamp(-1, 1)
            lam = 2 * np.pi / k
            sp = torch.clamp(2.2 * (lam / 24.0) ** 0.35 + 0.45, 0.5, 3.0)
            Dd = torch.where(c > 0, c.clamp(min=0) ** (2 * sp), 0 * c)
            th = torch.linspace(-np.pi / 2, np.pi / 2, 181, device=D)
            nrm = (torch.cos(th).clamp(min=0)[None] ** (2 * torch.linspace(0.5, 3.0, 26, device=D)[:, None])).mean(1) * np.pi
            Dd = Dd / torch.tensor(np.interp(sp.cpu().numpy(), np.linspace(0.5, 3, 26), nrm.cpu().numpy()), device=D).float()
            psi = 0.5 * alpha * k**-4 * Dd * band
            dk = 2 * np.pi / L
            H = torch.sqrt(psi) * dk * (torch.randn(N, N, generator=g, device=D) + 1j * torch.randn(N, N, generator=g, device=D))
            om = torch.sqrt(G9 * k * (1 + (k / 363.0) ** 2))
            s.t.append(dict(L=L, r=r, H=H, om=om, wx=wx, wy=wy, k=k, l0=l0, l1=l1, mss=float((psi * k**2).sum() * dk**2)))
        s.f = None

    def frame(s, f):  # fields of a frame: eta, Dx, Dy, hx, hy, Dxx, Dxy, Dyy (world axes)
        if s.f == f:
            return
        s.f = f
        t = f / FPS
        for q in s.t:
            e = q["H"] * torch.exp(-1j * q["om"] * t) * s.N**2
            k, wx, wy = q["k"], q["wx"], q["wy"]
            F = lambda a: torch.fft.ifft2(a * e)
            c = [
                F(1.0).real,
                -F(wx / k).imag,
                -F(wy / k).imag,
                -F(wx).imag,
                -F(wy).imag,
                -F(wx * wx / k).real,
                -F(wx * wy / k).real,
                -F(wy * wy / k).real,
            ]
            q["T"] = TF.pad(torch.stack(c)[None].float(), (2, 2, 2, 2), mode="circular")

    def at(s, x, y, foot, chop=0.9):  # x, y labels [n]; foot: size of a pixel there; returns eta Dx Dy hx hy Dxx Dxy Dyy and slope variance left out
        out = torch.zeros(8, len(x), device=D)
        left = torch.zeros(len(x), device=D)
        M = s.N + 4
        if len(x) == 0:
            return out, left
        for q in s.t:
            w = torch.clamp((q["l0"] * 1.6 / foot.clamp(min=1e-4) - 1.2) / 3.0, 0, 1)
            lm = np.sqrt(q["l0"] * q["l1"])
            w = torch.clamp((lm / foot.clamp(min=1e-4) - 1.6) / 3.0, 0, 1)
            w = w * w * (3 - 2 * w)
            c, n = np.cos(q["r"]), np.sin(q["r"])
            u = (x * c + y * n) / q["L"]
            v = (-x * n + y * c) / q["L"]
            u, v = [((a - torch.floor(a)) * s.N + 2 + 0.5) / M * 2 - 1 for a in (u, v)]
            g = torch.stack([v, u], -1)[None, None]
            o = TF.grid_sample(q["T"], g, mode="bicubic", align_corners=False)[0, :, 0]
            o[1:3] *= chop
            o[5:] *= chop
            out += o * w
            left += q["mss"] * (1 - w * w)
        return out, left


class LongT:
    def __init__(s):
        L = waves.Long()
        s.L = L
        T = lambda a: torch.tensor(np.asarray(a, np.float32), device=D)
        s.kx, s.ky, s.om, s.k = T(L.kx), T(L.ky), torch.tensor(L.om, device=D), T(L.k)

    def at(s, x, y, f, chunk=400000):  # eta, slopes, orbital displacement (forward, side) at Eulerian x, y
        if len(x) == 0:
            return torch.zeros(5, 0, device=D)
        A, B = [torch.tensor(a.astype(np.float32), device=D) for a in s.L.amp(f)]
        p0 = torch.remainder(s.om * f / FPS, 2 * np.pi).float()
        R = []
        for i in range(0, len(x), chunk):
            ph = x[i : i + chunk, None] * s.kx + y[i : i + chunk, None] * s.ky - p0
            c, n = torch.cos(ph), torch.sin(ph)
            e = c * A + n * B
            d = c * B - n * A
            R.append(torch.stack([e.sum(1), (d * s.kx).sum(1), (d * s.ky).sum(1), (d * s.kx / s.k).sum(1), (d * s.ky / s.k).sum(1)]))
        R = s.soft(torch.cat(R, 1), x, f)
        w = getattr(s, "warp", None)
        return R if w is None else w.long(R, x, y)  # displacement of the water: d/dphase of eta along the wave = -a sin -> crest closes up

    def soft(s, R, x, f):  # far ahead of the ship the lonely peaks of the sum of waves are pressed down softly
        import numpy as _n

        X = float(_n.interp(f, waves.mo["q"], waves.mo["X"])) + 18.8
        w = ((x - X - 74) / 26).clamp(0, 1)
        w = w * w * (3 - 2 * w)
        a, b = 2.6, 1.7
        u = (R[0] - a) / b
        g = torch.where(u > 0, a + b * torch.tanh(u.clamp(min=0)), R[0])
        dg = torch.where(u > 0, 1 - torch.tanh(u.clamp(min=0)) ** 2, torch.ones_like(u))
        k = 1 + w * (dg - 1)
        return torch.stack([R[0] + w * (g - R[0]), R[1] * k, R[2] * k, R[3], R[4]])

    def map(s, x0, y0, nx, ny, h, f):
        gx = x0 + h * torch.arange(nx, device=D)
        gy = y0 + h * torch.arange(ny, device=D)
        X, Y = torch.meshgrid(gx.float(), gy.float(), indexing="ij")
        return s.at(X.reshape(-1), Y.reshape(-1), f).view(5, nx, ny)


if __name__ == "__main__":
    S = Short()
    S.frame(100)
    print("slope variance per tile", [round(q["mss"], 4) for q in S.t])
    print(
        "rms height",
        [round(float(q["T"][0, 0].std()), 3) for q in S.t],
        "rms slope",
        [round(float((q["T"][0, 3] ** 2 + q["T"][0, 4] ** 2).mean().sqrt()), 3) for q in S.t],
    )
    import cv2

    h = np.vstack([np.hstack([((q["T"][0, 0] / q["T"][0, 0].std() * 40 + 128).clamp(0, 255)).cpu().numpy() for q in S.t[i : i + 2]]) for i in (0, 2)])
    cv2.imwrite((PROJ + "qa/fft.jpg"), h)
