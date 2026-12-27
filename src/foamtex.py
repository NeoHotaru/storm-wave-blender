"""Threshold picture of sea foam (periodic, 40.96 m, 1 cm): foam stands where coverage c > T. Low c: broken strings along the wind (x), then lace, then solid with holes. -> heavy/tex/foamT.npy (uint16), qa/foam.jpg"""

import os as _o, sys as _s

_r = _o.path.dirname(_o.path.dirname(_o.path.abspath(__file__)))
_s.path[:0] = [_o.path.join(_r, _d) for _d in ("src", "measure", "check")]
from paths import PROJ, HEAVY, PYTHON, BLENDER
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, torch, torch.nn.functional as F, cv2

D = "cuda"
N, L = 4096, 40.96
g = torch.Generator(device=D).manual_seed(11)
k = 2 * np.pi * torch.fft.fftfreq(N, L / N, device=D)
KX, KY = torch.meshgrid(k, k, indexing="ij")


def noise(lx, ly, bw=0.45):  # smooth periodic noise with wave lengths about lx (along the wind) and ly (across), unit variance
    q = torch.sqrt((KX * lx / (2 * np.pi)) ** 2 + (KY * ly / (2 * np.pi)) ** 2)
    a = torch.exp(-0.5 * (torch.log(q.clamp(min=1e-6)) / bw) ** 2) * (q > 0)
    r = torch.fft.ifft2(torch.fft.fft2(torch.randn(N, N, generator=g, device=D)) * a).real
    return r / r.std()


def warp(a, dx, dy):
    i, j = torch.meshgrid(torch.arange(N, device=D).float(), torch.arange(N, device=D).float(), indexing="ij")
    u, v = i + dx * N / L, j + dy * N / L
    P = F.pad(a[None, None], (1, 1, 1, 1), mode="circular")
    u, v = [((torch.remainder(t, N) + 1.5) / (N + 2) * 2 - 1) for t in (u, v)]
    return F.grid_sample(P, torch.stack([v, u], -1)[None], mode="bilinear", align_corners=False)[0, 0]


def line(n):
    gx = (torch.roll(n, -1, 0) - torch.roll(n, 1, 0)) * N / L / 2
    gy = (torch.roll(n, -1, 1) - torch.roll(n, 1, 1)) * N / L / 2
    return n.abs() / torch.sqrt(gx**2 + gy**2 + 0.15 * (gx**2 + gy**2).mean())  # metres to the nearest zero line


w1x, w1y, w2x, w2y = noise(2.6, 2.0), noise(3.2, 1.8), noise(0.42, 0.36), noise(0.42, 0.36)
W = lambda a, s=1.0: warp(a, s * (0.20 * w1x + 0.05 * w2x), s * (0.17 * w1y + 0.05 * w2y))
d1 = line(W(noise(34.0, 3.3, 0.30)))
d1b = line(W(noise(17.0, 1.9, 0.32), 0.8))
d2 = line(W(noise(3.4, 1.2, 0.4), 0.8))
d3 = line(W(noise(0.75, 0.5, 0.4), 0.5))
d4 = line(noise(0.21, 0.18, 0.4))
m1, m2 = noise(14.0, 2.6), noise(4.5, 1.2)
big = noise(9.0, 4.0, 0.5)
gr = noise(0.085, 0.08, 0.5)
gr2 = noise(0.045, 0.045, 0.5)
soft = lambda *a: -torch.logsumexp(torch.stack([-x * 2.2 for x in a]), 0) / 2.2
T = (
    soft(
        d1 / 0.050 + 1.25 * (m1 + 0.35).clamp(min=0) + 0.55 * m2,
        d1b / 0.042 + 1.7 + 1.5 * (m2 + 0.3).clamp(min=0) + 0.8 * m1,
        d2 / 0.06 + 3.6 + 0.8 * m2 + 0.6 * big,
        d3 / 0.05 + 4.9 + 1.1 * big,
        d4 / 0.03 + 6.3 + 1.2 * big,
    )
    + 1.15 * gr
    + 0.5 * gr2
    + 0.45 * big
)
r = torch.argsort(torch.argsort(T.reshape(-1))).view(N, N).float() / N**2
os.makedirs((HEAVY + "tex"), exist_ok=True)
np.save((HEAVY + "tex/foamT.npy"), (r * 65535).cpu().numpy().astype(np.uint16))
O = []
for c in (0.02, 0.04, 0.07, 0.12, 0.2, 0.35, 0.55, 0.8):
    a = torch.clamp((c - r) / 0.05 + 0.5, 0, 1) if c < 0.5 else torch.clamp((c - r) / 0.08 + 0.5, 0, 1)
    a = F.avg_pool2d(a[None, None], 4)[0, 0][:700, :460].T.cpu().numpy()
    im = (np.stack([a * 150 + 70, a * 160 + 52, a * 175 + 36], -1)).astype(np.uint8).copy()
    cv2.putText(im, f"c={c}", (8, 24), 0, 0.7, (0, 255, 255), 2)
    O.append(im)
cv2.imwrite((PROJ + "qa/foam.jpg"), np.vstack([np.hstack(O[i : i + 2]) for i in range(0, 8, 2)]), [1, 92])
